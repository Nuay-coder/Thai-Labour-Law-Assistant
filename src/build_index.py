"""Build the search index from data/sections.jsonl → index/ (Chroma for semantic search, plus BM25, which is off by default and kept for comparison)

Usage:
    uv run src/build_index.py
"""

import json
import pickle
import shutil
import time

import chromadb
import ollama

import rag


def main() -> None:
    rag.check_setup(need_index=False)
    chunks = [json.loads(line) for line in rag.SECTIONS_PATH.open(encoding="utf-8")]
    print(f"อ่าน {len(chunks)} chunks จาก {rag.SECTIONS_PATH}")

    if rag.INDEX_DIR.exists():
        shutil.rmtree(rag.INDEX_DIR)
    rag.INDEX_DIR.mkdir(parents=True)

    # Dense: prefix the chapter name so the vector carries context, e.g. "หมวด 11 ค่าชดเชย" (Chapter 11 Severance Pay)
    t0 = time.time()
    docs = [f"{c['chapter']}\n{c['text']}" for c in chunks]
    embeddings = []
    for i in range(0, len(docs), 32):
        embeddings += ollama.embed(model=rag.EMBED_MODEL, input=docs[i : i + 32])["embeddings"]
        print(f"  embed {min(i + 32, len(docs))}/{len(docs)}", end="\r")
    print(f"\nembed เสร็จใน {time.time() - t0:.1f} วินาที (มิติ {len(embeddings[0])})")

    client = chromadb.PersistentClient(path=str(rag.INDEX_DIR / "chroma"))
    col = client.create_collection(rag.COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in chunks],
        metadatas=[
            {k: c[k] for k in ("section", "chapter", "part", "parts", "repealed")} for c in chunks
        ],
    )

    # BM25: store the tokens and rebuild BM25Okapi on load (fast, and independent of the library version)
    tokens = [rag.tokenize(d) for d in docs]
    with (rag.INDEX_DIR / "bm25.pkl").open("wb") as f:
        pickle.dump({"ids": [c["id"] for c in chunks], "tokens": tokens}, f)

    print(f"บันทึก index แล้ว: {rag.INDEX_DIR}/ ({col.count()} เวกเตอร์, {len(tokens)} เอกสาร BM25)")


if __name__ == "__main__":
    rag.run_cli(main)
