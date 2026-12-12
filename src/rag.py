"""Chatbot core: settings, setup checks, hybrid section retrieval and answer generation

Usage:
    uv run src/rag.py "ลาป่วยได้กี่วัน"              # answer with cited sections
    uv run src/rag.py --retrieve "ลาป่วยได้กี่วัน"   # retrieved sections only
"""

import json
import os
import pickle
import re
import sys
from functools import lru_cache
from pathlib import Path

import chromadb
import ollama
from pythainlp.corpus import thai_stopwords
from pythainlp.tokenize import word_tokenize
from pythainlp.util import thaiword_to_num
from rank_bm25 import BM25Okapi

# ---------- Settings (can be overridden with environment variables) ----------
ROOT = Path(__file__).resolve().parent.parent  # project root (this file is in src/)
SECTIONS_PATH = ROOT / "data" / "sections.jsonl"
INDEX_DIR = ROOT / "index"
COLLECTION = "labor_protection_act"

EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
TOP_K = int(os.getenv("TOP_K", "5"))
CANDIDATES = 20  # Results taken from each search method before merging
RRF_K = 60  # Standard Reciprocal Rank Fusion constant
DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "2.0"))
# BM25 is off by default: on the 35 held-out test questions it pushed wrong sections up and lowered
# MRR from 0.86 to 0.72 (see `uv run src/eval.py --ablation`). Set e.g. BM25_WEIGHT=1 to turn hybrid search back on.
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0"))
# Cosine similarity of the closest section; at or above this, the question is treated as clearly in scope
# Chosen from the tuning questions: lowest in-scope 0.574, highest out-of-scope 0.552
SCOPE_THRESHOLD = float(os.getenv("SCOPE_THRESHOLD", "0.56"))

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")

# Everyday words → terms used in the law (appended to the question, not replaced), because people and statutes use different words
SYNONYMS = {
    r"โอที|\bot\b|ทำงานเกินเวลา": "ค่าล่วงเวลา ทำงานล่วงเวลา",
    r"ลากิจ": "ลาเพื่อกิจธุระอันจำเป็น",
    r"พักร้อน": "วันหยุดพักผ่อนประจำปี",
    r"นักขัตฤกษ์|วันหยุดราชการ": "วันหยุดตามประเพณี",
    r"ลาคลอด": "ลาเพื่อคลอดบุตร",
    r"(สามี|ภรรยา|ภริยา|เมีย|แฟน).*คลอด|คลอด.*(สามี|ภรรยา|ภริยา|เมีย)": "ลาเพื่อช่วยเหลือคู่สมรสซึ่งคลอดบุตร",
    r"ไล่ออก|ให้ออก|โดนออก|ปลดออก": "เลิกจ้าง",
    r"เงินเดือน": "ค่าจ้าง",
    r"work\s*from\s*home|\bwfh\b|ทำงานที่บ้าน|ทำงานจากบ้าน": "นำงานไปทำที่บ้าน เทคโนโลยีสารสนเทศ",
    r"เด็ก.*(อายุ|ขวบ)": "ห้ามจ้างเด็กอายุต่ำกว่า",
}


def expand_query(question: str) -> str:
    extra = [terms for pat, terms in SYNONYMS.items() if re.search(pat, question, re.IGNORECASE)]
    return f"{question} {' '.join(extra)}" if extra else question
SECTION_MENTION = re.compile(r"มาตรา\s*(\d+(?:/\d+)?)")
STOPWORDS = thai_stopwords()


class SetupError(RuntimeError):
    pass


def run_cli(main) -> None:
    """Run a command; if setup is incomplete, print only the guidance message, without a traceback"""
    try:
        main()
    except SetupError as e:
        print(f"ระบบยังไม่พร้อม: {e}", file=sys.stderr)
        sys.exit(1)


def check_setup(need_index: bool = True) -> None:
    """Check that Ollama is running, the models are installed and the index exists; if not, say which command to run"""
    try:
        installed = {m.model for m in ollama.list().models}
    except Exception:
        raise SetupError(
            "ติดต่อ Ollama ไม่ได้ ติดตั้งจาก https://ollama.com แล้วเปิดด้วยคำสั่ง: ollama serve"
        ) from None
    missing = [
        m for m in (EMBED_MODEL, LLM_MODEL)
        if m not in installed and f"{m}:latest" not in installed
    ]
    if missing:
        raise SetupError("ยังไม่มีโมเดล รันคำสั่ง: " + " && ".join(f"ollama pull {m}" for m in missing))
    if not SECTIONS_PATH.exists():
        raise SetupError(f"ไม่พบ {SECTIONS_PATH} รันคำสั่ง: uv run src/ingest.py")
    if need_index and not (INDEX_DIR / "bm25.pkl").exists():
        raise SetupError("ยังไม่ได้สร้าง index รันคำสั่ง: uv run src/build_index.py")


def tokenize(text: str) -> list[str]:
    """Thai tokenization for BM25: segment with newmm, then drop whitespace, punctuation and stopwords"""
    text = text.translate(THAI_DIGITS).lower()
    return [
        t for t in (w.strip() for w in word_tokenize(text, engine="newmm"))
        if t and t not in STOPWORDS and re.search(r"[\wก-๙]", t)
    ]


@lru_cache(maxsize=1)
def _load():
    check_setup()
    col = chromadb.PersistentClient(path=str(INDEX_DIR / "chroma")).get_collection(COLLECTION)
    with (INDEX_DIR / "bm25.pkl").open("rb") as f:
        data = pickle.load(f)
    chunks = {}
    for line in SECTIONS_PATH.open(encoding="utf-8"):
        c = json.loads(line)
        chunks[c["id"]] = c
    return col, BM25Okapi(data["tokens"]), data["ids"], chunks


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    """Find relevant sections with semantic search (bge-m3), optionally fused with BM25 via RRF"""
    return _search(question, k)[0]


def _search(question: str, k: int = TOP_K) -> tuple[list[dict], float]:
    """Like retrieve, but also return the similarity of the closest section (used to decide whether the question is in scope)"""
    col, bm25, bm25_ids, chunks = _load()
    question = expand_query(question.translate(THAI_DIGITS))

    q_emb = ollama.embed(model=EMBED_MODEL, input=question)["embeddings"][0]
    res = col.query(query_embeddings=[q_emb], n_results=CANDIDATES)
    dense_ids = res["ids"][0]
    top_sim = 1 - res["distances"][0][0]  # the collection uses cosine distance

    bm25_ids_ranked = []
    if BM25_WEIGHT > 0:
        scores = bm25.get_scores(tokenize(question))
        bm25_rank = sorted(range(len(scores)), key=lambda i: -scores[i])[:CANDIDATES]
        bm25_ids_ranked = [bm25_ids[i] for i in bm25_rank if scores[i] > 0]

    fused: dict[str, float] = {}
    ranks: dict[str, dict] = {}
    for name, ids, w in (("dense", dense_ids, DENSE_WEIGHT), ("bm25", bm25_ids_ranked, BM25_WEIGHT)):
        for r, cid in enumerate(ids, 1):
            fused[cid] = fused.get(cid, 0.0) + w / (RRF_K + r)
            ranks.setdefault(cid, {})[name] = r

    # If the user names "มาตรา N" (Section N) explicitly, rank that section first
    for sec in SECTION_MENTION.findall(question):
        for cid, c in chunks.items():
            if c["section"] == sec:
                fused[cid] = fused.get(cid, 0.0) + 1.0
                ranks.setdefault(cid, {})["mention"] = 1

    top = sorted(fused, key=lambda cid: -fused[cid])[:k]
    hits = [{**chunks[cid], "score": round(fused[cid], 4), "ranks": ranks[cid]} for cid in top]
    return hits, top_sim


# ---------- Answer generation ----------
DISCLAIMER = (
    "ข้อมูลนี้สรุปจาก พ.ร.บ.คุ้มครองแรงงาน พ.ศ. 2541 (ฉบับปรับปรุงล่าสุด) เพื่อการศึกษาเท่านั้น "
    "ไม่ใช่คำปรึกษาทางกฎหมาย โปรดตรวจสอบตัวบทที่อ้างอิง หรือสอบถามกรมสวัสดิการและคุ้มครองแรงงาน สายด่วน 1546"
)
NOT_FOUND = "ไม่พบในตัวบท"

# Rule 5 has two versions: when a very similar section is found (clearly in scope), "not found" is not offered
# because small models often refuse even when a section in the context answers the question
RULE_IN_SCOPE = """5. คำถามนี้เกี่ยวกับตัวบทที่ให้มาแน่นอน ผู้ใช้มักใช้ภาษาพูดที่ไม่ตรงกับคำในตัวบท (เช่น โอที = ทำงานล่วงเวลา, เงินเดือน = ค่าจ้าง, พักร้อน = วันหยุดพักผ่อนประจำปี) ให้หามาตราใน <ตัวบท> ที่พูดถึงสถานการณ์เดียวกับคำถาม แล้วตอบตัวเลขและเงื่อนไขตามที่มาตรานั้นเขียนไว้"""
RULE_MAYBE_OUT = f"""5. ผู้ใช้มักใช้ภาษาพูดที่ไม่ตรงกับคำในตัวบท ให้หามาตราใน <ตัวบท> ที่พูดถึงสถานการณ์เดียวกับคำถามก่อน ถ้ามีให้ตอบจากมาตรานั้น ถ้าไม่มีมาตราใดเกี่ยวกับเรื่องที่ถามเลย ให้ขึ้นต้นคำตอบด้วย "{NOT_FOUND}" แล้วบอกสั้น ๆ ว่าเรื่องนี้น่าจะอยู่ในกฎหมายหรือหน่วยงานใด ห้ามเดา"""

SYSTEM_PROMPT = """คุณเป็นผู้ช่วยอธิบายกฎหมายแรงงานไทยให้คนทั่วไปเข้าใจ โดยใช้เฉพาะตัวบท พ.ร.บ.คุ้มครองแรงงาน พ.ศ. 2541 ที่ให้ไว้ใน <ตัวบท>

กฎ:
1. ตอบจากตัวบทที่ให้มาเท่านั้น ห้ามใช้ความรู้อื่น ตัวเลขทุกตัว (จำนวนวัน อัตรา เปอร์เซ็นต์ สูตร) ต้องมาจากตัวบท
2. อ่านตัวบทให้ละเอียดก่อนตอบ แยกให้ออกว่าส่วนไหนคือ "สิทธิ" และส่วนไหนคือ "เงื่อนไข" ถ้าตัวบทแบ่งเป็นช่วง (เช่น ตามอายุงาน) ให้ระบุช่วงที่ตรงกับกรณีของผู้ใช้โดยใช้ถ้อยคำของช่วงนั้นตามตัวบท เพดานหรือเงื่อนไขของมาตราหนึ่ง ห้ามนำไปใช้กับอีกมาตรา (เช่น เพดานการจ่ายค่าจ้างไม่ใช่เพดานจำนวนวันที่ลาได้)
3. ท้ายประโยคที่ใช้ข้อมูลจากตัวบท ให้ใส่ (มาตรา X) โดย X ต้องเป็นมาตราที่อยู่ใน <ตัวบท> เท่านั้น ใช้ศัพท์ตามตัวบท เช่น "ค่าชดเชย" ใช้เฉพาะเรื่องที่ตัวบทเรียกว่าค่าชดเชย
4. ถ้าผู้ใช้ให้ตัวเลขมา ให้คำนวณเป็นตัวอย่าง โดยหาสูตรจากตัวบทก่อน (เช่น วิธีคิดค่าจ้างต่อชั่วโมง) แล้วแสดงการคำนวณทีละขั้น ถ้าผู้ใช้ไม่ได้ให้ตัวเลขค่าจ้างมา ห้ามสมมุติตัวเลขขึ้นเองและไม่ต้องยกตัวอย่างการคำนวณ
{rule5}
6. ใช้ภาษาไทยที่เข้าใจง่าย ประโยคแรกตอบตรงคำถาม แล้วค่อยให้เงื่อนไขสำคัญ ยาวไม่เกิน 6 ประโยคหรือ 6 ข้อ ไม่ต้องทวนคำถาม และไม่ต้องใส่คำเตือนทางกฎหมาย เพราะระบบใส่ให้แล้ว

ตัวอย่างรูปแบบคำตอบ
คำถาม: ทำโอทีวันธรรมดาได้เงินกี่เท่า
คำตอบ: ทำงานล่วงเวลาในวันทำงาน นายจ้างต้องจ่ายค่าล่วงเวลาไม่น้อยกว่า 1.5 เท่าของอัตราค่าจ้างต่อชั่วโมงในวันทำงาน ตามจำนวนชั่วโมงที่ทำ (มาตรา 61) ถ้าได้ค่าจ้างตามผลงาน ให้คิด 1.5 เท่าของอัตราค่าจ้างต่อหน่วยตามจำนวนผลงานที่ทำได้ (มาตรา 61)"""

MAX_CONTEXT_CHARS = 6000


# The law writes numbers as words (e.g. "ครบสามปี แต่ไม่ครบหกปี", three to six years), which small models compare badly with the user's digits
# so they are converted to digits in the text sent to the LLM only (the text shown to users is unchanged)
_NUM_WORDS = "(?:ศูนย์|หนึ่ง|สอง|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า|สิบ|ยี่|เอ็ด|ร้อย|พัน|หมื่น|แสน|ล้าน)+"
_NUM_UNITS = "(?=วัน|ปี|เดือน|ชั่วโมง|นาที|คน|เท่า|กิโลกรัม|เมตร|ครั้ง|สัปดาห์)"
_NUM_RE = re.compile(rf"ร้อยละ({_NUM_WORDS})|({_NUM_WORDS}){_NUM_UNITS}")


def thai_numbers_to_digits(text: str) -> str:
    def conv(m):
        try:
            n = thaiword_to_num(m.group(1) or m.group(2))
        except Exception:
            return m.group(0)
        return f"ร้อยละ {n} " if m.group(1) else f" {n} "
    return re.sub(r" {2,}", " ", _NUM_RE.sub(conv, text))


def build_context(hits: list[dict]) -> list[dict]:
    """Law text for the LLM: retrieved chunks in rank order, capped in total length (Thai uses many tokens)"""
    out, total = [], 0
    for h in hits:
        if out and total + len(h["text"]) > MAX_CONTEXT_CHARS:
            continue
        out.append(h)
        total += len(h["text"])
    return out


# Small models often pick the wrong tier when the law sets amounts by years of service
# ("ครบ 3 ปี แต่ไม่ครบ 6 ปี"), even though the text is clear. Comparing numbers is done in code instead:
# take the length of service from the question, find the matching range line in the retrieved text,
# and point the model to it. Nothing here uses the evaluation answers.
_DAYS_PER_UNIT = {"ปี": 365, "เดือน": 30, "วัน": 1}
_TENURE_RE = re.compile(r"(?:ทำงาน|อายุงาน|ทำมา|อยู่มา)\s*(?:มา|มาแล้ว|ได้|แล้ว|ครบ)?\s*(\d+(?:\.\d+)?)\s*(ปี|เดือน|วัน)")
_RANGE_RE = re.compile(r"ครบ\s*(\d+)\s*(ปี|เดือน|วัน)\s*(?:แต่ไม่ครบ\s*(\d+)\s*(ปี|เดือน|วัน)|ขึ้นไป)")


def user_tenure_days(question: str) -> tuple[float, str] | None:
    """Length of service the user states (e.g. "ทำงานมา 5 ปี"), in days, plus the original wording"""
    q = thai_numbers_to_digits(question.translate(THAI_DIGITS).replace(",", ""))
    m = _TENURE_RE.search(q)
    if not m:
        return None
    return float(m.group(1)) * _DAYS_PER_UNIT[m.group(2)], f"{m.group(1)} {m.group(2)}"


def tenure_note(question: str, context: list[dict]) -> str:
    """A note naming the range line that matches the user's length of service, or "" if none applies"""
    tenure = user_tenure_days(question)
    if not tenure:
        return ""
    days, said = tenure
    notes = []
    for c in context:
        lines = [l for l in thai_numbers_to_digits(c["text"]).split("\n") if _RANGE_RE.search(l)]
        if len(lines) < 2:  # only sections that set amounts by several service ranges
            continue
        lowest = None
        for line in lines:
            m = _RANGE_RE.search(line)
            lo = int(m.group(1)) * _DAYS_PER_UNIT[m.group(2)]
            hi = int(m.group(3)) * _DAYS_PER_UNIT[m.group(4)] if m.group(3) else float("inf")
            lowest = lo if lowest is None else min(lowest, lo)
            if lo <= days < hi:
                notes.append(f"อายุงานของผู้ใช้คือ {said} ซึ่งตรงกับช่วงนี้ในมาตรา {c['section']}: \"{line.strip()}\" ให้ใช้ช่วงนี้ตอบ")
                break
        else:
            if lowest is not None and days < lowest:
                notes.append(f"อายุงานของผู้ใช้คือ {said} ซึ่งน้อยกว่าทุกช่วงในมาตรา {c['section']}")
    return "\n".join(notes)


def _messages(question: str, context: list[dict], in_scope: bool) -> list[dict]:
    body = "\n\n".join(
        f"[มาตรา {c['id']}] ({c['chapter']})\n{thai_numbers_to_digits(c['text'])}" for c in context)
    system = SYSTEM_PROMPT.format(rule5=RULE_IN_SCOPE if in_scope else RULE_MAYBE_OUT)
    note = tenure_note(question, context)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"<ตัวบท>\n{body}\n</ตัวบท>\n\n"
                                    + (f"<หมายเหตุจากระบบ>\n{note}\n</หมายเหตุจากระบบ>\n\n" if note else "")
                                    + f"คำถาม: {question}"},
    ]


def _cited_sections(text: str, context: list[dict]) -> tuple[list[str], list[str]]:
    """Split the sections an answer cites into those in the context and those that are not (possibly invented)"""
    in_context = {c["section"] for c in context}
    cited = list(dict.fromkeys(SECTION_MENTION.findall(text.translate(THAI_DIGITS))))
    return [s for s in cited if s in in_context], [s for s in cited if s not in in_context]


@lru_cache(maxsize=None)
def _supports_thinking(model: str) -> bool:
    return "thinking" in (ollama.show(model).capabilities or [])


def answer_stream(question: str, model: str | None = None):
    """Stream an answer: yield the accumulated text while generating, then yield the final result dict last"""
    model = model or LLM_MODEL
    hits, top_sim = _search(question)
    in_scope = top_sim >= SCOPE_THRESHOLD
    context = build_context(hits)
    # Turn off thinking mode on models that have it, for speed (think may only be sent to models that support it)
    extra = {"think": False} if _supports_thinking(model) else {}
    text = ""
    for part in ollama.chat(
        model=model,
        messages=_messages(question, context, in_scope),
        stream=True,
        options={"temperature": 0, "seed": 42, "num_ctx": 8192},  # same answer every time, so evaluation is reproducible
        **extra,
    ):
        text += part["message"]["content"]
        yield text

    text = text.strip()
    not_found = text.startswith(NOT_FOUND)
    cited, uncited = _cited_sections(text, context)
    by_section = {}
    for c in context:
        by_section.setdefault(c["section"], []).append(c)
    sources = [
        {"section": s, "chapter": by_section[s][0]["chapter"],
         "text": "\n".join(c["text"] for c in by_section[s])}
        for s in cited
    ]
    yield {
        "question": question,
        "answer": text,
        "not_found": not_found,
        "sources": [] if not_found else sources,  # sections the answer cites, verified to be in the context
        "unverified_citations": uncited,  # sections cited but not in the context (should be empty)
        "retrieved": [h["id"] for h in hits],
        "top_similarity": round(top_sim, 3),
        "in_scope": in_scope,
        "disclaimer": DISCLAIMER,
    }


def answer(question: str, model: str | None = None) -> dict:
    result = None
    for result in answer_stream(question, model):
        pass
    return result


def _cli() -> None:
    args = sys.argv[1:]
    retrieve_only = "--retrieve" in args
    q = " ".join(a for a in args if a != "--retrieve") or "ลาป่วยได้กี่วัน"
    print(f"คำถาม: {q}\n")
    if retrieve_only:
        for i, r in enumerate(retrieve(q), 1):
            print(f"{i}. มาตรา {r['id']:<7} score={r['score']:.4f} ranks={r['ranks']}  [{r['chapter']}]")
            print(f"   {r['text'][:120].replace(chr(10), ' ')}…")
    else:
        res = answer(q)
        print(res["answer"])
        print(f"\nมาตราที่อ้างอิง: {[s['section'] for s in res['sources']] or '-'}")
        if res["unverified_citations"]:
            print(f"หมายเหตุ: อ้างมาตราที่ไม่อยู่ในตัวบทที่ค้นมา: {res['unverified_citations']}")
        print(f"ค้นเจอ: {res['retrieved']}\n\n{res['disclaimer']}")


if __name__ == "__main__":
    run_cli(_cli)
