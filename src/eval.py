"""Evaluate the chatbot with eval_questions.jsonl (40 questions: 35 in scope, 5 out of scope)

Usage:
    uv run src/eval.py --retrieval            # retrieval only (a few seconds)
    uv run src/eval.py                        # retrieval and answers (about 25 minutes)
    uv run src/eval.py --model qwen2.5:14b    # evaluate another model
    uv run src/eval.py --ablation             # compare search setups (semantic / BM25 / hybrid, with and without synonyms)

Metrics
- hit@k: a correct section is in the top k retrieved; MRR: mean of 1 / rank of the first correct section
- Facts correct: the answer contains every required number/keyword and no word that signals a wrong answer
  (keyword-based, so read the answers too)
- Cites correct section: the sections the answer cites include a correct one
- Out of scope: the answer must say "ไม่พบในตัวบท" (not found in the law)
Per-question results are saved to results/eval_<model>.json for manual review
"""

import argparse
import json
import re
import time

import rag

QUESTIONS_PATH = rag.ROOT / "eval_questions.jsonl"
RESULTS_DIR = rag.ROOT / "results"


def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS_PATH.open(encoding="utf-8") if line.strip()]


def normalize(text: str) -> str:
    return re.sub(r"[\s,]", "", text.translate(rag.THAI_DIGITS))


def facts_ok(answer: str, expect: list[list[str]], forbid: list[str] = ()) -> bool:
    """Every group in expect must have at least one word in the answer, and no word from forbid (words that signal a wrong answer) may appear"""
    a = normalize(answer)
    return (all(any(normalize(alt) in a for alt in group) for group in expect)
            and not any(normalize(w) in a for w in forbid))


def first_hit_rank(retrieved_sections: list[str], gold: list[str]) -> int | None:
    for r, s in enumerate(retrieved_sections, 1):
        if s in gold:
            return r
    return None


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "-"


def eval_retrieval(questions: list[dict]) -> list[dict]:
    rows = []
    for q in questions:
        if q["type"] != "in":
            continue
        sections = [h["section"] for h in rag.retrieve(q["question"])]
        rows.append({"id": q["id"], "rank": first_hit_rank(sections, q["gold"]), "retrieved": sections})
    return rows


def print_retrieval(rows: list[dict]) -> dict:
    n = len(rows)
    ranks = [r["rank"] for r in rows]
    summary = {
        "hit@1": sum(1 for r in ranks if r == 1) / n,
        "hit@3": sum(1 for r in ranks if r and r <= 3) / n,
        "hit@5": sum(1 for r in ranks if r and r <= 5) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }
    print(f"\n## การค้นหามาตรา ({n} คำถามในขอบเขต, top-{rag.TOP_K})")
    print(f"hit@1 {summary['hit@1']:.0%} · hit@3 {summary['hit@3']:.0%} · "
          f"hit@5 {summary['hit@5']:.0%} · MRR {summary['mrr']:.2f}")
    for r in rows:
        if not r["rank"] or r["rank"] > 3:
            print(f"  ข้อ {r['id']}: มาตราที่ถูกอยู่อันดับ {r['rank'] or 'ไม่พบใน top-5'} (ค้นเจอ {r['retrieved']})")
    return summary


def eval_answers(questions: list[dict], model: str) -> list[dict]:
    rows = []
    for q in questions:
        t = time.time()
        res = rag.answer(q["question"], model=model)
        sec = time.time() - t
        cited = [s["section"] for s in res["sources"]]
        row = {
            "id": q["id"], "type": q["type"], "question": q["question"], "note": q["note"],
            "answer": res["answer"], "not_found": res["not_found"], "cited": cited,
            "unverified_citations": res["unverified_citations"],
            "retrieved": res["retrieved"], "top_similarity": res["top_similarity"],
            "in_scope": res["in_scope"], "seconds": round(sec, 1),
        }
        if q["type"] == "in":
            row["facts_ok"] = not res["not_found"] and facts_ok(res["answer"], q["expect"], q.get("forbid", []))
            row["cites_gold"] = any(s in q["gold"] for s in cited)
            row["correct"] = row["facts_ok"]
        else:
            row["correct"] = res["not_found"]
        mark = "✅" if row["correct"] else "❌"
        print(f"  {mark} ข้อ {q['id']:>2} ({sec:4.1f}s) {q['question']}")
        rows.append(row)
    return rows


def print_answers(rows: list[dict]) -> dict:
    ins = [r for r in rows if r["type"] == "in"]
    outs = [r for r in rows if r["type"] == "out"]
    summary = {
        "facts_ok": sum(r["facts_ok"] for r in ins) / len(ins),
        "cites_gold": sum(r["cites_gold"] for r in ins) / len(ins),
        "false_refusal": sum(r["not_found"] for r in ins),
        "out_of_scope_rejected": sum(r["not_found"] for r in outs) / len(outs),
        "unverified_citations": sum(bool(r["unverified_citations"]) for r in rows),
        "overall": sum(r["correct"] for r in rows) / len(rows),
        "avg_seconds": sum(r["seconds"] for r in rows) / len(rows),
    }
    print("\n## คำตอบ")
    print(f"ข้อเท็จจริงถูก (ในขอบเขต)   {pct(sum(r['facts_ok'] for r in ins), len(ins))}")
    print(f"อ้างมาตราถูก (ในขอบเขต)     {pct(sum(r['cites_gold'] for r in ins), len(ins))}")
    print(f"ปฏิเสธผิด (ตอบได้แต่บอกไม่พบ) {summary['false_refusal']} ข้อ")
    print(f"นอกขอบเขตตอบว่าไม่พบ        {pct(sum(r['not_found'] for r in outs), len(outs))}")
    print(f"อ้างมาตราที่ไม่ได้ค้นมา       {summary['unverified_citations']} ข้อ")
    print(f"ถูกรวม                      {pct(sum(r['correct'] for r in rows), len(rows))}")
    print(f"เวลาเฉลี่ยต่อคำถาม           {summary['avg_seconds']:.1f} วินาที")
    wrong = [r for r in rows if not r["correct"]]
    if wrong:
        print("\nข้อที่ผิด:")
        for r in wrong:
            print(f"- ข้อ {r['id']}: {r['question']}\n  ควรตอบ: {r['note']}\n  ตอบว่า: {r['answer'][:200]}")
    return summary


ABLATION = [  # (name, dense weight, BM25 weight, use synonym expansion)
    ("Semantic + synonyms (default)", 2.0, 0.0, True),
    ("Semantic, no synonyms", 2.0, 0.0, False),
    ("Hybrid 2:1 + synonyms", 2.0, 1.0, True),
    ("Hybrid 2:1, no synonyms", 2.0, 1.0, False),
    ("BM25 + synonyms", 0.0, 1.0, True),
]


def run_ablation(questions: list[dict]) -> None:
    synonyms = dict(rag.SYNONYMS)
    print(f"\n## เทียบวิธีค้นหา (คำถามในขอบเขต, top-{rag.TOP_K})")
    print(f"{'วิธีค้น':32s} hit@1  hit@3  hit@5   MRR")
    for name, dense_w, bm25_w, use_syn in ABLATION:
        rag.DENSE_WEIGHT, rag.BM25_WEIGHT = dense_w, bm25_w
        rag.SYNONYMS = synonyms if use_syn else {}
        ranks = [r["rank"] for r in eval_retrieval(questions)]
        n = len(ranks)
        hit = lambda k: sum(1 for r in ranks if r and r <= k) / n
        print(f"{name:32s} {hit(1):5.0%}  {hit(3):5.0%}  {hit(5):5.0%}  {sum(1 / r for r in ranks if r) / n:.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--retrieval", action="store_true", help="วัดเฉพาะการค้นหามาตรา")
    p.add_argument("--model", default=rag.LLM_MODEL, help="โมเดล LLM ที่จะวัด")
    p.add_argument("--ablation", action="store_true", help="เทียบการค้นหาหลายแบบ")
    args = p.parse_args()

    rag.check_setup()
    questions = load_questions()
    print(f"คำถาม {len(questions)} ข้อ · embed {rag.EMBED_MODEL}"
          + ("" if args.retrieval else f" · LLM {args.model}"))

    if args.ablation:
        return run_ablation(questions)
    retrieval = print_retrieval(eval_retrieval(questions))
    if args.retrieval:
        return

    print(f"\n## กำลังสร้างคำตอบด้วย {args.model}")
    rows = eval_answers(questions, args.model)
    answers = print_answers(rows)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"eval_{re.sub(r'[^\w.-]', '_', args.model)}.json"
    out.write_text(json.dumps(
        {"model": args.model, "embed_model": rag.EMBED_MODEL, "retrieval": retrieval,
         "answers": answers, "rows": rows},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nบันทึกผลแต่ละข้อไว้ที่ {out.relative_to(rag.ROOT)}")


if __name__ == "__main__":
    rag.run_cli(main)
