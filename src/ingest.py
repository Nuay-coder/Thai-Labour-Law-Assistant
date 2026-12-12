"""Convert the Labour Protection Act PDF → data/sections.jsonl (one chunk per line)

The PDF was printed from searchlaw.ocs.go.th, so the page layout is used to tell parts apart:
- Law text uses font size 10.5 (headers, footers, page numbers and footnote marks use other sizes and are dropped)
- Section headings and paragraph starts sit at x≈180; continuation lines start at x≈108
- Council of State commentary boxes start with "เรื่องเสร็จที่" and end with "โปรดดูที่ไฟล์ PDF" (or at the next section heading)
- The main text ends at "ผู้รับสนองพระบรมราชโองการ"; tables, amending acts and footnotes follow

Usage:
    uv run src/ingest.py            # build data/sections.jsonl
    uv run src/ingest.py --show 32  # print Section 32 after cleaning
"""

import argparse
import json
import re
from pathlib import Path

import fitz  # pymupdf

ROOT = Path(__file__).resolve().parent.parent  # project root (this file is in src/)
PDF_PATH = ROOT / "data" / "raw" / "Labor_Protection_Act.pdf"
OUT_PATH = ROOT / "data" / "sections.jsonl"

BODY_SIZE = 10.5
INDENT_X = 170  # Lines starting to the right of this x are paragraph starts (x≈180)
MAX_CHARS = 1500  # Sections longer than this are split into several chunks at paragraph breaks

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
SECTION_RE = re.compile(r"^มาตรา\s*(\d+(?:/\d+)?(?:\s*(?:ทวิ|ตรี|จัตวา))?)(?=\s|$)")
CHAPTER_RE = re.compile(r"^หมวด\s*(\d+(?:/\d+)?)")


def read_lines(pdf_path: Path):
    """Yield (text, x, bold) for each line in reading order, law-text font only"""
    for page in fitz.open(pdf_path):
        spans = [
            s
            for block in page.get_text("dict")["blocks"]
            for line in block.get("lines", [])
            for s in line["spans"]
            if abs(s["size"] - BODY_SIZE) < 0.3 and s["text"].strip()
        ]
        # Merge spans on the same line (e.g. a bold section heading followed by regular text)
        spans.sort(key=lambda s: (round(s["bbox"][3]), s["bbox"][0]))
        rows: list[list[dict]] = []
        for s in spans:
            if rows and abs(rows[-1][0]["bbox"][3] - s["bbox"][3]) < 3:
                rows[-1].append(s)
            else:
                rows.append([s])
        for row in rows:
            row.sort(key=lambda s: s["bbox"][0])
            text = "".join(s["text"] for s in row).translate(THAI_DIGITS)
            x = row[0]["bbox"][0]
            if len(text) - len(text.lstrip()) >= 5:  # Some lines are indented with &nbsp; instead of by x position
                x = max(x, INDENT_X + 10)
            yield text, x, "SemiBold" in row[0]["font"]


def clean(text: str) -> str:
    text = text.replace("*", "")  # Asterisks that point to endnotes
    text = re.sub(r"([ัิ-ฺ็-๎])\1+", r"\1", text)  # Duplicated Thai vowel/tone marks, e.g. "นาฬิิกา"
    text = re.sub(r"[ \t ]+", " ", text)
    return text.strip()


def parse_sections(pdf_path: Path) -> list[dict]:
    sections: list[dict] = []
    chapter = "บทเริ่มต้น (ก่อนหมวด 1)"
    in_body = False
    in_note = False
    title_mode = False  # Reading a chapter title (the bold lines after "หมวด N" / Chapter N)

    for text, x, bold in read_lines(pdf_path):
        stripped = text.strip()

        if stripped.startswith("ผู้รับสนองพระบรมราชโองการ"):
            break

        # Skip Council of State commentary boxes embedded in the text (they may span pages)
        if stripped.startswith("เรื่องเสร็จที่"):
            in_note = True
            continue
        # A section heading is a paragraph start beginning with "มาตรา N" (later-added sections such as 4/1 are not bold)
        # References to other sections that happen to wrap to a line start sit at x≈108, so they are not counted
        m_sec = SECTION_RE.match(stripped) if x > INDENT_X else None
        if in_note and not m_sec:  # A new section heading always ends a commentary box
            if "โปรดดูที่ไฟล์" in stripped:  # Some boxes write "ไฟล์PDF" without a space
                in_note = False
            continue
        in_note = False
        if m_sec:
            in_body = True
            title_mode = False
            sections.append(
                {"section": re.sub(r"\s+", " ", m_sec.group(1)), "chapter": chapter, "paras": [text]}
            )
            continue
        if not in_body:
            continue  # Title and preamble before Section 1

        m_ch = CHAPTER_RE.match(stripped) if bold else None
        if m_ch:
            chapter = f"หมวด {m_ch.group(1)}"
            title_mode = True
            continue
        if title_mode and bold:
            chapter = f"{chapter} {stripped}"
            continue
        title_mode = False

        paras = sections[-1]["paras"]
        if x > INDENT_X:
            paras.append(text)  # Start of a new paragraph
        else:
            paras[-1] += text  # Continuation line: Thai text joins without a space

    return sections


def to_chunks(sections: list[dict]) -> list[dict]:
    chunks = []
    for sec in sections:
        paras = [p for p in (clean(p) for p in sec["paras"]) if p]
        groups: list[list[str]] = [[]]
        for p in paras:
            if groups[-1] and len("\n".join(groups[-1] + [p])) > MAX_CHARS:
                groups.append([])
            groups[-1].append(p)
        full = "\n".join(paras)
        repealed = bool(re.fullmatch(r"มาตรา\s*\S+\s*\(ยกเลิก\)", full))
        for i, g in enumerate(groups, 1):
            text = "\n".join(g)
            if i > 1:
                text = f"มาตรา {sec['section']} (ต่อ)\n{text}"
            chunks.append(
                {
                    "id": sec["section"] if len(groups) == 1 else f"{sec['section']}#{i}",
                    "section": sec["section"],
                    "chapter": sec["chapter"],
                    "part": i,
                    "parts": len(groups),
                    "repealed": repealed,
                    "text": text,
                }
            )
    return chunks


def section_key(s: str):
    nums = re.findall(r"\d+", s)
    return tuple(int(n) for n in nums) + ((0,) if len(nums) == 1 else ())


def report(sections: list[dict], chunks: list[dict]) -> None:
    ids = [s["section"] for s in sections]
    dups = sorted({i for i in ids if ids.count(i) > 1}, key=section_key)
    out_of_order = [b for a, b in zip(ids, ids[1:]) if section_key(b) <= section_key(a)]
    main = {int(re.match(r"\d+", i).group()) for i in ids}
    missing = sorted(set(range(1, max(main) + 1)) - main)
    longest = max(chunks, key=lambda c: len(c["text"]))
    print(f"มาตรา: {len(sections)}  | chunks: {len(chunks)}  | ยกเลิก: {sum(c['repealed'] for c in chunks)}")
    print(f"มาตราแรก–สุดท้าย: {ids[0]} – {ids[-1]}  | หมวด: {len({s['chapter'] for s in sections})}")
    print(f"เลขมาตราหลักที่ขาด: {missing or 'ไม่มี'}")
    print(f"มาตราซ้ำ: {dups or 'ไม่มี'}  | เรียงผิดลำดับ: {out_of_order or 'ไม่มี'}")
    print(f"แบ่งหลาย chunk: {sorted({c['section'] for c in chunks if c['parts'] > 1}, key=section_key)}")
    print(f"chunk ยาวสุด: {longest['id']} ({len(longest['text'])} ตัวอักษร)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", help="แสดงข้อความของมาตรานี้ เช่น 32 หรือ 4/1")
    args = ap.parse_args()

    sections = parse_sections(PDF_PATH)
    chunks = to_chunks(sections)

    if args.show:
        for c in chunks:
            if c["section"] == args.show:
                print(f"[{c['id']}] {c['chapter']}\n{c['text']}\n")
        return

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    report(sections, chunks)
    print(f"บันทึกแล้ว: {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
