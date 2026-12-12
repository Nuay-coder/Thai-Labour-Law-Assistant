# Thai Labour Law Q&A (RAG)

**English** | [ภาษาไทย](README.th.md)

Ask about Thailand's Labour Protection Act B.E. 2541 (1998) in everyday Thai and get an answer that cites the sections it is based on. Semantic search (BGE-M3) finds the relevant sections, Qwen2.5 7B answers from that text, and every answer lets you open the full text of the sections it cites. Everything runs locally with Ollama: no API key, no cost.


https://github.com/user-attachments/assets/5e81e046-1386-4b36-94c6-c0ea88dcdd51



## Highlights
- **The correct section is ranked first for 74% of test questions and is in the top 3 for 97%,** and 34 of 40 answers are fully correct.
- **Search design chosen by measurement.** An ablation compared semantic search, BM25 (with PyThaiNLP word segmentation) and a hybrid of both. BM25 pushed wrong sections up for everyday-Thai questions, so the default is semantic search only (MRR 0.86 vs 0.72 for the hybrid).
- **Grounded answers.** The model is told to answer only from the retrieved sections and to cite them. Citations that are not in the retrieved text are flagged. Questions far from every section may be answered "not found in the law" instead of a guess.
- **Tuned for Thai legal text.** Everyday words get legal terms added (โอที/OT → ค่าล่วงเวลา/overtime pay), and numbers the law writes as words ("สามปี", three years) are converted to digits before the model reads them.
- **Code does the number comparisons.** The 7B model often picked the wrong severance tier (for example, putting 5 years of service in the 1–3 year tier) even when the text was clear. The code now reads the length of service from the question, finds the matching range in the retrieved law, and points the model to it.

## How it works
1. `ingest.py` cleans the law PDF and splits it into 187 sections (`data/sections.jsonl`).
2. `build_index.py` embeds each section with BGE-M3 into ChromaDB. It also builds a BM25 index, which is used only for the comparison below.
3. A question gets legal terms added and is embedded, and the 5 closest sections are kept.
4. If even the closest section has a similarity below 0.56, the prompt allows the answer "ไม่พบในตัวบท" (not found in the law).
5. If the question states a length of service ("ทำงานมา 5 ปี", worked 5 years) and a retrieved section sets amounts by service ranges, the code adds a note naming the matching range.
6. Qwen2.5 7B (temperature 0) answers from those sections and cites them. The app shows the answer and the source text.

Models, top-k, search weights and the threshold are environment variables at the top of `src/rag.py`.

## Results

`uv run src/eval.py`: 40 questions, 35 in scope and 5 out of scope.

| Metric | Value |
|---|---|
| Retrieval hit@1 / hit@3 / hit@5 | 74% / 97% / 97% |
| Retrieval MRR | 0.86 |
| Answer contains all key facts | 30/35 |
| Cites the correct section | 33/35 |
| Says "not found" although the law has the answer | 0/35 |
| Out-of-scope questions answered "not found" | 4/5 |
| Overall correct | 34/40 (85%) |
| Average time per answer (Mac M4, 16 GB) | ~29 s |

The question set is small and self-written, and the prompt was adjusted after seeing these results, so expect lower scores on new questions. Answers are graded by keywords and were also checked by hand. Per-question answers are in [`results/eval_qwen2.5_7b.json`](results/eval_qwen2.5_7b.json).

**Search ablation** (`uv run src/eval.py --ablation`, 35 in-scope questions)

| Search | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| **Semantic + synonyms (default)** | **74%** | **97%** | 97% | **0.86** |
| Semantic, no synonyms | 69% | 91% | 100% | 0.82 |
| Hybrid (semantic 2 : BM25 1, RRF) + synonyms | 60% | 86% | 94% | 0.72 |
| Hybrid, no synonyms | 57% | 91% | 97% | 0.73 |
| BM25 + synonyms | 43% | 66% | 71% | 0.54 |

The first version of this project used the hybrid. Switching to semantic search raised MRR from 0.72 to 0.86, yet answers stayed at 32/40. Search explains three of the six questions that changed: two the hybrid missed are now correct, and one is lost because its section dropped out of the top 5. The other three (one gained, two lost) and most remaining errors come from how the 7B model reads the law, so search is no longer the main bottleneck. This choice was made after seeing these test questions, so it may also be slightly optimistic.

Adding the service-range matching then raised answers to 34/40: the two severance questions with a wrong tier (8 months and 12 years) are now correct. A one-line prompt change made in the same round (do not invent wage figures) also moved two answers, one up and one down. The matching was written after seeing those two failures. It was checked on 11 new questions that are not in the test set, including questions about age rather than service, which it correctly ignores.

## Quickstart

Needs [Ollama](https://ollama.com/download), [uv](https://docs.astral.sh/uv/getting-started/installation/) and about 7 GB of disk space.

```bash
git clone https://github.com/Nuay-coder/Thai-Labour-Law-Assistant.git
cd Thai-Labour-Law-Assistant
ollama pull bge-m3 && ollama pull qwen2.5:7b
uv sync
uv run src/build_index.py     # once, under a minute
uv run src/app.py             # open http://localhost:7860
```
- Ollama must be running (`ollama serve`, or open the Ollama app). If anything is missing, the app shows the command to run.
- From the terminal: `uv run src/rag.py "ลาป่วยได้กี่วัน ได้เงินไหม"` (How many sick days, and are they paid?).
- Tested only on macOS (Apple M4, 16 GB RAM) with Python 3.12.

## Project structure
| Path | Purpose |
|---|---|
| `src/ingest.py` | PDF → cleaned text → one record per section |
| `src/build_index.py` | Builds the semantic index (Chroma) in `index/`, plus BM25 for the ablation |
| `src/rag.py` | Settings, setup checks, retrieval and answer generation; also a CLI |
| `src/app.py` | Gradio web app |
| `src/eval.py` | Scores retrieval and answers on `eval_questions.jsonl`, and runs the search ablation |
| `data/` | Original law PDF and the cleaned sections |
| `results/` | Per-question evaluation results |

## Limitations
- Not legal advice. About 1 in 7 test answers were wrong. Check the cited sections or call the Department of Labour Protection and Welfare hotline, 1546.
- Covers this one Act only. Ministerial regulations, social security, workmen's compensation and court decisions are not included.
- The law text is as of 12 December 2026 (amendments up to No. 9, 2025). After a new amendment, rerun `src/ingest.py` and `src/build_index.py` on the new PDF.
- Arithmetic is error-prone. For example, it computed the hourly wage for a 30,000 baht salary as 1,000 baht instead of 125, and it can treat a monthly salary as a daily wage. Service-range matching is done in code, but only for ranges written as "ครบ A แต่ไม่ครบ B" (in this Act, the severance tiers).
- Questions worded very differently from the law may not find the right section, and out-of-scope detection is imperfect.
- No conversation memory, and an answer takes about 30 seconds.
- The section parser is built for this PDF's layout.

## Credits
Law text from the [Office of the Council of State](https://searchlaw.ocs.go.th) (statutes are not copyrighted under Section 7 of the Thai Copyright Act). Models: [Qwen2.5](https://ollama.com/library/qwen2.5) and [BGE-M3](https://ollama.com/library/bge-m3). Icons drawn after [Lucide](https://lucide.dev) (ISC).

## License
Code: MIT, see [LICENSE](LICENSE).
