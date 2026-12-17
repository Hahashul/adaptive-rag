# Adaptive RAG Assistant

Upload any document (PDF, DOCX, TXT, MD) and ask questions about it. An adaptive router looks at each question and picks the search method that suits it: vector, keyword, hybrid, decompose or none. Answers come with citations (file, article or section, PDF page). If the document does not contain the answer, the assistant says "not found" instead of guessing. The built-in demo collection is the Constitution of India.

> Screenshot: _add `docs/screenshot.png` here_

## Quick start

```bash
pip install -r requirements.txt
```

1. Set your Gemini key in the environment or in a `.env` file in the project root (copy `.env.example`; `.env` is gitignored):
   ```
   GEMINI_API_KEY=your-key
   ```
   Optional: `GEMINI_MODEL` (default `gemini-3.1-flash-lite`), `GEMINI_RPM` (calls per minute, default 10). Replies are cached on disk in `cache/answers.json`, so asking the same thing twice costs nothing.
2. The Constitution PDF lives at `data/constitution/constitution_of_india.pdf`. It is the official Legislative Department pocket edition (May 2022, 404 PDF pages), downloaded from
   `https://cdnbbsr.s3waas.gov.in/s380537a945c7aaa788ccfcdf1b99b5d8f/uploads/2023/05/2023050195.pdf`
   (the `legislative.gov.in` links returned 404). If the file is missing, download it from that URL into that path. The embedding model (`BAAI/bge-small-en-v1.5`) downloads on the first run, and the Constitution index is built once (about 10 s), then reused.
3. Run:
   ```bash
   streamlit run app.py
   ```

### Web app (React + FastAPI)

```bash
cd web && npm install && npm run build && cd ..
python -m server.api            # http://127.0.0.1:8600
```

- The server binds to `127.0.0.1` only; the Gemini key stays on the server.
- `ADAPTIVE_RAG_FAKE_LLM=1` uses a mock model (no Gemini calls), handy for demos and UI checks.
- Development with hot reload: run `python -m server.api` and `cd web && npm run dev` (http://127.0.0.1:5173, proxies `/api`).
- `app.py` (Streamlit) still works as a fallback.

## How the adaptive router works

The router applies rules in order and returns a method, a reason and a confidence.

| Question type | Method |
|---|---|
| Greeting or small talk | none (no search) |
| Comparison ("Art 19 vs 21") or multi-part question | decompose (search each part, merge) |
| Article number, exact quote, code or number | keyword (BM25) |
| Long conceptual question | vector |
| Anything else | hybrid (vector + keyword, rank fusion) |

Obvious typos in the question are corrected against the document's own vocabulary before searching.

Your uploaded collections are your own files only: each is stored under `data/collections/` with a pickled BM25 index, so never copy in collections from someone else.

## Evaluation

Hand-written Constitution questions in `data/questions.csv`, split into dev (49) and test (23). Ground truth is the article and PDF page, checked against the parsed PDF. Metrics: hit@5 (right chunk in top 5), MRR (how high it ranks), not-found accuracy, and mean time per question.

| Split | Method | hit@5 | MRR | ms |
|---|---|---|---|---|
| dev | vector | 0.83 | 0.68 | 16.8 |
| dev | keyword | 0.75 | 0.69 | 2.4 |
| dev | hybrid | 0.89 | 0.77 | 20.6 |
| dev | **adaptive** | 0.89 | 0.77 | 17.7 |
| test | vector | 0.81 | 0.72 | 18.0 |
| test | keyword | 0.94 | 0.79 | 2.2 |
| test | hybrid | 0.94 | 0.80 | 20.9 |
| test | **adaptive** | 0.94 | 0.81 | 17.5 |

- Not-found accuracy: 10/10 on dev, 5/5 on test.
- Router agreement with my hand labels: 30/41 dev, 12/18 test. Caveat: this measures agreement with labels I wrote by question shape before looking at results, not retrieval quality, and one person labelled them. 16 of the 17 disagreements are short conceptual questions I labelled "vector" that the router sends to hybrid by design (hybrid retrieves them just as well), so the router was not bent to match the labels.
- **Adaptive matches the best fixed method (hybrid); it does not beat it.** Its gains are on typos (dev 0.75 vs 0.50 for hybrid), greetings, and slightly lower time. On dev comparisons it is worse than hybrid (0.67 vs 1.00).
- Dev hit@5 is 0.89, just under the 0.90 target.
- The test split was run twice before run logging existed (`data/eval/test_runs.log`). The second run came after a spelling fix and a greeting guard; retrieval numbers did not change (only router accuracy did). The tool now refuses another test run unless you pass `--force`, and logs every run with a timestamp.

Reproduce: `python -m rag.evaluate dev` (retrieval only, no LLM calls). Add `--answers` for the not-found check (uses Gemini; replies are cached in `data/eval/answer_cache.json`). `python -m rag.evaluate test` runs once (`--force` to repeat). Add `--no-save` to keep `data/eval/scores.json` untouched.

## Checks on every answer (local models, no LLM calls)

- **Corrective retrieval** (`rag/corrective.py`): a local cross-encoder grades the retrieved passages. If they look weak, it retries with another method, then with a keyword rewrite of the question (at most 2 retries), else it refuses without calling the LLM. The threshold (-5) was picked on the dev split only. Dev: hit@5 0.89 and MRR 0.77 unchanged, unanswerable questions refused at retrieval 6/10 (was 2/10), at a cost of about 250-300 ms per question (was about 25 ms). `scripts/calibrate_corrective.py`.
- **Sentence verification** (`rag/verify.py`): each answer sentence is checked against the passages with a small NLI model and gets supported/unsupported, a score, the source page and the exact span. On 35 hand-labelled pairs (written by the builder, threshold fixed at 0.5 in advance): accuracy 0.94, flagging unsupported sentences with precision 1.00 and recall 0.88. About 0.3 s per sentence. `scripts/eval_verify.py`.
- **Contradiction detector** (`rag/conflicts.py`): top passages are compared pairwise on the same topic; numbers with units decide ("75 percent" vs "65 percent"), otherwise the NLI model does. Demo: two made-up rulebooks plus a guide in `data/demo/conflicts/`. No false alarms on 14 control questions; it found 3/3 planted conflicts on the calibration questions and 2/3 on held-out ones. `scripts/eval_conflicts.py`.
- **Comparison harness** (`scripts/compare_systems.py`): LLM alone vs basic vector RAG vs this pipeline, counting wrong answers, made-up citations and correct refusals. Dry run by default (prints the call estimate); `--yes` makes cached, resumable calls. It has not been run live yet.

## Known limits

- No OCR: scanned PDFs are rejected ("No readable text").
- A typo that is itself a real word in the document (e.g. "Governer") is not corrected.
- Automatic evaluation for uploaded documents is not built yet; the scores above are for the Constitution only.
- Citation pages are PDF pages, not the printed page numbers.
- Gemini quota is limited: calls are rate-limited and retried twice, then the app shows "model busy".

## Project layout

```
app.py              Streamlit UI
rag/                extract, chunk, structure, articles, index, search,
                    router, spell, answer, pipeline, library (collections),
                    evaluate, llm (Gemini call, cache, rate limit), lc (LangChain layer)
data/constitution/  the Constitution PDF
data/sample/        made-up college rulebook used by tests
data/questions.csv  evaluation questions
data/eval/          saved scores
scripts/            sample builder and dev report
tests/              unit tests
```

## Tests

```bash
python -m pytest tests -q
```

Tests use a fake LLM and never call Gemini. The few live tests are skipped unless you set `RAG_LIVE_TESTS=1`.

## Licence

MIT, see `LICENSE`. The Constitution text is a public government document.
