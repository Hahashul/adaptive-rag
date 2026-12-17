# Adaptive RAG Assistant

Upload any document (PDF, DOCX, TXT, MD) and ask questions about it. An adaptive router looks at each question and picks the search method that suits it: vector, keyword, hybrid, decompose or none. Answers come with citations (file, article or section, PDF page). If the document does not contain the answer, the assistant says "not found" instead of guessing. The built-in demo collection is the Constitution of India.

![An answer with a supported sentence, a flagged sentence and a page citation](docs/screenshots/01-cited-answer.png)

## Features

- **Cited answers.** File, article or section, and PDF page. Click a sentence or citation and the PDF opens on that page with the text highlighted.
- **Sentence checks.** Each sentence is checked against the retrieved passages; unsupported ones are underlined in red.
- **Retried search.** Weak results trigger up to two retries. If they are still weak, the app says "not found" without calling the LLM.
- **Contradictions.** If two sources give different numbers for the same rule, both are shown side by side.
- **How it thought.** Every answer shows the chosen method, the reason, each search attempt and its score.
- **Your documents.** Upload PDF, DOCX, TXT or MD (50 MB in total) as a named collection.
- **Compare and Scores.** Run one question through all four search methods, or read the evaluation results in the app.

## Screenshots

Taken with the mock model (`ADAPTIVE_RAG_FAKE_LLM=1`). Search, checks and highlighting are real; the answer text is a quote from the top passage, and the "astronaut on the moon" sentence is planted on purpose to show what a flagged sentence looks like.

| | |
|---|---|
| Sentence highlighted in the PDF<br>![Article 21 highlighted on PDF page 42](docs/screenshots/02-pdf-highlight.png) | A retried search that gives up<br>![Three weak search attempts, then not found](docs/screenshots/03-retried-search.png) |
| Sources that disagree: 65% vs 75%<br>![Two rulebooks with different attendance rules](docs/screenshots/04-contradiction.png) | Add your own documents<br>![Upload dialog](docs/screenshots/05-upload-dialog.png) |
| Compare search methods<br>![One question through four search methods](docs/screenshots/06-compare.png) | Scores<br>![Evaluation scores page](docs/screenshots/07-scores.png) |

A 3-minute demo script and viva questions are in [docs/DEMO.md](docs/DEMO.md).

## Quick start

You need Python and Node.js (Node only to build the web app).

1. Install:
   ```bash
   pip install -r requirements.txt
   ```
2. Set your Gemini key in the environment or in a `.env` file in the project root (copy `.env.example`; `.env` is gitignored):
   ```
   GEMINI_API_KEY=your-key
   ```
   Optional: `GEMINI_MODEL` (default `gemini-3.1-flash-lite`), `GEMINI_RPM` (calls per minute, default 10). Replies are cached on disk in `cache/answers.json`, so asking the same thing twice costs nothing.
3. The Constitution PDF lives at `data/constitution/constitution_of_india.pdf`. It is the official Legislative Department pocket edition (May 2022, 404 PDF pages), downloaded from
   `https://cdnbbsr.s3waas.gov.in/s380537a945c7aaa788ccfcdf1b99b5d8f/uploads/2023/05/2023050195.pdf`
   (the `legislative.gov.in` links returned 404). If the file is missing, download it from that URL into that path. The models download on the first run, and the Constitution index is built once, then reused.

### Web app (React + FastAPI)

```bash
cd web && npm install && npm run build && cd ..
python -m server.api            # open http://127.0.0.1:8600
```

- The server binds to `127.0.0.1` only; the Gemini key stays on the server.
- Another port: set `PORT`. No key or no quota: set `ADAPTIVE_RAG_FAKE_LLM=1` for the mock model (PowerShell: `$env:ADAPTIVE_RAG_FAKE_LLM=1`).
- The first question is slower while the local models load.
- To try the contradiction check, add the files in `data/demo/conflicts/` as a new collection and ask "What attendance is needed to take the final exam?".
- Development with hot reload: run `python -m server.api` and `cd web && npm run dev` (http://127.0.0.1:5173, proxies `/api`).

### Streamlit fallback

```bash
streamlit run app.py
```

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
- **Comparison harness** (`scripts/compare_systems.py`): LLM alone vs basic vector RAG vs this pipeline, counting wrong answers, made-up citations and correct refusals. Dry run by default (prints the call estimate); `--yes` makes cached, resumable calls. Result below.

## Comparison with an LLM alone and with basic RAG

10 dev questions about the Constitution, real Gemini:

| System | Correct | Wrong citations | Refused an answerable question |
|---|---|---|---|
| LLM alone | 10/10 | 20/20 | 0 |
| Basic vector RAG | 9/10 | 0/19 | 1 |
| This pipeline | 9/10 | 0/23 | 1 |

- **This is a tie with basic RAG** on this sample. It does not show that the adaptive pipeline answers better.
- The LLM alone knows the Constitution and often names the right article, but its page numbers were wrong for this PDF. A citation counts as wrong if the article does not exist or the page is wrong.
- The sample has no unanswerable questions, so it says nothing about refusing to guess.
- 10 questions is small: one question is 10 percentage points.

## Known limits

- On the retrieval test set, adaptive routing matches the best fixed method (hybrid). It does not beat it.
- The sentence check can be wrong. For example, it scored "at least thirty years old to be President" as supported (0.99), which is false (the age is thirty-five). Green means "close to a source passage", not "proved".
- The contradiction detector missed 1 of 3 held-out planted conflicts.
- At retrieval, 4 of 10 unanswerable dev questions still get through and rely on the LLM to say "not found".
- The evaluation questions were written and labelled by us, on one document. There is no evaluation for uploaded documents.
- No OCR: scanned PDFs are rejected ("No readable text").
- A typo that is itself a real word in the document (e.g. "Governer") is not corrected.
- Citation pages are PDF pages, not the printed page numbers.
- Gemini quota is limited: calls are rate-limited and retried twice, then the app shows "model busy".
- It is a local, single-user app: no accounts, no authentication, bound to `127.0.0.1`. It is not ready to put on the internet as is.

## Project layout

```
web/                React UI (Vite), builds to web/dist
server/             FastAPI server: JSON API + serves web/dist
app.py              Streamlit UI (fallback)
docs/               screenshots, demo script and viva questions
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
