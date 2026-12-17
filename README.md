# Adaptive RAG Assistant

Ask questions about your documents and get answers that point to the exact page and line they came from.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React_19-20232A?logo=react)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/tests-186_passing-2ea44f)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue)](LICENSE)

![An answer about Article 21 next to the PDF page it came from, with the source line highlighted](docs/screenshots/02-pdf-highlight.png)

## The problem

A language model will answer a question about a legal text fluently and attach a citation that looks right. Checking it means opening a 400-page PDF and hunting for the line. And when the answer is not in the document at all, or two documents disagree, you often don't find out.

## What it does

- **Cites the page.** Click an answer sentence and the PDF opens with the source text highlighted.
- **Picks a search method per question.** Keyword for article numbers, vector for conceptual questions, hybrid when unsure, decompose for comparisons.
- **Retries, then refuses.** Weak search results trigger up to two retries. If they stay weak, it says "not found" without calling the LLM.
- **Checks its own sentences.** A local NLI model tests each sentence against the retrieved passages.
- **Flags contradictions.** If one rulebook says 65% and another says 75%, both are shown.
- **Works on your files.** Upload PDF, DOCX, TXT or MD. The demo collection is the Constitution of India.

## Screenshots

| | |
|---|---|
| Cited answer<br>![Cited answer about Article 21](docs/screenshots/01-cited-answer.png) | Sentence highlighted in the PDF<br>![Article 21 highlighted on PDF page 42](docs/screenshots/02-pdf-highlight.png) |
| A retried search that gives up<br>![Three weak search attempts, then not found](docs/screenshots/03-retried-search.png) | Sources that disagree<br>![Two rulebooks with different attendance rules](docs/screenshots/04-contradiction.png) |
| Add your own documents<br>![Upload dialog](docs/screenshots/05-upload-dialog.png) | Compare search methods<br>![One question through four search methods](docs/screenshots/06-compare.png) |
| Evaluation scores<br>![Evaluation scores page](docs/screenshots/07-scores.png) | |

Answers in the screenshots are from Gemini, prompted to quote the source.

## Architecture

```mermaid
flowchart TD
    Q[Question] --> R{Router}
    R -->|article number, exact term| K[BM25]
    R -->|conceptual| V[Vector search]
    R -->|unsure| H[Hybrid]
    R -->|comparison, multi-part| D[Decompose]
    K & V & H & D --> G{Cross-encoder:<br>passages good enough?}
    G -->|weak| T[Retry, at most twice] --> G
    G -->|still weak| N[Not found]
    G -->|good| L[Gemini writes a cited answer]
    L --> C{NLI check:<br>any sentence supported?}
    C -->|no| N
    C -->|yes| X[Contradiction check] --> A[Answer + page citations + trace]
```

## Results

**Retrieval**, hand-written questions about the Constitution (49 dev, 23 test):

| Method | hit@5 dev | hit@5 test | MRR dev | MRR test |
|---|---|---|---|---|
| Vector | 0.83 | 0.81 | 0.68 | 0.72 |
| Keyword (BM25) | 0.75 | 0.94 | 0.69 | 0.79 |
| Hybrid | 0.89 | 0.94 | 0.77 | 0.80 |
| **Adaptive** | 0.89 | 0.94 | 0.77 | 0.81 |

Adaptive routing **ties** the best fixed method (hybrid); it does not beat it on hit@5. It helps on typos (dev 0.75 vs 0.50) and is worse on dev comparison questions (0.67 vs 1.00).

**End to end**, 46 dev questions (36 answerable, 10 unanswerable), real Gemini:

| System | Correct answers | Wrong answers | Refused an answerable question | Refused an unanswerable question | Wrong citations |
|---|---|---|---|---|---|
| LLM alone | 36/36 | 0 | 0 | 10/10 | 71/71 |
| Basic vector RAG | 28/36 | 1 | 7 | 10/10 | 0/60 |
| This project | 30/36 | 2 | 4 | 10/10 | 0/66 |

Against basic RAG this is a **modest improvement**: 2 more correct and 3 fewer wrongful refusals, at the cost of 1 more wrong answer, on a small sample. The LLM alone knows the Constitution and names the right articles, but every page citation it gave was wrong for this PDF.

**Checks on their own**, small hand-made sets:

- Sentence verification: 0.94 accuracy on 35 labelled pairs (unsupported: precision 1.00, recall 0.88).
- Contradictions: 3/3 planted conflicts found on calibration questions, 2/3 on held-out ones, no false alarms on 14 controls.
- Unanswerable dev questions refused before any LLM call: 6/10 (2/10 without the retrieval grader).

## Tech stack

| Layer | Tools |
|---|---|
| UI | React 19, Vite, pdf.js (Streamlit fallback) |
| API | FastAPI, Uvicorn |
| Search | FAISS, `BAAI/bge-small-en-v1.5` embeddings, rank-bm25, reciprocal rank fusion |
| Checks | `ms-marco-MiniLM-L-6-v2` cross-encoder, `nli-deberta-v3-xsmall` |
| LLM | Gemini (`gemini-3.1-flash-lite` by default) |
| Tests | pytest, with a fake LLM |

## Engineering decisions and what I learned

- **Measure against the boring baseline.** Plain hybrid search turned out to be very hard to beat. Without the fixed-method columns, the router would have looked like a bigger win than it is.
- **Refuse before generating.** A small local grader costs about 250-300 ms per question and stops most hopeless questions without spending an API call.
- **Rules first, LLM second for routing.** Rules are free, fast and explainable; the model is asked only when no rule fits.
- **A verifier is another model that can be wrong.** It has passed a false age claim with a 0.99 score and rejected correct paraphrases. It needs its own evaluation and its limits stated.
- **React + FastAPI for the main app.** A clickable PDF viewer next to the chat was awkward in Streamlit; FastAPI keeps the ML code in Python and the API key on the server.

## Quick start

You need Python and Node.js.

1. Install and build:
   ```bash
   pip install -r requirements.txt
   cd web && npm install && npm run build && cd ..
   ```
2. Copy `.env.example` to `.env` and set `GEMINI_API_KEY`. No key? Set the environment variable `ADAPTIVE_RAG_FAKE_LLM=1` to use a mock model.
3. Run:
   ```bash
   python -m server.api      # http://127.0.0.1:8600
   ```
   Or the Streamlit version: `streamlit run app.py`

The Constitution PDF is included ([official source](https://cdnbbsr.s3waas.gov.in/s380537a945c7aaa788ccfcdf1b99b5d8f/uploads/2023/05/2023050195.pdf)). Local models download on the first run. To try the contradiction check, upload the files in `data/demo/conflicts/` as a new collection.

```bash
python -m pytest tests -q              # tests, no Gemini calls
python -m rag.evaluate dev --no-save   # retrieval scores, no Gemini calls
python -m scripts.eval_conflicts       # contradiction detector
```

A 3-minute demo script and viva questions are in [docs/DEMO.md](docs/DEMO.md).

## Folder map

```
app.py               Streamlit UI (fallback entry point)
server/              FastAPI server: JSON API + serves web/dist (main entry point)
web/                 React UI (Vite), builds to web/dist
rag/                 the engine: extraction, search, router, checks, answers
scripts/             evaluation scripts, run as python -m scripts.<name>
tests/               pytest suite
data/constitution/   the Constitution PDF
data/demo/           files for the contradiction demo
data/sample/         made-up rulebook used by tests
data/eval/           evaluation questions, saved scores, comparison summary
docs/                screenshots, demo script, viva questions
```

## Limits

- The sentence check is strict and imperfect. It can reject a correct answer that the model paraphrased heavily, and the app then shows "not found". It can also pass a false sentence that is worded almost like the source.
- Evaluation is on one document with questions written for this project. There is no evaluation for uploaded files.
- No OCR: scanned PDFs are rejected.
- A typo that is itself a real word in the document (e.g. "Governer") is not corrected.
- Citation pages are PDF pages, not printed page numbers.
- Local, single-user app: no accounts or authentication. Not ready to put on the internet as is.

## Licence

MIT, see [LICENSE](LICENSE). The Constitution text is a public government document.
