# Prompt: write my project report on "Adaptive RAG"

You are helping me write the report for my college project (external evaluation and viva). Everything you need is in this file.

## How to work

1. **Read this whole file first.** Then reply with only: a proposed table of contents, and the list of things you still need from me. Ask me for my college report format (page limit, font, citation style, cover page details) if I have not given it.
2. **Write the report one chapter at a time.** The project is finished and all results are in this file.
3. **Use the 7 screenshots I am sending with this file.** Section 12 tells you which is which, where it goes and what caption to use. If you cannot see one of them, ask me for it by file name.
4. **Never invent anything.** No made-up numbers, results, screenshots, user studies or references. Use only the numbers in this file or ones I send later. If something is missing, ask me.
5. **Be honest about results.** Do not claim adaptive routing beats hybrid search. It ties it (details below). Keep the limitations section.
6. **Verify references.** Check that every paper you cite exists and says what you claim.
7. **Writing style:** clear academic English that a student can explain in a viva. Explain each technical term the first time it appears. No hype.
8. **At the end**, also give me 25 likely viva questions with short answers, including "why is this special when ChatGPT exists?" and "why React + FastAPI?".

---

# Project context

## 1. Summary
Adaptive RAG is an assistant that answers questions from any uploaded document. It picks a search method based on the question, cites where the answer came from, checks its own answer against the source, and says "not found" when the document does not contain the answer. The built-in example document is the Constitution of India.

RAG = Retrieval-Augmented Generation: search the document first, then give the found text to an AI model to write the answer.

## 2. Problem statement
- Large language models invent answers and references (hallucination).
- Basic RAG searches the same way for every question and trusts whatever the search returns.
- In law, college rules or company policy, a confident wrong answer is worse than no answer.

## 3. Objectives
1. Answer questions from any PDF, DOCX, TXT or MD file.
2. Choose the search method per question.
3. Cite the file, article or section, and PDF page.
4. Refuse instead of guessing when the answer is not present.
5. Detect weak search results, unsupported sentences and contradicting sources.
6. Evaluate the system with measurable, reproducible numbers.

## 4. Architecture

```mermaid
flowchart TD
    A[User uploads a document] --> B[Extract text]
    B --> C[Split into chunks]
    C --> D[Build two indexes: vector + keyword]
    Q[User asks a question] --> S[Correct typos]
    S --> R{Router: what kind of question?}
    R -->|Article number, exact words| K[Keyword search]
    R -->|Conceptual| V[Vector search]
    R -->|General| H[Hybrid search]
    R -->|Comparison or multi-part| X[Split and search each part]
    R -->|Greeting| N[No search]
    D --> K & V & H & X
    K & V & H & X --> G{Are the results good?}
    G -->|Weak| T[Retry differently, max 2 retries]
    T --> G
    G -->|Still weak| NF[Not found]
    G -->|Good| L[Gemini writes the answer with citations]
    L --> VE[Verify each sentence against the source]
    VE --> CO[Check whether sources contradict each other]
    CO --> O[Answer + citations + proof]
```

## 5. Modules

### 5.1 Text extraction
Reads PDF (pypdf), DOCX (python-docx), TXT and MD. Scanned PDFs are rejected because there is no OCR.

### 5.2 Chunking
Text is split along its structure (articles, numbered clauses). Where no structure is found, it uses 200-word windows with a 40-word overlap that never cross a page.

### 5.3 Indexing
- Vector index: `BAAI/bge-small-en-v1.5` embeddings stored in FAISS. Finds text with similar meaning.
- Keyword index: BM25. Finds exact words and numbers.
- Each document collection has its own separate indexes.

### 5.4 Adaptive router
Rule-based. Returns a method, a reason and a confidence.

| Question type | Method |
|---|---|
| Greeting or small talk | None (no search) |
| Comparison ("Art 19 vs 21") or multi-part | Decompose: search each part, merge |
| Article number, exact quote, code or number | Keyword (BM25) |
| Long conceptual question | Vector |
| Anything else | Hybrid: vector + keyword, merged with Reciprocal Rank Fusion |

### 5.5 Spell correction
Obvious typos are corrected against the document's own vocabulary before searching.

### 5.6 Answer generation
Gemini (`gemini-3.1-flash-lite`) writes the answer from the retrieved passages, with citations. Calls are rate-limited, retried and cached on disk.

### 5.7 Corrective retrieval
A local cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) grades the retrieved passages. If they look weak, the system retries with another method, then with a keyword rewrite of the question (at most 2 retries). If still weak, it refuses without calling the LLM. Threshold (-5) was chosen on the dev split only.

### 5.8 Sentence verification
Each answer sentence is checked against the passages with a small NLI (Natural Language Inference) model, `cross-encoder/nli-deberta-v3-xsmall`. NLI tells whether one text supports another. Each sentence gets supported/unsupported, a score, the source page and the exact supporting text.

### 5.9 Contradiction detector
Top passages on the same topic are compared pairwise. Numbers with units decide first (for example "75 percent" vs "65 percent"); otherwise the NLI model decides.

### 5.10 Interfaces
- **Streamlit app** (first version, kept as a backup): Chat, Compare and Scores screens.
- **New web app**: React 19 + Vite frontend, PDF.js for viewing sources, FastAPI backend calling the same Python engine. Chat, Compare and Scores screens.
- Compare = run one question through different search methods. Scores = evaluation results for the built-in collection.

## 6. Tech stack
| Layer | Technology |
|---|---|
| Language | Python, JavaScript |
| Embeddings and local models | sentence-transformers |
| Vector search | FAISS |
| Keyword search | rank-bm25 |
| Framework layer | langchain-core |
| LLM | Google Gemini API |
| Backend | FastAPI |
| Frontend | React 19, Vite, PDF.js |
| Testing | pytest, with a fake LLM so tests make no API calls |
| Version control | Git, GitHub |

Repository: https://github.com/Hahashul/adaptive-rag (public, final version).

## 7. Dataset
- Constitution of India, official Legislative Department pocket edition (May 2022), 404 PDF pages.
- Hand-written evaluation questions split into dev (49) and test (23). Ground truth is the article and PDF page.
- Contradiction demo: two made-up college rulebooks (2023, 2024) and a campus guide.

## 8. Results so far

### 8.1 Retrieval
hit@5 = the right passage is in the top 5 results. MRR (Mean Reciprocal Rank) = how close to the top it is.

| Split | Method | hit@5 | MRR | Time (ms) |
|---|---|---|---|---|
| dev | Vector | 0.83 | 0.68 | 16.8 |
| dev | Keyword | 0.75 | 0.69 | 2.4 |
| dev | Hybrid | 0.89 | 0.77 | 20.6 |
| dev | **Adaptive** | 0.89 | 0.77 | 17.7 |
| test | Vector | 0.81 | 0.72 | 18.0 |
| test | Keyword | 0.94 | 0.79 | 2.2 |
| test | Hybrid | 0.94 | 0.80 | 20.9 |
| test | **Adaptive** | 0.94 | 0.81 | 17.5 |

These were measured before corrective retrieval was added. With corrective retrieval on dev, hit@5 (0.89) and MRR (0.77) are unchanged.

### 8.2 Other measurements
- "Not found" accuracy (with the LLM): 10/10 on dev, 5/5 on test.
- Corrective retrieval: unanswerable dev questions refused at the retrieval stage, before any LLM call, rose from 2/10 to 6/10. Time per question rose from about 25 ms to about 250-300 ms.
- Sentence verification, 35 hand-labelled pairs: accuracy 0.94; flagging unsupported sentences has precision 1.00 and recall 0.88. About 0.3 s per sentence.
- Contradiction detector: found 3/3 planted conflicts on calibration questions and 2/3 on held-out questions, with no false alarms on 14 control questions.
- Router agreement with hand labels: 30/41 on dev, 12/18 on test.
- Typos: on dev, adaptive scored 0.75 vs 0.50 for hybrid.

### 8.3 End-to-end comparison
46 dev questions (36 answerable, 10 unanswerable), real Gemini, final version of the system.

| System | Correct answers (of 36) | Wrong answers | Refused an answerable question | Refused an unanswerable question (of 10) | Wrong citations |
|---|---|---|---|---|---|
| LLM alone, no document | 36 | 0 | 0 | 10 | 71 of 71 |
| Basic vector RAG | 28 | 1 | 7 | 10 | 0 of 60 |
| This project | 30 | 2 | 4 | 10 | 0 of 66 |

How to read it:
- "Correct" means it answered and cited an expected article. A citation counts as wrong if the article is not on the cited PDF page.
- The LLM alone knows the Constitution and names the right articles, but every page citation it gave was wrong for this PDF.
- Against basic RAG it is a modest improvement: 2 more correct and 3 fewer wrongful refusals, at the cost of 1 more wrong answer. The sample is small; do not claim statistical significance.

### 8.4 Adversarial testing ("break it live")
Before the demo the system was attacked with trick inputs and its code was reviewed.
- Handled from the start: a non-existent article number on its own, off-topic questions, instructions injected into the question, empty input, very long input, corrupt or blank files, oversized uploads, unsafe file names.
- Found and fixed: short sentences such as "No." being dropped from the displayed answer; spell correction changing real words ("privacy" to "privy"); sentences verified against a passage other than the one cited; a way for uploaded text to break out of the prompt's document delimiters; false premises ("since Article 21 was repealed...") and comparisons with a missing article ("Article 19 vs Article 9999"); correct answers rejected because of an introductory phrase such as "according to the 2024 rules".
- False-premise handling is narrow: it covers "Article N was repealed/abolished/deleted..." style questions and comparisons with a missing article number.

### 8.5 Automated tests
Final version: 198 tests passed, 6 skipped (the skipped ones are opt-in, such as tests that call the live API).

## 10. Limitations
- Adaptive matches the best fixed method (hybrid); it does not clearly beat it. On dev comparison questions it is worse (0.67 vs 1.00).
- Dev hit@5 is 0.89, just under our 0.90 target.
- Router labels were written by one person.
- The test split was run twice; retrieval numbers did not change between runs.
- The sentence verification test pairs were written by the builder, and the set is small (35).
- Evaluation scores exist only for the Constitution, not for uploaded documents.
- No OCR for scanned PDFs.
- A typo that is itself a word in the document is not corrected.
- Citation pages are PDF pages, not printed page numbers.
- The sentence checker can still flag or reject a heavily paraphrased correct answer.
- Answer writing depends on the Gemini API and its quota.

## 11. Status
All planned work is complete and on GitHub: core RAG and router, corrective retrieval, sentence verification, contradiction detector, Streamlit app, React + FastAPI web app, adversarial testing, comparison experiment, automated tests, README and demo script.

## 12. Screenshots

| File | Shows | Put it in | Suggested caption |
|---|---|---|---|
| `01-cited-answer.png` | Question on Article 21, verified answer, citation to p.42 | User interface | Answer with sentence verification and a page citation |
| `02-pdf-highlight.png` | Source PDF open beside the chat, Article 21 highlighted | User interface | Source verification: the supporting line highlighted on PDF page 42 |
| `03-retried-search.png` | Football question, three weak search attempts, then not found | Corrective retrieval | Corrective retrieval retrying twice and then refusing |
| `04-contradiction.png` | Attendance question, warning that two rulebooks say 65% and 75% | Contradiction detection | Contradiction detected between two versions of a rulebook |
| `05-upload-dialog.png` | Dialog for adding your own documents | User interface | Creating a collection from user documents |
| `06-compare.png` | One question run through different search methods | Evaluation | Comparing retrieval methods on the same question |
| `07-scores.png` | Evaluation scores screen | Results | Retrieval evaluation on the Constitution question set |

Note: screenshot 03 was taken with a mock answer model. Search, grading and the retries in it are real, and no model text is shown. Screenshots 01 and 04 use questions that ask the model to quote the source.

## 13. Future scope
OCR for scanned PDFs, Hindi questions, offline mode, voice input, automatic evaluation for uploaded documents.

## 14. Suggested chapters
1. Abstract
2. Introduction and problem statement
3. Literature review
4. System design and architecture
5. Implementation
6. User interface (mostly waits for screenshots)
7. Testing, evaluation and results
8. Limitations
9. Conclusion and future scope
10. References

## 15. Starting points for the literature review (verify each before citing)
- Lewis et al. (2020), Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
- Asai et al. (2023), Self-RAG
- Yan et al. (2024), Corrective Retrieval Augmented Generation
- Jeong et al. (2024), Adaptive-RAG. That paper routes by question complexity with a trained classifier; this project routes with rules, so describe it as inspired by the paper, not an implementation of it.
