# Demo script and viva questions

## Before you start

1. `cd web && npm install && npm run build && cd ..`, then `python -m server.api` and open http://127.0.0.1:8600.
2. Add the files in `data/demo/conflicts/` as a collection called **Conflicts demo**.
3. Ask every demo question once beforehand, with exactly the wording below. This loads the local models and caches the Gemini replies, so the live run is fast and uses no quota. Keep the "quote" wording: the sentence checker often rejects paraphrased answers and shows "not found".
4. No internet or quota: start the server with `ADAPTIVE_RAG_FAKE_LLM=1`. Say that the answer text is from a mock model; search, checks and highlighting are still real.

## 3-minute demo

| Time | Do | Say |
|---|---|---|
| 0:00 | Show the empty chat, collection **Constitution of India** | "You can ask a chatbot about the Constitution, but you can't tell when it's making things up. This answers from the document and shows you the page." |
| 0:20 | Ask `What does Article 21 say about life and personal liberty? Reply with only the sentence from the Article, no introduction.` | "Every answer has a citation: article, part and page. Each sentence is also checked against the source." |
| 0:45 | Click the supported sentence | "And I don't have to trust it. One click opens the real PDF on page 42 with the line highlighted." |
| 1:10 | Close the PDF, open **How it thought** | "This is the adaptive part. The router looked at the question and chose a search method; here is which one and why. A different question gets a different method." |
| 1:35 | New chat, ask `Who won the football world cup in 2022?`, open **How it thought** | "Now something that isn't in the document. It searched, saw the results were weak, retried twice, and then said not found. It didn't call the model at all." |
| 2:05 | Switch to **Conflicts demo**, set Search method to **Hybrid**, ask `What attendance is needed to take the final exam in 2024? Quote only.` | "Real folders have old and new versions of the same rule. One rulebook says 65 percent, the other says 75. It shows both instead of silently picking one." |
| 2:30 | Open **Scores** | "We measured it. Adaptive routing matches the best single search method at 94% hit@5 on the test questions. It doesn't beat it, and we say so." |
| 2:50 | Stay on Scores | "So: answers you can check, a refusal when the answer isn't there, and a warning when your sources disagree." |

If you have extra time: **Compare** runs one question through all four search methods, and **Add documents** takes your own PDF.

## 15 viva questions

**1. What is RAG?**
Retrieval-augmented generation. First search the documents for relevant passages, then give only those passages to the language model and ask it to answer from them.

**2. Why not just use ChatGPT?**
ChatGPT may know the answer, but you can't verify where it came from, and it doesn't know your private files. In our 46-question test the LLM alone got all 36 answerable questions right, but all 71 of its citations were wrong for our PDF. Ours cited 66 times with no wrong citations.

**3. So is your system better than basic RAG?**
Modestly, in what we measured: 30 correct out of 36 against 28, and 4 wrongful refusals against 7, but 2 wrong answers against 1. Both refused all 10 unanswerable questions. What we add is the retry, the sentence check, the contradiction warning and the trace. A larger test would be needed to claim more.

**4. What makes it "adaptive"?**
A router picks the search method per question: keyword for article numbers and exact terms, vector for long conceptual questions, hybrid when unsure, decompose for comparisons, and no search for greetings. It is mostly rules, so it is fast and explainable.

**5. What is the difference between vector search and BM25?**
Vector search compares meaning, using embeddings (text turned into numbers). BM25 compares words, giving more weight to rare ones. "Article 300A" suits BM25; "can the state take my land" suits vector.

**6. How does hybrid search combine them?**
Reciprocal rank fusion: each passage gets points based on its position in each list, and the points are added. It uses ranks, so the two different score scales don't matter.

**7. How do you split the documents?**
The Constitution is split along its own structure (articles), and each chunk keeps its article number and PDF page. That is what makes the citation possible.

**8. How do you decide the answer is not in the document?**
A cross-encoder (a model that reads question and passage together) grades the retrieved passages. Below a threshold tuned on the dev set, we retry up to twice, then refuse. The prompt also tells the LLM to say not found if the passages don't answer.

**9. How do you detect hallucinations?**
Each answer sentence is checked against the passages with an NLI model, which judges whether one text supports another. Unsupported sentences are marked red. It reached 0.94 accuracy on 35 hand-labelled pairs, and it does make mistakes.

**10. How does contradiction detection work?**
Top passages on the same topic are compared in pairs. If they give different numbers with the same unit (65 percent vs 75 percent), that is a conflict; otherwise the NLI model decides. It found 2 of 3 held-out planted conflicts.

**11. How did you evaluate it?**
49 dev and 23 test questions with the correct article and page. We report hit@5 (right passage in the top 5) and MRR (how high it ranked). Tuning was done on dev. On test, adaptive gets 0.94 hit@5 and 0.81 MRR.

**12. If adaptive only ties with hybrid, why build it?**
It helps on some question types (typos, greetings) and is slightly faster on plain retrieval, but loses on some dev comparisons. The honest result is that hybrid is a very strong default. The router also makes each decision visible and measurable.

**13. Why React + FastAPI instead of only Streamlit?**
The main feature is checking an answer against its source: clickable sentences, a PDF viewer with highlights, a side panel. That is awkward in Streamlit and natural in React. FastAPI keeps the backend in Python, next to the ML code, and keeps the API key on the server. Streamlit still works as a fallback.

**14. What runs locally and what goes to Gemini?**
Parsing, embeddings, search, grading, sentence checks and contradiction detection run locally. Only the question and the retrieved passages go to Gemini to write the answer (and, for unclear questions, a routing call).

**15. What are the limitations and what would you do next?**
No OCR, one main evaluation document, a comparison on only 46 questions, and a sentence checker that can be fooled by near-identical wording with a wrong number. Next: OCR, a larger evaluation including other documents, and a number-aware sentence check.
