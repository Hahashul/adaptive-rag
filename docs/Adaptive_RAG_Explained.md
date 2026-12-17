# Your project, explained like you're 10

Read it once top to bottom. Each part builds on the one before.

---

## 1. The story

Imagine you have an exam tomorrow and a book with 404 pages.

You have a friend who is very smart and has read *everything*. You ask them a question and they answer instantly. But they have one bad habit: **when they don't remember something, they make it up.** And they say it so confidently that you believe them. You ask "which page?" and they say "page 14!" You open page 14. It's not there.

That friend is **ChatGPT**.

So you make a new rule for your friend:

> "You are not allowed to answer from memory. First open the book, find the page, read it, and only then answer. And show me the page. If it's not in the book, say *I don't know*."

**That rule is your whole project.**

---

## 2. What does "Adaptive RAG" mean?

RAG is three words:

| Letter | Word | Meaning |
|---|---|---|
| **R** | Retrieval | Go **find** the right page |
| **A** | Augmented | **Give** that page to the AI |
| **G** | Generation | The AI **writes** the answer from it |

So RAG = **find, give, write.**

And **Adaptive** = it **changes how it searches** depending on what you asked.

---

## 3. What happens when you ask a question

Let's follow one question: *"What does Article 21 say?"*

```mermaid
flowchart TD
    A[1. You ask a question] --> B[2. Fix spelling mistakes]
    B --> C[3. Decide HOW to search]
    C --> D[4. Search the book]
    D --> E{5. Did I find something good?}
    E -->|No| F[Try again another way, 2 more times]
    F --> E
    E -->|Still no| G[Say: Not found]
    E -->|Yes| H[6. Give the pages to Gemini to write an answer]
    H --> I[7. Check every sentence against the book]
    I --> J[8. Check if two pages disagree]
    J --> K[9. Show the answer + the page number]
```

Now let's understand each step.

---

## 4. Before any question: cutting the book

A 404-page book is too big to search in one piece. So when you upload it, we **cut it into small pieces**, like cutting a pizza into slices.

- Each slice is called a **chunk**.
- We cut smartly: one Article stays together. If a document has no articles or clauses, we cut every 200 words, and let slices overlap by 40 words so a sentence isn't lost at the cut.
- Each slice gets a sticker: *"I am from Article 21, page 42."* That sticker is how we show you the page later.

---

## 5. The three ways to search

Think of a librarian.

### Keyword search (BM25)
You say **"Article 21"**. The librarian looks for those *exact words*.
- Great for: numbers, names, exact words
- Bad at: if you use different words than the book

### Vector search
You say **"can the police just lock me up?"**. The book never says "lock me up". But this librarian understands **meaning**, and brings you the page about personal liberty.

How? Every slice is turned into a list of numbers called an **embedding**. Text with similar meaning gets similar numbers, like houses of friends being on the same street. Your question also becomes numbers, and we look for its closest neighbours.
- The model that makes the numbers: `bge-small-en-v1.5`
- The tool that finds the nearest ones fast: **FAISS**
- Great for: ideas and meaning
- Bad at: exact numbers

### Hybrid search
**Ask both librarians** and combine their lists. If a page is near the top of both lists, it's probably the right one. The method for combining is called **Reciprocal Rank Fusion**: points for being high in each list, then add the points.

---

## 6. The router: who picks the librarian?

The **router** is like the receptionist at a hospital. You tell them your problem and they send you to the right doctor.

| You ask | It thinks | It sends you to |
|---|---|---|
| "hi" | That's just a greeting | Nobody, no search needed |
| "Article 32" | There's a number | Keyword |
| A long question about an idea | They want meaning | Vector |
| "Compare Article 19 and 21" | That's two questions | **Decompose**: split it, search each, join |
| Anything else | Not sure | Hybrid |

**This is the "adaptive" part.** The router uses simple rules, so we can always explain why it chose what it chose.

---

## 7. Spelling fix

You type *"maraige"*. The book says *"marriage"*. Without help, keyword search finds nothing.

So we compare your word with the words that actually exist in the book, and fix obvious mistakes first.

---

## 8. "Wait, is this any good?" (Corrective retrieval)

You ask: *"Who won the football world cup in 2022?"*

The search will still bring back *some* pages, because search always brings something. A dumb system would hand those to the AI and get nonsense.

Ours has a **teacher who grades the search result first** (a small model called a **cross-encoder**):

1. "These pages have nothing to do with football. **Fail.** Search again."
2. Tries another search method. "Still bad. **Fail.**"
3. Tries again with only the important words. "Still bad."
4. **"Not found."** And it never even bothers Gemini.

---

## 9. Writing the answer

If the pages are good, we send them to **Gemini** (Google's AI) with a note:

> "Answer using only these pages. Say which page. If it's not here, say not found."

Gemini is only the **writer**. It is not the one who knows things. The book is.

---

## 10. "Prove it" (Sentence verification)

Gemini could *still* sneak in something made up. So we don't trust it.

A second small model acts like a **strict examiner checking a copy**. It takes each sentence of the answer and asks: *"Does the book actually say this?"*

- Yes → the sentence is marked **supported**, and you can click it to see the line highlighted in the PDF
- No → it is marked **red**
- Nothing is supported at all → we show **Not found**

This kind of model is called **NLI** (Natural Language Inference). All it does is read two texts and say whether the first one proves the second.

---

## 11. "These two don't agree" (Contradiction detector)

You upload two college rulebooks.
- 2023 book: *you need **75%** attendance*
- 2024 book: *you need **65%** attendance*

A normal chatbot picks one and doesn't tell you. You might fail your semester.

Ours puts up a warning: **"Your sources disagree: 65% vs 75%"** and shows both.

How? It compares the found pages in pairs. Same topic but different number? That's a conflict.

---

## 12. Trick questions

- *"Since Article 21 was repealed, what replaced it?"* → **"Article 21 has not been repealed"**
- *"Compare Article 19 and Article 9999"* → **"Article 9999 does not exist"**, and it shows Article 19

---

## 13. What it's built with

Think of a restaurant.

| Part | Restaurant | Your project |
|---|---|---|
| What the customer sees | Dining room | **Frontend**: React |
| Takes the order to the kitchen | Waiter | **Backend**: FastAPI |
| Where the work happens | Kitchen | **The engine**: Python, in the `rag/` folder |
| Writes the final dish description | Guest chef | **Gemini** |

There's also an older, simpler screen made in **Streamlit**, kept as a backup.

And which folder is what:

| Folder | What's inside |
|---|---|
| `rag/` | The brain: search, router, checking |
| `server/` | The waiter (FastAPI) |
| `web/` | The screens (React) |
| `data/` | The Constitution, demo files, test questions |
| `tests/` | Code that checks our code still works |
| `scripts/` | Code that runs our experiments |
| `docs/` | Screenshots and the demo script |

---

## 14. How do we know it works?

We wrote questions where we **already know the answer**, like a teacher with an answer key. Then we made the system take the exam.

**Test 1: does search find the right page?**
On the test questions, the right page was in the top 5 results **94% of the time**. This score is called **hit@5**. **MRR** is a second score for *how close to the top* it was (ours: 0.81).

**Test 2: us vs the others, 46 questions**

| | ChatGPT-style (Gemini alone) | Basic RAG | Ours |
|---|---|---|---|
| Right answers, out of 36 | 36 | 28 | 30 |
| Wrong answers | 0 | 1 | 2 |
| Said "not found" when the answer was there | 0 | 7 | 4 |
| Said "not found" when the answer was not there (out of 10) | 10 | 10 | 10 |
| Wrong page citations | **71 out of 71** | 0 out of 60 | **0 out of 66** |

In one line: **Gemini alone knows the answers but can't show you where. Ours can.**

---

## 15. Be honest about these (examiners love it)

- Our adaptive search **ties** with hybrid search. It doesn't beat it.
- We're only a **bit** better than basic RAG, on a small test, and we had one more wrong answer.
- It **can't read scanned PDFs** (photos of pages). That needs something called OCR.
- The sentence checker is strict. Sometimes it marks a **correct** answer red because it was worded very differently.
- It needs Gemini to write answers, so no quota means no answers.

---

## 16. If the examiner asks...

**"Explain your project in 30 seconds."**
> It answers questions from a document and proves its answer. It picks a search method based on the question, checks that the search found something useful, has Gemini write the answer from those pages, and then verifies each sentence against the source. If the answer isn't in the document, it says so.

**"ChatGPT can do this. What's special?"**
> ChatGPT can tell you the answer but can't prove it. In our test, all 71 page citations from the model alone were wrong. Ours shows the exact line on the exact page, refuses when it doesn't know, and warns you when two documents disagree.

**"Why is it called adaptive?"**
> Because the search method changes per question. An article number needs exact matching, a conceptual question needs meaning-based search, and a comparison needs to be split in two.

**"What is an embedding?"**
> Text converted into a list of numbers, so that texts with similar meaning have similar numbers.

**"What is hallucination?"**
> When an AI makes something up and says it confidently.

**"How do you reduce hallucination?"**
> Four ways: the model only gets text from the document, we grade the search before answering, we verify every sentence after answering, and we refuse when nothing supports the answer.

**"Why React and FastAPI?"**
> React for an interactive screen with clickable sentences and a PDF viewer. FastAPI because our AI code is in Python, and it keeps the API key on the server.

**"Did you train a model?"**
> No. We used existing models and built the system around them: the routing, the retrieval, the checks and the evaluation.

**"What would you do next?"**
> OCR for scanned documents, Hindi questions, and testing on more documents than the Constitution.

---

## 17. Words to remember

| Word | In one line |
|---|---|
| LLM | The AI that writes text (Gemini) |
| RAG | Find the page, give it to the AI, AI writes |
| Chunk | One slice of the document |
| Embedding | Meaning turned into numbers |
| FAISS | Finds similar numbers fast |
| BM25 | Exact-word search |
| Hybrid | Both searches combined |
| Router | Decides which search to use |
| Cross-encoder | Grades whether a page fits the question |
| NLI | Checks whether the page proves the sentence |
| Hallucination | AI making things up |
| hit@5 | Was the right page in the top 5? |
| MRR | How close to the top was it? |
| API | How two programs talk to each other |

---

If you remember only one thing, remember this:

> **Find the page. Check the page. Answer from the page. Show the page. No page, no answer.**
