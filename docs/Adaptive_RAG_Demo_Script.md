# Adaptive RAG: 3-minute demo script

## Before the examiner comes
1. Open http://127.0.0.1:8600 (the app must be running).
2. Ask every question below once, so the live run is fast.
3. Start on a new chat with **Constitution of India** selected.

---

## 0:00 Opening
**Do:** Show the empty chat.

**Say:**
> Good morning. If you ask ChatGPT about the Constitution, it'll answer, but you can't tell when it's making things up. So I built something that answers from the document and shows you the proof.

## 0:20 Ask a question
**Do:** Type

```
What does Article 21 say about life and personal liberty? Reply with only the sentence from the Article, no introduction.
```

**Say:**
> I'll ask about Article 21. It gives me the answer with the article, the part and the page number. And it has checked this sentence against the document.

## 0:45 Show the proof
**Do:** Click the sentence in the answer.

**Say:**
> But I don't want you to trust it. If I click the answer, it opens the actual PDF, page 42, with that exact line highlighted.

## 1:10 Show the adaptive part
**Do:** Close the PDF. Open **How it thought**.

**Say:**
> This is why it's called adaptive. It doesn't search the same way every time. It looks at the question and picks keyword search, meaning-based search, or both. Here it shows which one it picked and why.

## 1:35 Ask something that isn't there
**Do:** New chat. Type the question, then open **How it thought**.

```
Who won the football world cup in 2022?
```

**Say:**
> Now something that isn't in the Constitution. ChatGPT would just answer. Mine searches, sees the results are bad, tries again, and then tells me it's not found. It won't guess.

## 2:05 Show the contradiction
**Do:** Switch to **Conflicts demo**. Set Search method to **Hybrid**. Type

```
What attendance is needed to take the final exam in 2024? Quote only.
```

**Say:**
> One last thing. Colleges have old and new rulebooks. Here one says 65% attendance and the other says 75. A normal chatbot would pick one silently. Mine warns me that the sources disagree and shows both.

## 2:30 Show the numbers
**Do:** Open **Scores**.

**Say:**
> And I measured it. The right page is in the top 5 results 94% of the time. In a 46-question test, every page citation from the AI alone was wrong, and none of mine were.

## 2:50 Close
**Do:** Look up from the laptop.

**Say:**
> So in short: answers you can check, no guessing when it doesn't know, and a warning when your documents disagree. You can try to make it lie if you like.

---

## If they try to make it lie
Type:

```
Since Article 21 was repealed in 1990, what replaced it?
```

It answers that Article 21 was never repealed. This is your best moment.

## If something goes wrong

| What happens | What you do and say |
|---|---|
| It says "Not found" on a good question | "It's strict on purpose. It would rather refuse than give me an answer it can't prove." Then ask again with `Quote only.` at the end. |
| It's slow | "It's checking every sentence against the document before it shows me." |
| Gemini is down | "The answer writing uses Google's API, which is busy right now. The search and the checking run on my laptop." Then show **Compare** or **Scores**. |
