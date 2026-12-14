"""Stage 4: adaptive routing. Each question gets a strategy, a reason and a confidence.

bm25 = keyword search (article numbers, exact terms), vector = meaning, hybrid = both,
compare = decompose (retrieve per sub-question, merge), none = no retrieval (greetings).
Rules first; the LLM is asked only when no rule fires.
"""
import re

from rag.articles import article_refs, split_comparison, split_multi

CODE = re.compile(r"\b[A-Za-z]{2,}-?\d{2,}\b|\b\d+\.\d+\b|\bRs\.? ?\d+|\d{3,}")  # CS-302, clause 1.4, Rs 500
CONCEPTUAL = ("what", "how", "why", "which", "is", "are", "can", "do", "does", "should", "explain", "who")
CHITCHAT = re.compile(r"^\W*(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening)|bye|goodbye|who are you|what can you do|how are you)\b", re.I)
STRATEGY = {"bm25": "keyword", "vector": "vector", "hybrid": "hybrid", "compare": "decompose", "none": "none"}
PROMPT = (
    "Pick the best search method for this question about a legal or rules document. "
    "bm25 = exact words/codes/numbers, vector = meaning, hybrid = both.\n"
    "Answer with one word: bm25, vector or hybrid.\nQuestion: {q}"
)


def _r(method: str, reason: str, confidence: float) -> dict:
    return {"method": method, "strategy": STRATEGY[method], "reason": reason, "confidence": confidence}


class Router:
    def __init__(self, llm=None):
        self.llm, self.llm_calls, self.unruled = llm, 0, 0  # unruled = questions no rule could decide

    def __call__(self, question: str) -> str:
        return self.route(question)["method"]

    def route(self, question: str) -> dict:
        """-> {"method": bm25|vector|hybrid|compare|none, "strategy": keyword|vector|hybrid|decompose|none,
        "reason": str, "confidence": 0-1}"""
        words = question.split()
        if len(words) <= 6 and CHITCHAT.match(question) and not article_refs(question):
            return _r("none", "greeting or small talk, nothing to look up", 0.95)
        if split_comparison(question):
            return _r("compare", "compares two things, so each side is retrieved separately and merged", 0.9)
        if split_multi(question):
            return _r("compare", "several questions in one, so each is retrieved separately and merged", 0.85)
        if article_refs(question):
            return _r("bm25", "names an article number, so exact keyword search finds it", 0.95)
        if '"' in question or CODE.search(question):
            return _r("bm25", "contains an exact term or number, so keyword search", 0.85)
        if len(words) >= 10 and words[0].lower() in CONCEPTUAL:
            return _r("vector", "a long question about a concept, so meaning-based search", 0.75)
        self.unruled += 1
        if self.llm:
            self.llm_calls += 1
            try:
                choice = self.llm(PROMPT.format(q=question)).strip().lower()
            except Exception:  # routing must never break answering
                choice = ""
            if choice in ("bm25", "vector", "hybrid"):
                return _r(choice, "no rule fired, the LLM picked this method", 0.6)
        return _r("hybrid", "no clear signal, so blend keyword and meaning search", 0.4)
