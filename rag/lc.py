"""Thin LangChain layer over the tested search/answer code (no logic is duplicated here)."""
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda

from rag.answer import answer
from rag.index import Index
from rag.search import search


class AdaptiveRetriever(BaseRetriever):
    """Router picks vector/bm25/hybrid, then the top-k chunks come back as Documents."""

    index: Index
    router: object  # any callable question -> method, e.g. rag.router.Router
    k: int = 5

    def _get_relevant_documents(self, query, *, run_manager=None):
        method = self.router(query)
        return [
            Document(page_content=c["text"], metadata={"file": c["file"], "page": c["page"], "method": method, "id": c["id"]})
            for c in search(self.index, query, method, self.k)
        ]


def rag_chain(retriever: BaseRetriever, llm):
    """question -> {"answer", "citations", "found"}. `llm` is a str -> str callable (e.g. rag.llm.ask)."""
    def run(q: str) -> dict:
        docs = retriever.invoke(q)
        chunks = [{**d.metadata, "text": d.page_content} for d in docs]
        return answer(q, chunks, llm)

    return RunnableLambda(run)
