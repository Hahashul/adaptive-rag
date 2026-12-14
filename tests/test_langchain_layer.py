from langchain_core.documents import Document

from rag.lc import AdaptiveRetriever, rag_chain
from rag.router import Router


def test_retriever_returns_langchain_documents_with_file_and_page(index):
    docs = AdaptiveRetriever(index=index, router=Router()).invoke("Re-evaluation fee Rs 1000")
    assert len(docs) == 5 and all(isinstance(d, Document) for d in docs)
    top = docs[0].metadata
    assert (top["file"], top["page"], top["method"]) == ("sample_exams.pdf", 2, "bm25")


def test_chain_gives_a_cited_answer(index):
    chain = rag_chain(AdaptiveRetriever(index=index, router=Router()), lambda p: "Rs 1000 [sample_exams.pdf p.2].")
    r = chain.invoke("Re-evaluation fee Rs 1000")
    assert r["found"] and r["citations"] == [("sample_exams.pdf", 2)]
