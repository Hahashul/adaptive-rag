from rag.articles import article_refs
from rag.index import build
from rag.search import search, split_comparison

CH = [
    {"id": i, "file": "c.pdf", "page": i + 1, "article": str(a), "title": t, "part": "III", "section": None, "text": x}
    for i, (a, t, x) in enumerate([
        (2, "Admission of States", "Parliament may admit new States. See also article 19 and article 21 for rights."),
        (19, "Freedom of speech", "All citizens shall have the right to freedom of speech and expression."),
        (21, "Protection of life", "No person shall be deprived of his life or personal liberty except according to procedure established by law."),
        (22, "Arrest", "No person who is arrested shall be detained without being informed of the grounds. Article 19 and 21 apply."),
        (51, "Duties", "It shall be the duty of every citizen to abide by the Constitution."),
        (52, "President", "There shall be a President of India."),
    ])
]


def test_article_refs_parse_single_lists_and_letters():
    assert article_refs("What does Article 21 protect?") == ["21"]
    assert article_refs("Art 19 vs 21") == ["19", "21"]
    assert article_refs("Compare Articles 14, 15 and 16") == ["14", "15", "16"]
    assert article_refs("what is art. 51a") == ["51A"]
    assert article_refs("the age of 65 years") == []


def test_split_comparison_by_article_numbers_and_by_concepts():
    assert split_comparison("Art 19 vs 21") == ["Article 19", "Article 21"]
    assert split_comparison("What is the difference between the Lok Sabha and the Rajya Sabha?")[1:] == ["the Lok Sabha", "the Rajya Sabha"]
    assert split_comparison("What does Article 21 protect?") is None


def test_bm25_puts_the_named_article_first_even_if_others_mention_it_more():
    ix = build(CH)
    assert search(ix, "Article 21", "bm25")[0]["article"] == "21"
    assert search(ix, "What does Article 19 guarantee?", "hybrid")[0]["article"] == "19"


def test_search_scored_has_scores_in_rank_order():
    r = search(build(CH), "freedom of speech", "vector", 3)
    assert len(r) == 3 and r[0]["score"] >= r[1]["score"] >= r[2]["score"] and r[0]["article"] == "19"


def test_comparison_search_returns_both_articles():
    ix = build(CH)
    got = {c["article"] for c in search(ix, "Art 19 vs 21", "compare")}
    assert {"19", "21"} <= got and len(search(ix, "Art 19 vs 21", "compare")) == 5


def test_split_multi_makes_one_query_per_question_and_search_covers_each():
    from rag.articles import split_multi

    assert split_multi("Who appoints the President? What is the duty of a citizen?") == ["Who appoints the President?", "What is the duty of a citizen?"]
    assert split_multi("Who appoints the President and what is the duty of a citizen?")[1] == "what is the duty of a citizen"
    assert split_multi("What is the difference between Lok Sabha and Rajya Sabha?") is None
    got = [c["article"] for c in search(build(CH), "What is there about a President? What is the duty of a citizen?", "compare", 4)]
    assert "52" in got and "51" in got


def test_search_returns_nothing_for_an_article_that_does_not_exist_and_for_none():
    ix = build(CH)
    assert search(ix, "What does Article 999 say?", "bm25") == []
    assert search(ix, "Article 21 and Article 999", "bm25")[0]["article"] == "21"
    assert search(ix, "Hello", "none") == []
