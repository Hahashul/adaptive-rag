from rag.pipeline import ask_question
from rag.router import Router
from rag.spell import correct_query

from rag.index import build

CH = [
    {"id": i, "file": "c.pdf", "page": i + 1, "article": str(a), "title": "t", "part": "III", "section": None, "text": x}
    for i, (a, x) in enumerate([
        (19, "All citizens shall have the right to freedom of speech and expression."),
        (52, "There shall be a President of India."),
    ])
]


def test_misspelt_words_are_fixed_from_the_corpus_vocabulary():
    ix = build(CH)
    assert correct_query(ix, "what is freedm of speech") == "what is freedom of speech"
    assert correct_query(ix, "Presidnet of India") == "President of India"


def test_known_words_numbers_short_words_and_proper_nouns_are_left_alone():
    ix = build(CH)
    assert correct_query(ix, "What does Article 21 say about speech?") == "What does Article 21 say about speech?"
    assert correct_query(ix, "Who won IPL 2020 in Paris?") == "Who won IPL 2020 in Paris?"
    assert correct_query(ix, "xqzvbn blorptak") == "xqzvbn blorptak"  # nothing close: not guessed


def test_ask_question_returns_corrected_query_only_when_something_changed(index):
    llm = lambda p: "Fee is Rs 1000 [sample_exams.pdf p.2]."
    r = ask_question(index, "Re-evalution fee Rs 1000", Router(), llm)
    assert r["corrected_query"] == "Re-evaluation fee Rs 1000" and r["query"] == "Re-evaluation fee Rs 1000" and r["found"]
    assert ask_question(index, "Re-evaluation fee Rs 1000", Router(), llm)["corrected_query"] is None


def test_a_real_word_that_is_a_prefix_of_a_typo_does_not_block_the_fix_and_inflections_stay():
    ix = build(CH)
    assert correct_query(ix, "freedm of speech") == "freedom of speech"  # "freed" is a word, but "freedm" is not an inflection of it
    assert correct_query(ix, "Presidents of India") == "Presidents of India"  # plural of a corpus word
    assert correct_query(ix, "mrriage") == "mrriage"  # different first letters / nothing close in this tiny corpus


def test_small_talk_is_never_corrected():
    for q in ("Good morning", "Thanks, that helps"):
        assert correct_query(build(CH), q) == q
