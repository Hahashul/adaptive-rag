from rag.verify import sentences, verify, windows

CH = [{"id": 7, "file": "rules.pdf", "page": 3, "text": "Attendance must be 75 percent. The fee is Rs 1000. Hostel gates close at 10 pm."},
      {"id": 8, "file": "other.pdf", "page": 9, "text": "Visitors sign the register."}]


def fake_entail(pairs):
    """Entailed when the hypothesis' number appears in the premise."""
    import re

    return [0.9 if set(re.findall(r"\d+", h)) <= set(re.findall(r"\d+", p)) and re.findall(r"\d+", h) else 0.1 for p, h in pairs]


def test_sentences_drop_citations_and_keep_decimals():
    assert sentences("Fee is Rs 1000 [rules.pdf p.3]. Ratio is 2.5 per cent. [x p.1]") == ["Fee is Rs 1000.", "Ratio is 2.5 per cent."]


def test_windows_are_exact_spans_of_one_or_two_sentences():
    t = CH[0]["text"]
    spans = windows(t)
    assert t[spans[0][0]:spans[0][1]] == "Attendance must be 75 percent."
    assert t[spans[3][0]:spans[3][1]] == "Attendance must be 75 percent. The fee is Rs 1000."


def test_each_sentence_gets_verdict_score_source_page_and_exact_span():
    out = verify("The fee is Rs 1000 [rules.pdf p.3]. Attendance must be 60 percent.", CH, fake_entail)
    assert [o["supported"] for o in out] == [True, False]
    first = out[0]
    assert first["score"] == 0.9 and first["source"]["file"] == "rules.pdf" and first["source"]["page"] == 3 and first["source"]["id"] == 7
    s = first["span"]
    assert CH[0]["text"][s["start"]:s["end"]] == s["text"] and "Rs 1000" in s["text"]


def test_no_chunks_means_unsupported():
    assert verify("The fee is Rs 1000.", [], fake_entail) == [{"sentence": "The fee is Rs 1000.", "supported": False, "score": 0.0, "source": None, "span": None}]
