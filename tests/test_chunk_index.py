from rag.chunk import chunk


def words(s):
    return s.split()


def test_chunks_are_at_most_220_words(chunks):
    assert chunks and max(len(words(c["text"])) for c in chunks) <= 220


def test_some_pages_are_split(chunks):
    # sample pages are ~250 words, so splitting must actually happen
    assert any(c["page"] == 1 and c["id"] > 0 for c in chunks)
    assert len(chunks) > 6


def test_consecutive_chunks_on_a_page_overlap_by_40_words(chunks):
    pairs = [(a, b) for a, b in zip(chunks, chunks[1:]) if (a["file"], a["page"]) == (b["file"], b["page"])]
    assert pairs
    for a, b in pairs:
        assert words(a["text"])[-40:] == words(b["text"])[:40]


def test_every_chunk_maps_to_its_source_page(chunks, rows):
    src = {(r["file"], r["page"]): " ".join(words(r["text"])) for r in rows}
    for c in chunks:
        assert " ".join(words(c["text"])) in src[(c["file"], c["page"])]


def test_chunk_ids_are_positions(chunks):
    assert [c["id"] for c in chunks] == list(range(len(chunks)))


def test_short_page_is_one_chunk_and_empty_page_is_skipped():
    out = chunk([{"file": "f", "page": 1, "text": "a b c"}, {"file": "f", "page": 2, "text": "  "}])
    assert [(c["page"], c["text"]) for c in out] == [(1, "a b c")]


def test_both_indexes_cover_every_chunk(index, chunks):
    assert index.faiss.ntotal == len(chunks)
    assert index.bm25.corpus_size == len(chunks)
