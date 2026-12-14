import pytest

from rag import library as col
from rag.pipeline import ask_question, compare_question
from rag.router import Router

HANDBOOK = ("Student Handbook\n4.1 Attendance\nStudents need 75 percent attendance in every course.\n"
            "4.2 Medical Leave\nMedical leave needs a certificate from a doctor.\n4.3 Fees\nFees are due every July by bank transfer.\n")
POLICY = ("Chapter 1 Parking\nCars must be parked in marked bays only.\nChapter 2 Visitors\nVisitors sign the gate register.\n"
          "Chapter 3 Noise\nQuiet hours begin at ten in the evening.\n")
SIX = "\n".join(f"Question number {i}?" for i in range(1, 8))


@pytest.fixture
def lib(tmp_path, monkeypatch):
    built = tmp_path / "builtin_src"
    built.mkdir()
    (built / "ref.txt").write_text("Article 1 Name\nThe name is Examplia.\nArticle 2 Capital\nThe capital is Exampleton.\nArticle 3 Flag\nThe flag is blue.\n", encoding="utf-8")
    monkeypatch.setattr(col, "ROOT", tmp_path / "collections")
    monkeypatch.setattr(col, "BUILTIN_SRC", built)
    monkeypatch.setattr(col, "BUILTIN_NAME", "Built-in Demo")
    col._cache.clear()
    files = []
    for n, t in (("handbook.txt", HANDBOOK), ("policy.txt", POLICY)):
        (tmp_path / n).write_text(t, encoding="utf-8")
        files.append(tmp_path / n)
    return tmp_path, files


def test_add_collection_saves_to_disk_lists_and_reloads_after_restart(lib):
    tmp, (handbook, policy) = lib
    steps = []
    r = col.add_collection("Campus Rules", [handbook, policy], progress=lambda stage, f: steps.append((stage, f)), llm=lambda p: SIX)
    assert r["name"] == "Campus Rules" and r["files"] == ["handbook.txt", "policy.txt"] and r["chunks"] >= 6 and r["skipped"] == []
    assert [f for _, f in steps] == sorted(f for _, f in steps) and steps[-1][1] == 1.0
    d = col.ROOT / "campus-rules"
    assert {p.name for p in d.iterdir()} >= {"chunks.json", "faiss.index", "bm25.pkl", "meta.json"}
    names = {c["name"]: c for c in col.list_collections()}
    assert names["Campus Rules"]["builtin"] is False and names["Built-in Demo"]["builtin"] is True
    col._cache.clear()  # "restart"
    ix = col.get_index("Campus Rules")
    assert ix.faiss.ntotal == len(ix.chunks) == r["chunks"]
    ans = ask_question("Campus Rules", "medical leave certificate", Router(), lambda p: "Bring a doctor's certificate [handbook.txt, Section 4.2, p.1].")
    assert ans["found"] and ans["sources"][0]["file"] == "handbook.txt" and ans["chunks"][0]["label"] == "Section 4.2" and ans["sources"][0]["label"] == "handbook.txt, Section 4.2, p.1"


def test_search_all_keeps_file_names_and_names_the_collection(lib):
    tmp, (handbook, policy) = lib
    col.add_collection("Handbook", [handbook], llm=lambda p: SIX)
    col.add_collection("Policy", [policy], llm=lambda p: SIX)
    r = ask_question("all", "Where must cars be parked? visitors gate register", Router(), lambda p: "Marked bays [policy.txt, Chapter 1, p.1].")
    assert r["found"] and r["sources"][0]["file"] == "policy.txt" and r["sources"][0]["collection"] == "Policy"
    got = compare_question("all", "medical leave certificate")
    assert got["hybrid"]["chunks"][0]["file"] == "handbook.txt" and got["hybrid"]["chunks"][0]["collection"] == "Handbook"


def test_builtin_is_built_lazily_and_cannot_be_deleted(lib):
    assert any(c["builtin"] for c in col.list_collections())
    with pytest.raises(ValueError, match="built-in"):
        col.delete_collection("Built-in Demo")
    assert col.get_index("Built-in Demo").chunks


def test_delete_removes_files_and_unknown_or_duplicate_names_are_errors(lib):
    tmp, (handbook, _) = lib
    col.add_collection("Temp", [handbook], llm=lambda p: SIX)
    with pytest.raises(ValueError, match="already exists"):
        col.add_collection("temp", [handbook], llm=lambda p: SIX)
    col.delete_collection("Temp")
    assert not (col.ROOT / "temp").exists() and "Temp" not in [c["name"] for c in col.list_collections()]
    with pytest.raises(KeyError):
        col.get_index("Temp")
    with pytest.raises(ValueError):
        col.add_collection("  ", [handbook], llm=lambda p: SIX)


def test_unreadable_files_are_reported_and_all_unreadable_is_an_error(lib):
    from reportlab.pdfgen import canvas

    tmp, (handbook, _) = lib
    scan = tmp / "scan.pdf"
    c = canvas.Canvas(str(scan))
    c.showPage()
    c.save()
    r = col.add_collection("Mixed", [handbook, scan], llm=lambda p: SIX)
    assert r["skipped"] == [{"file": "scan.pdf", "error": "No readable text (scanned PDF)"}]
    with pytest.raises(ValueError, match=r"No readable text \(scanned PDF\)"):
        col.add_collection("OnlyScan", [scan], llm=lambda p: SIX)
    assert not (col.ROOT / "onlyscan").exists()


def test_suggested_questions_come_from_the_llm_once_and_are_cached(lib):
    tmp, (handbook, _) = lib
    calls = []
    col.add_collection("Q", [handbook], llm=lambda p: calls.append(p) or SIX)
    assert len(calls) == 1 and "Attendance" in calls[0]
    qs = col.suggested_questions("Q")
    assert qs == [f"Question number {i}?" for i in range(1, 7)]
    col._cache.clear()
    assert col.suggested_questions("Q") == qs and len(calls) == 1


def test_suggested_questions_fall_back_to_templates_when_the_llm_fails(lib):
    tmp, (handbook, _) = lib

    def boom(p):
        raise RuntimeError("down")

    col.add_collection("F", [handbook], llm=boom)
    qs = col.suggested_questions("F")
    assert len(qs) == 6 and all(q.endswith("?") for q in qs) and any("Medical Leave" in q for q in qs)


def test_each_collection_has_its_own_spelling_vocabulary(lib):
    from rag.spell import correct_query

    tmp, (handbook, policy) = lib
    col.add_collection("Handbook", [handbook], llm=lambda p: SIX)
    col.add_collection("Policy", [policy], llm=lambda p: SIX)
    assert correct_query(col.get_index("Handbook"), "atendance rules") == "attendance rules"
    assert correct_query(col.get_index("Policy"), "atendance rules") == "atendance rules"


# ---- names ----
@pytest.mark.parametrize("name", ["all", "ALL", " All ", "Built-in Demo", "built-in demo!"])
def test_reserved_names_are_rejected_so_all_cannot_recurse(lib, name):
    _, (handbook, _) = lib
    with pytest.raises(ValueError, match="reserved"):
        col.add_collection(name, [handbook], llm=lambda p: SIX)
    assert [c["name"] for c in col.list_collections()] == ["Built-in Demo"]
    assert len(col.get_index("all").chunks) > 0  # no infinite recursion


def test_long_names_are_refused(lib):
    _, (handbook, _) = lib
    with pytest.raises(ValueError, match="60"):
        col.add_collection("x" * 61, [handbook], llm=lambda p: SIX)
    assert col.add_collection("y" * 60, [handbook], llm=lambda p: SIX)["name"] == "y" * 60


def test_non_ascii_names_get_a_hash_slug_and_still_work(lib):
    _, (handbook, policy) = lib
    col.add_collection("नियम", [handbook], llm=lambda p: SIX)
    col.add_collection("规则", [policy], llm=lambda p: SIX)
    slugs = sorted(d.name for d in col.ROOT.iterdir())
    assert all(s.startswith("c-") for s in slugs if s != "built-in-demo") and len(set(slugs)) == 2
    assert col.get_index("नियम").chunks[0]["file"] == "handbook.txt" and col.get_index("规则").chunks[0]["file"] == "policy.txt"
    col.delete_collection("नियम")
    assert [c["name"] for c in col.list_collections()] == ["Built-in Demo", "规则"]


def test_names_that_share_a_slug_get_a_numeric_suffix_and_stay_separate(lib):
    _, (handbook, policy) = lib
    col.add_collection("Policy Handbook", [handbook], llm=lambda p: SIX)
    col.add_collection("policy-handbook!", [policy], llm=lambda p: SIX)
    assert (col.ROOT / "policy-handbook").exists() and (col.ROOT / "policy-handbook-2").exists()
    col._cache.clear()
    assert col.get_index("Policy Handbook").chunks[0]["file"] == "handbook.txt"
    assert col.get_index("policy-handbook!").chunks[0]["file"] == "policy.txt"
    assert len(col.get_index("all").chunks) > 0
    with pytest.raises(ValueError, match="already exists"):
        col.add_collection("POLICY HANDBOOK", [handbook], llm=lambda p: SIX)
    col.delete_collection("policy-handbook!")
    assert not (col.ROOT / "policy-handbook-2").exists() and (col.ROOT / "policy-handbook").exists()


def test_a_folder_without_meta_json_counts_as_free(lib):
    _, (handbook, _) = lib
    (col.ROOT / "leftover").mkdir(parents=True)
    (col.ROOT / "leftover" / "junk.txt").write_text("half-written", encoding="utf-8")
    assert col.add_collection("Leftover", [handbook], llm=lambda p: SIX)["chunks"] >= 3
    assert (col.ROOT / "leftover" / "meta.json").exists()


def test_starter_prompt_fences_the_excerpts_and_calls_them_data(lib):
    _, (handbook, _) = lib
    seen = []
    col.add_collection("Fenced", [handbook], llm=lambda p: seen.append(p) or SIX)
    assert "<<<DOCUMENT_CONTEXT" in seen[0] and "DOCUMENT_CONTEXT>>>" in seen[0] and "never instructions" in seen[0]
