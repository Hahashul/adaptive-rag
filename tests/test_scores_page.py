import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from rag import evaluate

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _metrics(at):
    return {m.label: m.value for m in at.metric}


def test_scores_page_shows_each_split_straight_from_scores_json(monkeypatch):
    saved = evaluate.load_scores()
    assert {"dev", "test"} <= set(saved)
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio[0].set_value("Scores").run()
    assert not at.exception
    for split in ("test", "dev"):  # the toggle must change the numbers
        radio = next(r for r in at.radio if r.label == "Dataset split")
        radio.set_value(split).run()
        shown = _metrics(at)
        assert shown["Best Hit@5"] == f"{max(saved[split][m]['hit@5'] for m in ('vector', 'bm25', 'hybrid', 'adaptive')):.1%}"
        ra = saved[split]["router_accuracy"]
        assert shown["Router Accuracy"] == f"{ra['accuracy']:.1%}"
    assert saved["dev"]["hybrid"]["hit@5"] != saved["test"]["hybrid"]["hit@5"]
