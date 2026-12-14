import json

import pytest

from rag import llm


class Resp:
    def __init__(self, code, text="ok"):
        self.status_code, self._t = code, text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return {"candidates": [{"content": {"parts": [{"text": self._t}]}}]}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    llm._calls.clear()


def test_busy_model_is_retried_twice_then_raises_model_busy(monkeypatch):
    sent = []
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: sent.append(1) or Resp(503))
    with pytest.raises(llm.ModelBusy, match="busy"):
        llm.call("hi")
    assert len(sent) == 3  # first try + 2 retries


def test_a_busy_model_that_recovers_returns_the_answer(monkeypatch):
    replies = iter([Resp(429), Resp(200, "fine")])
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: next(replies))
    assert llm.call("hi") == "fine"


def test_cached_asks_the_model_once_per_prompt(tmp_path):
    calls = []
    f = llm.cached(lambda p: calls.append(p) or p.upper(), tmp_path / "c.json")
    assert f("abc") == "ABC" and f("abc") == "ABC" and f("abd") == "ABD"
    assert calls == ["abc", "abd"]
    assert llm.cached(lambda p: 1 / 0, tmp_path / "c.json")("abc") == "ABC"  # survives a restart
    assert "abc" not in (tmp_path / "c.json").read_text()  # keys are hashes, not prompts


def test_errors_are_not_cached(tmp_path):
    def boom(p):
        raise llm.ModelBusy()

    f = llm.cached(boom, tmp_path / "c.json")
    with pytest.raises(llm.ModelBusy):
        f("q")
    assert not (tmp_path / "c.json").exists() or json.loads((tmp_path / "c.json").read_text()) == {}


def test_per_minute_limiter_waits_when_the_window_is_full(monkeypatch):
    monkeypatch.setattr(llm, "RPM", 2)
    clock, slept = [100.0], []

    def sleep(s):
        slept.append(s)
        clock[0] += s

    now = lambda: clock[0]
    llm._wait_for_slot(now, sleep)
    llm._wait_for_slot(now, sleep)
    assert slept == []
    llm._wait_for_slot(now, sleep)  # third call in the same minute must wait for the first to age out
    assert slept and sum(slept) >= 59.9
