"""The one place that calls an LLM (Gemini REST). Swap this function to change provider or wrap LangChain.

Quota savers: `ask` keeps every reply on disk (same prompt -> no call), allows at most RPM calls a minute,
and retries a busy model twice before raising ModelBusy (its text is safe to show to a user).
"""
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
RPM = int(os.environ.get("GEMINI_RPM", "10"))
BUSY = (429, 500, 502, 503)
CACHE = ROOT / "cache" / "answers.json"


class ModelBusy(RuntimeError):
    """The model kept answering 429/5xx: show str(e) to the user ("try again"), never "not found"."""

    def __init__(self, msg: str = "Model busy (429/503), please try again in a minute."):
        super().__init__(msg)


def _key() -> str:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "GEMINI_API_KEY":
                return value.strip().strip("\"'")
    raise RuntimeError("GEMINI_API_KEY is not set (environment variable or .env)")


_calls: list[float] = []
_lock = threading.Lock()


def _wait_for_slot(now=time.monotonic, sleep=time.sleep) -> None:
    """Block until fewer than RPM calls happened in the last 60 s, then count this one."""
    while True:
        with _lock:
            t = now()
            _calls[:] = [c for c in _calls if t - c < 60]
            if len(_calls) < RPM:
                _calls.append(t)
                return
            pause = 60 - (t - _calls[0])
        sleep(max(pause, 0.1))


def call(prompt: str) -> str:
    """One Gemini request (rate-limited; 2 retries with backoff on 429/5xx, then ModelBusy)."""
    for attempt in range(3):
        _wait_for_slot()
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
            headers={"x-goog-api-key": _key()},  # header, not URL, so the key never lands in logs
            json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0}},
            timeout=60,
        )
        if r.status_code not in BUSY:
            break
        if attempt == 2:
            raise ModelBusy()
        time.sleep(2 * (attempt + 1))
    r.raise_for_status()
    try:
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, ValueError) as e:  # e.g. blocked or empty reply
        raise RuntimeError("Gemini returned no text (blocked or empty reply)") from e


def cached(fn, path=None):
    """Wrap an LLM function with a JSON file cache keyed by the prompt (which holds question + chunks) and the model."""
    path = Path(path or CACHE)

    def wrapper(prompt: str) -> str:
        key = hashlib.sha256(f"{MODEL}\n{prompt}".encode("utf-8")).hexdigest()
        try:
            store = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            store = {}
        if key in store:
            return store[key]
        reply = fn(prompt)
        store[key] = reply
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(store), encoding="utf-8")
        return reply

    return wrapper


ask = cached(call)
