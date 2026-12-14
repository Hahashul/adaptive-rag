from pathlib import Path

import pytest

from rag.chunk import chunk
from rag.extract import extract_dir
from rag.index import build

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"


@pytest.fixture(scope="session")
def rows():
    return extract_dir(SAMPLE)


@pytest.fixture(scope="session")
def chunks(rows):
    return chunk(rows)


@pytest.fixture(scope="session")
def index(chunks):
    return build(chunks)
