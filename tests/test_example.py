import pytest
from pathlib import Path
from src.search_engine.inverted_index import InvertedIndex

@pytest.fixture(scope="module")
def processed_topology():
    inverted_index = InvertedIndex(
        file_path=str(Path(__file__).parent / "msmarco-docs.tsv"),
        document_limit=100
    )
    yield inverted_index

def test_breakpoints(inverted_index: InvertedIndex):
    inverted_index.search(["area"])