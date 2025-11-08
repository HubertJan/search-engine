import pytest
from pathlib import Path
from src.search_engine.inverted_index import InvertedIndex

@pytest.fixture(scope="module")
def processed_topology():
    inverted_index = InvertedIndex(file_path=str(Path(__file__).parent / "/sc/home/julian.berg/search-engine/msmarco-docs.tsv"))
    yield inverted_index