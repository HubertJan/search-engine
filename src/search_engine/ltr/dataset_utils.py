import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from search_engine_core import InvertedIndex, Document
from search_engine.embedder import Embedder


class FeatureEmbedder(Embedder):
    def __init__(
        self,
        doc_id_map_path: Path,
        doc_embeddings_path: Path,
        query_embeddings_path: Path,
        *args,
        **kwargs,
    ):
        super().__init__(embed_dim=None, embed_model=None, *args, *kwargs)
        self.doc_embeddings: np.ndarray              = np.load(doc_embeddings_path)
        self.query_embeddings: dict[str, np.ndarray] = self._load_query_embeddings(query_embeddings_path, self.dtype)
        self.doc_id_map: dict[int, int]              = self._load_map(doc_id_map_path)

    @staticmethod
    def _load_map(path: Path):
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _load_query_embeddings(path: Path, dtype: str = "float64") -> dict[str, np.ndarray]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            q: np.array(emb, dtype=dtype)
            for q, emb in data.items()
        }

    def compute_similarities(self, query: str, docs: list[Document]) -> np.ndarray:
        doc_idxs = [self.doc_id_map[doc.id] for doc in docs]

        text_embeddings = self.doc_embeddings[doc_idxs]
        query_embedding = self.query_embeddings[query]

        text_embeddings = text_embeddings / np.linalg.norm(text_embeddings, axis=1, keepdims=True)
        query_embedding = query_embedding / np.linalg.norm(query_embedding)

        return text_embeddings @ query_embedding


def _build_doc_id_map(self, doc_id_map_path: Path, inverted_index_path: Path):
    inverted_index = InvertedIndex(str(inverted_index_path))
    doc_id_map = {}
    for doc_idx in tqdm(
        range(inverted_index.num_documents),
        desc="Collecting Documents",
    ):
        doc = inverted_index.get_document(doc_idx)
        doc_id_map[doc.id] = doc_idx

    with open(doc_id_map_path, "w", encoding="utf-8") as f:
        json.dump(doc_id_map, f, indent=4)

    return doc_id_map


def _build_query_embeddings(
    query_df: pd.DataFrame,
    out_path: Path,
    embedder: Embedder | None = None,
    embed_dtype: str = "float64",
) -> None:
    if embedder is None:
        embedder = Embedder(embed_dim=None, embed_dtype=embed_dtype)

    queries = (
        query_df["query"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

    embeddings = embedder.get_embeddings(queries)
    embeddings = embeddings.astype(embed_dtype)
    result: dict[str, list[float]] = {
        query: emb.tolist()
        for query, emb in zip(queries, embeddings)
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


if __name__ == "__main__":
    df_queries = pd.read_csv(
        Path(__file__).parents[3] / "msmarco-data" / "msmarco-doctrain-queries.tsv",
        sep="\t",
        header=None,
        names=["query_id", "query"],
    )
    _build_query_embeddings(
        df_queries,
        Path(__file__).parents[3] / "msmarco-data" / "msmarco-query-embeddings.json"
    )