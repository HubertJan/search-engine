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
        docid_map_path: Path,
        doc_embeddings_path: Path,
        query_embeddings_path: Path,
        *args,
        **kwargs,
    ):
        super().__init__(embed_dim=None, embed_model=None, *args, *kwargs)
        self.doc_embeddings: np.ndarray              = np.load(doc_embeddings_path)
        self.docid_map: dict[int, int]               = self._load_map(docid_map_path)
        self.query_embeddings: dict[str, np.ndarray] = self._load_query_embeddings(
            query_embeddings_path, self.dtype
        )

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

    def get_similarities(self, query: str, docs: list[Document]) -> np.ndarray:
        docidxs = [self.docid_map[doc.id] for doc in docs]

        text_embeds = self.doc_embeddings[docidxs]
        query_embeds = self.query_embeddings[query]

        text_embeds = text_embeds / np.linalg.norm(text_embeds, axis=1, keepdims=True)
        query_embeds = query_embeds / np.linalg.norm(query_embeds)

        return text_embeds @ query_embeds


def build_docid_map(inverted_index_path: Path, out_path: Path):
    inverted_index = InvertedIndex(str(inverted_index_path))
    docid_map = {}
    for docidx in tqdm(
        range(inverted_index.num_documents),
        desc="Collecting Documents",
    ):
        doc = inverted_index.get_document(docidx)
        docid_map[doc.id] = docidx

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(docid_map, f, indent=4)

    return docid_map


def build_doc_embeddings(
    inverted_index_path: Path,
    out_path: Path,
    embedder: Embedder | None = None
):
    if embedder is None:
        embedder = Embedder(embed_dim=None)

    embedder.create_embeddings_for_index(
        index_path=inverted_index_path,
        out_path=out_path,
        stream_to_binary=False
    )


def build_query_embeddings(
    query_df: pd.DataFrame,
    out_path: Path,
    embedder: Embedder | None = None,
) -> None:
    if embedder is None:
        embedder = Embedder(embed_dim=None)

    queries = (
        query_df["query"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

    embeddings = embedder.get_embeddings(queries)
    embeddings = embeddings.astype(embedder.dtype)
    result: dict[str, list[float]] = {
        query: emb.tolist()
        for query, emb in zip(queries, embeddings)
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


if __name__ == "__main__":
    build_docid_map(
        inverted_index_path=Path(__file__).parents[3] /
            "index" /
            "msmarco_index",
        out_path=Path(__file__).parents[3] /
            "msmarco-data" /
            "msmarco-docid-map.json"
    )

    query_df = pd.read_csv(
        Path(__file__).parents[3] /
            "msmarco-data" /
            "msmarco-doctrain-queries.tsv",
        sep="\t",
        header=None,
        names=["query_id", "query"],
    )
    build_query_embeddings(
        query_df=query_df,
        out_path=Path(__file__).parents[3] /
            "msmarco-data" /
            "msmarco-query-embeddings.json"
    )

    build_doc_embeddings(
        inverted_index_path=Path(__file__).parents[3] /
            "index" /
            "msmarco_index",
        out_path=Path(__file__).parents[3] /
            "msmarco-data" /
            "msmarco-doc-embeddings_full.npy"
    )
