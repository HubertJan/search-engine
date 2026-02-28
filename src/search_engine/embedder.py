import csv
import math
import os
from enum import StrEnum
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from search_engine_core import Document, InvertedIndex


class EmbeddingModel(StrEnum):
    NOMIC = "nomic-ai/nomic-embed-text-v1.5"
    MINI_LM = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(
        self,
        embed_dim: int | None = 64,
        batch_size: int = 1024,
        embed_dtype: str = "float64",
        embed_model: EmbeddingModel | None = EmbeddingModel.MINI_LM,
    ):
        self.embed_dim = embed_dim
        self.batch_size = batch_size
        self.dtype = embed_dtype
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if embed_model:
            self.model = SentenceTransformer(
                embed_model, device=self.device, trust_remote_code=True
            )

        csv.field_size_limit(10 * (1024**2))

    @property
    def index_embeddings(self) -> np.memmap:
        assert getattr(self, "_index_embeddings", None) is not None, (
            "Emeddings are not loaded into memory."
        )
        return self._index_embeddings

    def get_doc_embedding(self, doc_idx: int) -> np.ndarray:
        assert getattr(self, "_index_embeddings", None) is not None, (
            "Emeddings are not loaded into memory."
        )
        if doc_idx < 0 or doc_idx >= self._index_embeddings.shape[0]:
            raise IndexError(f"Index {doc_idx} out of range.")
        return self._index_embeddings[doc_idx]

    def search(self, query: str, num_results: int) -> list[int]:
        assert getattr(self, "_index_embeddings", None) is not None, (
            "Emeddings are not loaded into memory."
        )
        query_emb = self.get_embedding(query)
        scores = self._index_embeddings @ query_emb

        top_idxs = np.argpartition(scores, -num_results)[-num_results:]
        top_idxs = top_idxs[np.argsort(scores[top_idxs])[::-1]]

        return top_idxs.tolist()

    def get_embedding(self, texts: str) -> np.ndarray:
        assert getattr(self, "model", None) is not None, "Embedding model not loaded."
        embedding = self.model.encode(
            [texts], convert_to_numpy=True, normalize_embeddings=True
        )
        if self.embed_dim:
            return embedding[0, : self.embed_dim]
        return embedding[0]

    def get_embeddings(self, texts: list[str]) -> np.ndarray:
        assert getattr(self, "model", None) is not None, "Embedding model not loaded."
        all_embeddings = []
        for i in tqdm(range(0, len(texts), self.batch_size), desc="Encoding Texts"):
            batch_texts = texts[i : i + self.batch_size]
            batch_embeddings = self.model.encode(
                batch_texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                batch_size=self.batch_size,
            )
            if self.embed_dim:
                batch_embeddings = batch_embeddings[:, : self.embed_dim]
            all_embeddings.append(batch_embeddings)

        return np.vstack(all_embeddings)

    def load_embeddings_to_memory(self, index_path: Path) -> None:
        embeddings_path = os.path.join(index_path, "embeddings.bin")
        file_size = os.path.getsize(embeddings_path)
        bytes_per_vec = self.embed_dim * np.dtype(self.dtype).itemsize
        num_vectors = file_size // bytes_per_vec

        self._index_embeddings = np.memmap(
            embeddings_path,
            dtype=self.dtype,
            mode="r",
            shape=(num_vectors, self.embed_dim),
        ).copy()

    def create_embeddings_for_index(
        self,
        index_path: Path,
        out_path: Path | None = None,
        stream_to_binary: bool = True,
    ):
        def stream_documents(inverted_index: InvertedIndex):
            for doc_idx in range(inverted_index.num_documents):
                doc = inverted_index.get_document(doc_idx)
                yield f"{doc.title}\n\n{doc.body}"

        def batch_iter(it):
            batch = []
            for x in it:
                batch.append(x)
                if len(batch) == self.batch_size:
                    yield batch
                    batch = []
            if batch:
                yield batch

        inverted_index = InvertedIndex(str(index_path))

        if stream_to_binary:
            embeddings_path = out_path or os.path.join(index_path, "embeddings.bin")

            if os.path.exists(embeddings_path):
                os.remove(embeddings_path)

            with open(embeddings_path, "wb") as f:
                for texts in tqdm(
                    batch_iter(stream_documents(inverted_index)),
                    total=math.ceil(inverted_index.num_documents / self.batch_size),
                    desc="Building Embeddings",
                ):
                    emb = self.get_embeddings(texts)
                    emb = np.ascontiguousarray(emb, dtype=self.dtype)
                    emb.tofile(f)

        else:
            embeddings_path = out_path or os.path.join(index_path, "embeddings.npy")

            all_embeddings = []
            for texts in tqdm(
                batch_iter(stream_documents(inverted_index)),
                total=math.ceil(inverted_index.num_documents / self.batch_size),
                desc="Building Embeddings",
            ):
                emb = self.get_embeddings(texts)
                emb = np.asarray(emb, dtype=self.dtype)
                all_embeddings.append(emb)

            all_embeddings = np.vstack(all_embeddings)
            np.save(embeddings_path, all_embeddings)

    def has_index_embeddings(self) -> bool:
        return getattr(self, "_index_embeddings", None) is not None

    def get_similarities_by_idx(self, query: str, doc_idxs: list[int]) -> np.ndarray:
        query_emb = self.get_embedding(query)
        doc_embs = self._index_embeddings[doc_idxs]
        return doc_embs @ query_emb

    def get_similarities(self, query: str, docs: list[Document]) -> np.ndarray:
        texts = [f"{doc.title}\n\n{doc.body}" for doc in docs]
        text_embeddings = self.get_embeddings(texts)
        query_embedding = self.get_embedding(query)

        text_embeddings /= np.linalg.norm(text_embeddings, axis=1, keepdims=True)
        query_embedding /= np.linalg.norm(query_embedding)

        return text_embeddings @ query_embedding


if __name__ == "__main__":
    embedder = Embedder()
    embedder.create_embeddings_for_index(
        index_path=Path(__file__).parents[2] / "indexes" / "msmarco_index"
    )
