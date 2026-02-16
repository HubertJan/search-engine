import csv
from enum import StrEnum
import math
import numpy as np
import os
from pathlib import Path
import torch
from tqdm import tqdm

from sentence_transformers import SentenceTransformer
from search_engine_core import InvertedIndex


class EmbeddingModel(StrEnum):
    NOMIC = "nomic-ai/nomic-embed-text-v1.5"
    MINI_LM = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(
        self,
        embed_dim: int = 64,
        batch_size: int = 32,
        embed_dtype: str = "float64",
        embed_model: EmbeddingModel = EmbeddingModel.MINI_LM,
    ):
        self.embed_dim = embed_dim
        self.batch_size = batch_size
        self.dtype = embed_dtype
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
        embedding = self.model.encode(
            [texts], convert_to_numpy=True, normalize_embeddings=True
        )
        if self.embed_dim:
            return embedding[0, : self.embed_dim]
        return embedding[0]
            

    def get_embeddings(self, texts: list[str]) -> np.ndarray:
        all_embeddings = []

        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i : i + self.batch_size]
            batch_embeddings = self.model.encode(
                batch_texts, convert_to_numpy=True, normalize_embeddings=True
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


    def create_embeddings_for_index(self, index_path: Path):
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

        embeddings_path = os.path.join(index_path, "embeddings.bin")

        if os.path.exists(embeddings_path):
            os.remove(embeddings_path)

        with open(embeddings_path, "wb") as f:
            inverted_index = InvertedIndex(str(index_path))
            for texts in tqdm(
                batch_iter(stream_documents(inverted_index)),
                total=math.ceil(inverted_index.num_documents / self.batch_size),
                desc="Building Embeddings"
            ):
                emb = self.get_embeddings(texts)
                emb = np.ascontiguousarray(emb, dtype=self.dtype)
                emb.tofile(f)


    def compute_similarities(self, query: str, texts: list[str]) -> np.ndarray:
        text_embeddings = self.get_embeddings(texts)
        query_embedding = self.get_embedding(query)

        text_embeddings /= np.linalg.norm(text_embeddings, axis=1, keepdims=True)
        query_embedding /= np.linalg.norm(query_embedding)

        return text_embeddings @ query_embedding


if __name__ == "__main__":
    embedder = Embedder(index_path="data/small_index")
    embedder.create_embeddings_for_index(file_path="data/small.txt")
