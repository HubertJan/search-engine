import csv
from enum import StrEnum
import numpy as np
import os
import torch
from tqdm import tqdm

from sentence_transformers import SentenceTransformer

class EmbeddingModel(StrEnum):
    NOMIC = "nomic-ai/nomic-embed-text-v1.5"
    MINI_LM = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder():
    def __init__(
        self,
        index_path: str,
        embed_dim: int = 64,
        embed_dtype: str = "float64",
        embed_model: EmbeddingModel = EmbeddingModel.MINI_LM
    ):
        self.index_path = index_path
        self.embed_dim = embed_dim
        self.dtype = embed_dtype
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.embeddings_path = os.path.join(self.index_path, "embeddings.bin")
        self.model = SentenceTransformer(
            embed_model,
            device=self.device,
            trust_remote_code=True
        )
        csv.field_size_limit(10 * (1024 ** 2))


    @property
    def index_embeddings(self) -> np.memmap:
        assert getattr(self, "_index_embeddings", None) is not None, "Emeddings are not loaded into memory."
        return self._index_embeddings


    def search(self, query: str, num_results: int) -> list[int]:
        assert getattr(self, "_index_embeddings", None) is not None, "Emeddings are not loaded into memory."
        query_emb = self.get_embedding(query)
        scores = self._index_embeddings @ query_emb

        top_idxs = np.argpartition(scores, -num_results)[-num_results:]
        top_idxs = top_idxs[np.argsort(scores[top_idxs])[::-1]]

        return top_idxs.tolist()


    def get_embedding(self, document: str) -> np.ndarray:
        embedding = self.model.encode(
            [document],
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embedding[0, :self.embed_dim] if self.embed_dim else embedding[0]


    def load_embeddings_to_memory(self) -> None:
        file_size = os.path.getsize(self.embeddings_path)
        bytes_per_vec = self.embed_dim * np.dtype(self.dtype).itemsize
        num_vectors = file_size // bytes_per_vec

        self._index_embeddings = np.memmap(
            self.embeddings_path,
            dtype=self.dtype,
            mode="r",
            shape=(num_vectors, self.embed_dim),
        ).copy()


    def create_embeddings_for_index(
        self,
        file_path: str,
        embed_dim: int = 64,
        batch_size = 32
    ):
        def stream_tsv(path):
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.reader(f, delimiter="\t")
                for row in reader:
                    yield f"{row[2]}\n\n{row[3]}"

        def batch_iter(it, batch_size):
            batch = []
            for x in it:
                batch.append(x)
                if len(batch) == batch_size:
                    yield batch
                    batch = []
            if batch:
                yield batch

        if os.path.exists(self.embeddings_path):
            os.remove(self.embeddings_path)

        with open(self.embeddings_path, "wb") as f:
            for texts in tqdm(batch_iter(stream_tsv(file_path), batch_size)):
                with torch.no_grad():
                    emb = self.model.encode(
                        texts,
                        convert_to_numpy=True,
                        normalize_embeddings=True
                    )
                emb = emb[:, :embed_dim]
                emb = np.ascontiguousarray(emb, dtype=self.dtype)
                emb.tofile(f)



if __name__ == "__main__":
    embedder = Embedder(index_path="index_msmarco")
    embedder.create_embeddings_for_index(file_path="msmarco-data/msmarco-docs.tsv")
