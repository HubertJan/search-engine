import os
import numpy as np
import csv
import numpy as np
from sentence_transformers import SentenceTransformer


EMBED_DIM = 64
DTYPE = "float32"
BATCH_SIZE = 128

model = SentenceTransformer(
    "nomic-ai/nomic-embed-text-v1.5",
    trust_remote_code=True
)

def stream_tsv(path, text_col=1, has_header=True):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        if has_header:
            next(reader, None)
        for row in reader:
            yield row[text_col]

def batch_iter(it, batch_size):
    batch = []
    for x in it:
        batch.append(x)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


with open("embeddings.bin", "ab") as f:
    for texts in batch_iter(stream_tsv("data/small.txt"), BATCH_SIZE):
        emb = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Matryoshka truncation
        emb = emb[:, :EMBED_DIM]

        # Enforce dtype + contiguous layout
        emb = np.ascontiguousarray(emb, dtype=DTYPE)

        # Append raw bytes
        emb.tofile(f)


file_size = os.path.getsize("embeddings.bin")
bytes_per_vec = EMBED_DIM * np.dtype(DTYPE).itemsize

num_vectors = file_size // bytes_per_vec
print(num_vectors)
