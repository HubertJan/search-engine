from search_engine.embedder import Embedder

em = Embedder(index_path="index_small")
# em.create_embeddings_for_index(file_path="data/small.txt")
em.load_embeddings_to_memory()
query = em.get_embedding("Hello World", embed_dim=64)
print(em.index_embeddings.shape)
print(query.shape)
scores = em.index_embeddings @ query
print(scores)