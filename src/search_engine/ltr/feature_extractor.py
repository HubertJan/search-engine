from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import torch
from rank_bm25 import BM25Okapi

from search_engine.ltr.dataset_utils import FeatureEmbedder
from search_engine.embedder import Embedder
from search_engine_core import (
    Document,
    Tokenizer,
    get_bm25_scores,
    get_bigram_coverage,
    get_first_occurrence,
    get_exact_phrase_match,
    get_frac_matched_terms,
    get_num_matched_terms
)

FEATURE_NAMES = [
    "embed_cosine_similarity",
    "bm25_url",
    "bm25_title",
    "bm25_body",
    "title_length",
    "body_length",
    "first_occurence_title",
    "first_occurence_body",
    "tfidf_cosine",
    "num_matched_terms",
    "frac_matched_terms",
    "exact_phrase_match",
    "bigram_coverage",
    "url_depth",
]

class FeatureExtractor:
    def __init__(
        self,
        embedder: Embedder | FeatureEmbedder | None = Embedder(embed_dim=None),
    ):
        self.tokenizer = Tokenizer()
        self.embedder = embedder or Embedder(embed_dim=None, embed_model=None)


    def get_features(self, query: str, docs: list[Document]):
        tokenized_query = [token.stemmed for token in self.tokenizer.tokenize(query)]
        tokenized_urls = [
            [token.stemmed for token in self.tokenizer.tokenize(doc.url)]
            for doc in docs
        ]
        tokenized_titles = [
            [token.stemmed for token in doc.title_tokens]
            for doc in docs
        ]
        tokenized_bodies = [
            [token.stemmed for token in doc.body_tokens]
            for doc in docs
        ]
        tokenized_texts = [
            title_tokens + body_tokens
            for title_tokens, body_tokens in zip(tokenized_titles, tokenized_bodies)
        ]
        urls = [doc.url for doc in docs]

        return {
            "embed_cosine_similarity": self.embedder.compute_similarities(query, docs),
            "bm25_url": self.get_bm25(tokenized_query, tokenized_urls),
            "bm25_title": self.get_bm25(tokenized_query, tokenized_titles),
            "bm25_body": self.get_bm25(tokenized_query, tokenized_bodies),
            "title_length": self.get_length(tokenized_titles),
            "body_length": self.get_length(tokenized_bodies),
            "first_occurence_title": get_first_occurrence(
                tokenized_query, tokenized_titles
            ),
            "first_occurence_body": get_first_occurrence(
                tokenized_query, tokenized_bodies
            ),
            "tfidf_cosine": self.get_tfidf_cosine(
                tokenized_query, tokenized_texts
            ),
            "num_matched_terms": get_num_matched_terms(
                tokenized_query, tokenized_texts
            ),
            "frac_matched_terms": get_frac_matched_terms(
                tokenized_query, tokenized_texts
            ),
            "exact_phrase_match": get_exact_phrase_match(
                tokenized_query, tokenized_texts
            ),
            "bigram_coverage": get_bigram_coverage(
                tokenized_query, tokenized_texts
            ),
            "url_depth": self.get_url_depth(urls),
        }


    def get_feature_tensor(self, query: str, docs: list[Document]) -> torch.Tensor:
        feature_dict = self.get_features(query, docs)
        return torch.tensor(
            list(zip(*[feature_dict[name] for name in FEATURE_NAMES])),
            dtype=torch.float32,
        )

    def get_bm25(self, query: list[str], tokenized_texts: list[list[str]]):
        if all(len(tokenized_text) == 0 for tokenized_text in tokenized_texts):
            return [0.0] * len(tokenized_texts)
        bm25 = BM25Okapi(tokenized_texts)
        scores = bm25.get_scores(query)
        return scores.tolist()


    def get_tfidf_cosine(
        self, query: list[str], tokenized_texts: list[list[str]]
    ):
        vectorizer = TfidfVectorizer(analyzer=lambda x: x)
        tfidf_matrix = vectorizer.fit_transform(tokenized_texts + [query])

        query_vec = tfidf_matrix[-1]
        doc_vecs = tfidf_matrix[:-1]

        similarities = cosine_similarity(query_vec, doc_vecs)[0]
        return similarities.tolist()


    def get_length(self, tokenized_texts: list[list[str]]):
        return [len(t) for t in tokenized_texts]


    def get_url_depth(self, urls: list[str]):
        return [url.count("/") for url in urls]
