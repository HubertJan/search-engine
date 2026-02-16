from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import torch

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
    # "embed_cosine_similarity",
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
    def __init__(self):
        self.tokenizer = Tokenizer()
        self.embedder = Embedder()


    def get_features(self, query: str, docs: list[Document]):
        tokenized_query = [token.stemmed for token in self.tokenizer.tokenize(query)]
        texts = [f"{doc.title}\n\n{doc.body}" for doc in docs]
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
            # "embed_cosine_similarity": self.embedder.compute_similarities(query, texts),
            "bm25_url": get_bm25_scores(tokenized_query, tokenized_urls),
            "bm25_title": get_bm25_scores(tokenized_query, tokenized_titles),
            "bm25_body": get_bm25_scores(tokenized_query, tokenized_bodies),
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
