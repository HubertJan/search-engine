from enum import StrEnum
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

class DocumentFeatures(StrEnum):
    EMBED_COSINE = "embed_cosine",
    BM25_TITLE = "bm25_title",
    BM25_BODY = "bm25_body",
    LEN_TITLE = "length_title",
    LEN_BODY = "length_body",
    FIRST_OCCUR_TITLE = "first_occurence_title",
    FIRST_OCCUR_BODY = "first_occurence_body",
    TFIDF_COSINE = "tfidf_cosine",
    NUM_MATCHED_TERMS = "num_matched_terms",
    FRAC_MATCHED_TERMS = "frac_matched_terms",
    EXACT_PHRASE_MATCH = "exact_phrase_match",
    BIGRAM_COVERAGE = "bigram_coverage",


class FeatureExtractor:
    def __init__(
        self,
        embedder: Embedder | FeatureEmbedder | None = Embedder(embed_dim=None),
        doc_features: list[DocumentFeatures] | None = None
    ):
        self.tokenizer = Tokenizer()
        self.embedder = embedder or Embedder(embed_dim=None, embed_model=None)
        self.doc_features = sorted(doc_features or list(DocumentFeatures))
        self._feature_fns = {
            DocumentFeatures.EMBED_COSINE: self._embed_cosine,
            DocumentFeatures.BM25_TITLE: self._bm25_title,
            DocumentFeatures.BM25_BODY: self._bm25_body,
            DocumentFeatures.LEN_TITLE: self._len_title,
            DocumentFeatures.LEN_BODY: self._len_body,
            DocumentFeatures.FIRST_OCCUR_TITLE: self._first_occ_title,
            DocumentFeatures.FIRST_OCCUR_BODY: self._first_occ_body,
            DocumentFeatures.TFIDF_COSINE: self._tfidf_cosine,
            DocumentFeatures.NUM_MATCHED_TERMS: self._num_matched_terms,
            DocumentFeatures.FRAC_MATCHED_TERMS: self._frac_matched_terms,
            DocumentFeatures.EXACT_PHRASE_MATCH: self._exact_phrase_match,
            DocumentFeatures.BIGRAM_COVERAGE: self._bigram_coverage,
        }

    def get_features(self, query: str, docs: list[Document]) -> dict[str, float]:
        self._tokenized_query = [t.stemmed for t in self.tokenizer.tokenize(query)]
        self._tokenized_titles = [[t.stemmed for t in doc.title_tokens] for doc in docs]
        self._tokenized_bodies = [[t.stemmed for t in doc.body_tokens] for doc in docs]
        self._tokenized_texts = [
            t + b for t, b in zip(self._tokenized_titles, self._tokenized_bodies)
        ]

        return {
            feat.values: self._feature_fns[feat]()
            for feat in self.doc_features
        }

    def get_feature_tensor(self, query: str, docs: list[Document]) -> torch.Tensor:
        feature_dict = self.get_features(query, docs)
        features_per_doc = [feature_dict[feat.value] for feat in self.doc_features]
        return torch.tensor(list(zip(*features_per_doc)), dtype=torch.float32)


    def _embed_cosine(self) -> list[float]:
        return self.embedder.get_similarities(self._tokenized_query, self._tokenized_texts)

    def _bm25_title(self) -> list[float]:
        return self._get_bm25(self._tokenized_query, self._tokenized_titles)

    def _bm25_body(self) -> list[float]:
        return self._get_bm25(self._tokenized_query, self._tokenized_bodies)

    def _len_title(self) -> list[float]:
        return [len(t) for t in self._tokenized_titles]

    def _len_body(self) -> list[float]:
        return [len(t) for t in self._tokenized_bodies]

    def _first_occ_title(self) -> list[float]:
        return get_first_occurrence(self._tokenized_query, self._tokenized_titles)

    def _first_occ_body(self) -> list[float]:
        return get_first_occurrence(self._tokenized_query, self._tokenized_bodies)

    def _tfidf_cosine(self) -> list[float]:
        vectorizer = TfidfVectorizer(analyzer=lambda x: x)
        tfidf_matrix = vectorizer.fit_transform(
            self._tokenized_texts + [self._tokenized_query]
        )
        query_vec, doc_vecs = tfidf_matrix[-1], tfidf_matrix[:-1]
        return cosine_similarity(query_vec, doc_vecs)[0].tolist()

    def _num_matched_terms(self) -> list[float]:
        return get_num_matched_terms(self._tokenized_query, self._tokenized_texts)

    def _frac_matched_terms(self) -> list[float]:
        return get_frac_matched_terms(self._tokenized_query, self._tokenized_texts)

    def _exact_phrase_match(self) -> list[float]:
        return get_exact_phrase_match(self._tokenized_query, self._tokenized_texts)

    def _bigram_coverage(self) -> list[float]:
        return get_bigram_coverage(self._tokenized_query, self._tokenized_texts)


    @staticmethod
    def _get_bm25(
        tokenized_query: list[str], tokenized_texts: list[list[str]]
    ) -> list[float]:
        if all(len(tokenized_text) == 0 for tokenized_text in tokenized_texts):
            return [0.0] * len(tokenized_texts)
        bm25 = BM25Okapi(tokenized_texts)
        scores = bm25.get_scores(tokenized_query)
        return scores.tolist()
