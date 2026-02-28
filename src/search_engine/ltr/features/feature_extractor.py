from enum import StrEnum

import torch

from search_engine.embedder import Embedder
from search_engine.ltr.data.dataset_utils import FeatureEmbedder
from search_engine_core import (
    Document,
    InvertedIndex,
    TextFeatureResults,
    Tokenizer,
    compute_text_features,
    compute_text_features_by_idx,
)


class DocumentFeatures(StrEnum):
    EMBED_COSINE = ("embed_cosine",)
    BM25_URL = ("bm25_url",)
    BM25_TITLE = ("bm25_title",)
    BM25_BODY = ("bm25_body",)
    LEN_TITLE = ("length_title",)
    LEN_BODY = ("length_body",)
    FIRST_OCCUR_TITLE = ("first_occurence_title",)
    FIRST_OCCUR_BODY = ("first_occurence_body",)
    TFIDF_COSINE = ("tfidf_cosine",)
    NUM_MATCHED_TERMS = ("num_matched_terms",)
    FRAC_MATCHED_TERMS = ("frac_matched_terms",)
    EXACT_PHRASE_MATCH = ("exact_phrase_match",)
    BIGRAM_COVERAGE = ("bigram_coverage",)
    URL_DEPTH = ("url_depth",)


FEATURE_DISPLAY_NAMES: dict[DocumentFeatures, str] = {
    DocumentFeatures.EMBED_COSINE: "Embedding Similarity",
    DocumentFeatures.BM25_URL: "BM25 URL",
    DocumentFeatures.BM25_TITLE: "BM25 Title",
    DocumentFeatures.BM25_BODY: "BM25 Body",
    DocumentFeatures.LEN_TITLE: "Title Length",
    DocumentFeatures.LEN_BODY: "Body Length",
    DocumentFeatures.FIRST_OCCUR_TITLE: "First Occurrence (Title)",
    DocumentFeatures.FIRST_OCCUR_BODY: "First Occurrence (Body)",
    DocumentFeatures.TFIDF_COSINE: "TF-IDF Similarity",
    DocumentFeatures.NUM_MATCHED_TERMS: "Matched Terms",
    DocumentFeatures.FRAC_MATCHED_TERMS: "Fraction Matched Terms",
    DocumentFeatures.EXACT_PHRASE_MATCH: "Exact Phrase Match",
    DocumentFeatures.BIGRAM_COVERAGE: "Bigram Coverage",
    DocumentFeatures.URL_DEPTH: "URL Depth",
}


_BATCHED_FEATURES = {
    DocumentFeatures.BM25_URL,
    DocumentFeatures.BM25_TITLE,
    DocumentFeatures.BM25_BODY,
    DocumentFeatures.FIRST_OCCUR_TITLE,
    DocumentFeatures.FIRST_OCCUR_BODY,
    DocumentFeatures.NUM_MATCHED_TERMS,
    DocumentFeatures.FRAC_MATCHED_TERMS,
    DocumentFeatures.EXACT_PHRASE_MATCH,
    DocumentFeatures.BIGRAM_COVERAGE,
    DocumentFeatures.TFIDF_COSINE,
    DocumentFeatures.LEN_TITLE,
    DocumentFeatures.LEN_BODY,
    DocumentFeatures.URL_DEPTH,
}

_BATCH_FIELD_MAP: dict[DocumentFeatures, str] = {
    DocumentFeatures.BM25_URL: "bm25_url",
    DocumentFeatures.BM25_TITLE: "bm25_title",
    DocumentFeatures.BM25_BODY: "bm25_body",
    DocumentFeatures.FIRST_OCCUR_TITLE: "first_occurrence_title",
    DocumentFeatures.FIRST_OCCUR_BODY: "first_occurrence_body",
    DocumentFeatures.NUM_MATCHED_TERMS: "num_matched_terms",
    DocumentFeatures.FRAC_MATCHED_TERMS: "frac_matched_terms",
    DocumentFeatures.EXACT_PHRASE_MATCH: "exact_phrase_match",
    DocumentFeatures.BIGRAM_COVERAGE: "bigram_coverage",
    DocumentFeatures.TFIDF_COSINE: "tfidf_cosine",
    DocumentFeatures.LEN_TITLE: "len_title",
    DocumentFeatures.LEN_BODY: "len_body",
    DocumentFeatures.URL_DEPTH: "url_depth",
}


class FeatureExtractor:
    def __init__(
        self,
        embedder: Embedder | FeatureEmbedder | None = Embedder(embed_dim=None),
        doc_features: list[DocumentFeatures] | None = None,
    ):
        self.tokenizer = Tokenizer()
        self.embedder = embedder or Embedder(embed_dim=None, embed_model=None)
        self.doc_features = sorted(doc_features or list(DocumentFeatures))
        self._feature_fns = {
            DocumentFeatures.EMBED_COSINE: self._embed_cosine,
        }

    def get_features(
        self,
        query: str,
        docs: list[Document] | None = None,
        doc_idxs: list[int] | None = None,
        inverted_index: InvertedIndex | None = None,
    ) -> dict[str, float]:
        self._query = query
        self._docs = docs
        self._doc_idxs = doc_idxs

        if doc_idxs is not None and inverted_index is not None:
            self._text_features: TextFeatureResults = compute_text_features_by_idx(
                inverted_index, doc_idxs, query
            )
        else:
            assert docs is not None, (
                "docs required when inverted_index/doc_idxs unavailable"
            )
            self._tokenized_query = [t.stemmed for t in self.tokenizer.tokenize(query)]
            self._tokenized_urls = [
                [t.stemmed for t in self.tokenizer.tokenize(doc.url)] for doc in docs
            ]
            self._text_features = compute_text_features(
                self._tokenized_query, docs, self._tokenized_urls
            )

        result: dict[str, float] = {}
        for feat in self.doc_features:
            if feat in _BATCHED_FEATURES:
                result[feat.value] = getattr(
                    self._text_features, _BATCH_FIELD_MAP[feat]
                )
            else:
                result[feat.value] = self._feature_fns[feat]()
        return result

    def get_feature_tensor(
        self,
        query: str,
        docs: list[Document] | None = None,
        doc_idxs: list[int] | None = None,
        inverted_index: InvertedIndex | None = None,
    ) -> torch.Tensor:
        feature_dict = self.get_features(
            query, docs, doc_idxs=doc_idxs, inverted_index=inverted_index
        )
        features_per_doc = [feature_dict[feat.value] for feat in self.doc_features]
        return torch.tensor(list(zip(*features_per_doc)), dtype=torch.float32)

    def _embed_cosine(self) -> list[float]:
        if self._doc_idxs is not None and self.embedder.has_index_embeddings():
            return self.embedder.get_similarities_by_idx(self._query, self._doc_idxs)
        return self.embedder.get_similarities(self._query, self._docs)
