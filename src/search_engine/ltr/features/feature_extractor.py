from enum import StrEnum

import torch

from search_engine.embedder import Embedder
from search_engine.ltr.data.dataset_utils import FeatureEmbedder
from search_engine_core import (
    Document,
    TextFeatureResults,
    Tokenizer,
    compute_text_features,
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
            DocumentFeatures.LEN_TITLE: self._len_title,
            DocumentFeatures.LEN_BODY: self._len_body,
            DocumentFeatures.URL_DEPTH: self._url_depth,
        }

    def get_features(
        self, query: str, docs: list[Document], doc_idxs: list[int] | None = None
    ) -> dict[str, float]:
        self._query = query
        self._docs = docs
        self._doc_idxs = doc_idxs
        self._urls = [doc.url for doc in docs]
        self._tokenized_query = [t.stemmed for t in self.tokenizer.tokenize(query)]
        self._tokenized_urls = [
            [t.stemmed for t in self.tokenizer.tokenize(doc.url)] for doc in docs
        ]

        self._text_features: TextFeatureResults = compute_text_features(
            self._tokenized_query, docs, self._tokenized_urls
        )

        result: dict[str, float] = {}
        for feat in self.doc_features:
            print(f"Computing feature: {feat}")
            if feat in _BATCHED_FEATURES:
                result[feat.value] = getattr(
                    self._text_features, _BATCH_FIELD_MAP[feat]
                )
            else:
                result[feat.value] = self._feature_fns[feat]()
        return result

    def get_feature_tensor(
        self, query: str, docs: list[Document], doc_idxs: list[int] | None = None
    ) -> torch.Tensor:
        feature_dict = self.get_features(query, docs, doc_idxs=doc_idxs)
        print("Feature dictionary computed")
        features_per_doc = [feature_dict[feat.value] for feat in self.doc_features]
        print("Document features computed")
        return torch.tensor(list(zip(*features_per_doc)), dtype=torch.float32)

    def _embed_cosine(self) -> list[float]:
        print("Computing embed cosine")
        if self._doc_idxs is not None and self.embedder.has_index_embeddings():
            similarities = self.embedder.get_similarities_by_idx(
                self._query, self._doc_idxs
            )
            print("Embed cosine computed")
            return similarities
        return self.embedder.get_similarities(self._query, self._docs)

    def _len_title(self) -> list[float]:
        return [float(doc.title_token_count) for doc in self._docs]

    def _len_body(self) -> list[float]:
        return [float(doc.body_token_count) for doc in self._docs]

    def _url_depth(self) -> list[float]:
        return [float(url.count("/")) for url in self._urls]
