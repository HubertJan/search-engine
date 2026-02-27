from dataclasses import dataclass
import torch
from pathlib import Path

from search_engine.search import search, Node
from search_engine.embedder import Embedder, EmbeddingModel
from search_engine.ltr import DocumentFeatures, FeatureExtractor, LTRModel
from search_engine.query_parser import collect_search_terms, parse_query
from search_engine_core import (
    build_tiered_index,
    InvertedIndex,
    IndexBuildResult,
    Snippeter,
)

BOOLEAN_EXPR = ["AND", "OR", "NOT", '"', "&", "(", ")"]

@dataclass
class SearchResult:
    doc_id: str
    url: str
    title: str
    snippet: str


class SearchEngine():
    def __init__(
        self,
        num_results: int = 5,
        pre_ranking_results: int = 100,
        snippet_window_size: int = 250,
        embed_dim: int | None = 64,
        embed_dtype: str = "float64",
        embed_model: EmbeddingModel | None = EmbeddingModel.MINI_LM,
        doc_features: DocumentFeatures | None = None,
    ):
        self.feature_extractor = FeatureExtractor(doc_features=doc_features)
        self.embedder = Embedder(
            embed_dim=embed_dim,
            embed_dtype=embed_dtype,
            embed_model=embed_model
        )
        self.num_results = num_results
        self.pre_ranking_results = pre_ranking_results
        self.snippet_window_size = snippet_window_size
        self.doc_features = doc_features


    def load_ranking_model(self, ranking_model_path: Path) -> LTRModel:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ranking_model = LTRModel(len(self.doc_features)).to(self.device)
        self.ranking_model.load_state_dict(
            torch.load(ranking_model_path, map_location=self.device)
        )
        self.ranking_model.eval()


    def load_index(self, inverted_index_path: Path) -> InvertedIndex:
        self.inverted_index = InvertedIndex(str(inverted_index_path))
        self.embedder.load_embeddings_to_memory(inverted_index_path)


    def build_index(
        self,
        tsv_path: Path,
        out_path: Path,
        tier_percentiles: list[float] = []
    ) -> IndexBuildResult:
        index_build_result = build_tiered_index(
            filename=str(tsv_path),
            index_dir=str(out_path),
            percentiles=tier_percentiles,
            verbose=True,
        )
        self.embedder.create_embeddings_for_index(
            Path(index_build_result.index_path)
        )
        return index_build_result


    def _boolean_search(self, parsed_query: Node, num_results: int) -> list[int]:
        document_set = search(
            self.inverted_index,
            parsed_query,
            min_results=num_results,
        )
        return list(document_set.documents.keys())


    def _embedding_search(self, text_query: str, num_results: int) -> list[int]:
        return self.embedder.search(text_query, self.pre_ranking_results)


    def search(self, text_query: str, use_ranking_model: bool = True) -> list[SearchResult]:
        assert not use_ranking_model or getattr(self, 'ranking_model', None), \
            "Can't use a ranking model if no model was loaded."

        parsed_query = parse_query(text_query)
        snippeter = Snippeter(collect_search_terms(parsed_query))
        num_candidates = (
            self.pre_ranking_results if use_ranking_model else self.num_results
        )

        if any(expr in text_query for expr in BOOLEAN_EXPR):
            doc_idxs = self._boolean_search(
                parsed_query=parsed_query,
                num_results=num_candidates
            )
        else:
            doc_idxs = self._embedding_search(
                text_query=text_query,
                num_results=num_candidates
            )

        if use_ranking_model:
            docs = [
                self.inverted_index.get_document(doc_idx)
                for doc_idx in doc_idxs
            ]
            input_features = self.feature_extractor.get_feature_tensor(
                query=text_query, docs=docs
            ).unsqueeze(0).to(self.device)
        
            with torch.no_grad():
                scores = self.ranking_model(input_features).squeeze(0).squeeze(-1)
                ranked_indices = torch.argsort(scores, descending=True)
                doc_idxs = [doc_idxs[i] for i in ranked_indices]
        
        result = [
            self.inverted_index.get_document(doc_idxs[idx])
            for idx in range(min(self.num_results, len(doc_idxs)))
        ]

        return [
            SearchResult(
                doc.id,
                doc.url,
                snippeter.get_highlighted_snippet(doc.title, doc.title_tokens),
                snippeter.get_highlighted_snippet(doc.body, doc.body_tokens),
            )
            for doc in result
        ]
