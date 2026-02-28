from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import torch

from search_engine.config import SearchMode
from search_engine.embedder import Embedder, EmbeddingModel
from search_engine.ltr import (
    DocumentFeatures,
    FEATURE_DISPLAY_NAMES,
    FeatureExtractor,
    LTRModel,
    compute_feature_relevance,
)
from search_engine.query_parser import (
    Node,
    NotNode,
    TextNode,
    collect_search_terms,
    parse_query,
)
from search_engine.search import search as _boolean_search
from search_engine_core import (
    IndexBuildResult,
    InvertedIndex,
    Snippeter,
    build_tiered_index,
)

BOOLEAN_EXPR = ["AND", "OR", "NOT", '"', "&", "(", ")"]


class ResultSource(StrEnum):
    BOOLEAN = "boolean"
    EMBEDDING = "embedding"
    BOTH = "both"


def _query_has_negation_or_exact(text_query: str) -> bool:
    """Return ``True`` when *text_query* contains exact-match or NOT operators."""
    if '"' in text_query:
        return True
    tokens = text_query.split()
    return any(t in ("NOT", "-") or t.startswith("-") for t in tokens)


def _extract_text_terms(node: Node) -> list[str]:
    """Walk the AST and collect text from every ``TextNode``, skipping ``NotNode`` subtrees."""
    if isinstance(node, NotNode):
        return []
    if isinstance(node, TextNode):
        return [node.text]
    terms: list[str] = []
    for value in node.__dict__.values():
        if isinstance(value, Node):
            terms.extend(_extract_text_terms(value))
    return terms


@dataclass
class SearchResult:
    doc_id: str
    url: str
    title: str
    snippet: str
    source: ResultSource | None = None
    top_features: list[tuple[str, float]] | None = None


@dataclass
class SearchResponse:
    results: list[SearchResult]
    actual_mode: SearchMode


def load_index(index_path: Path) -> InvertedIndex:
    """Load an inverted index from disk."""
    return InvertedIndex(str(index_path))


def load_embeddings(
    index_path: Path,
    embed_dim: int,
    embed_dtype: str = "float64",
) -> Embedder:
    """Load a pre-built embeddings file into an Embedder ready for search.

    The Embedder is initialised without an encoding model (encode-only model
    is not needed for search-time embedding lookup).
    """
    embedder = Embedder(
        embed_dim=embed_dim,
        embed_dtype=embed_dtype,
        embed_model=EmbeddingModel.MINI_LM,
    )
    embedder.load_embeddings_to_memory(index_path)
    return embedder


def load_ltr_model(
    model_path: Path,
    doc_features: type[DocumentFeatures],
) -> tuple[LTRModel, torch.device]:
    """Load an LTR model from a .pth checkpoint.

    Returns (model, device) -- both are needed at inference time.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LTRModel(len(doc_features)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, device


def build_index(
    tsv_path: Path,
    out_path: Path,
    tier_percentiles: list[float] | None = None,
    embed_dim: int = 64,
) -> IndexBuildResult:
    """Build an inverted index from a TSV file and generate embeddings."""
    result = build_tiered_index(
        filename=str(tsv_path),
        index_dir=str(out_path),
        percentiles=tier_percentiles or [],
        verbose=True,
    )
    embedder = Embedder(embed_dim=embed_dim)
    embedder.create_embeddings_for_index(Path(result.index_path))
    return result


def search(
    text_query: str,
    inverted_index: InvertedIndex,
    *,
    search_mode: SearchMode = SearchMode.BOOLEAN,
    num_results: int = 10,
    embedder: Embedder | None = None,
    pre_ranking_results: int = 100,
    ltr_model: LTRModel | None = None,
    ltr_device: torch.device | None = None,
    feature_extractor: FeatureExtractor | None = None,
    detailed_results: bool = False,
    min_candidates: int = 100,
    show_feature_relevance: bool = False,
) -> SearchResponse:
    """Search the index and return ranked results.

    Parameters
    ----------
    text_query:
        The raw query string entered by the user.
    inverted_index:
        A loaded InvertedIndex instance.
    search_mode:
        ``"boolean"`` uses the inverted index directly; ``"embedding"`` uses
        nearest-neighbour search over pre-built embeddings; ``"hybrid"``
        combines boolean and embedding retrieval and re-ranks with an LTR
        model.  Hybrid silently falls back to boolean when the LTR model or
        embedder is unavailable, or when the query contains exact-match /
        NOT operators.
    num_results:
        Final number of results to return.
    embedder:
        Required when ``search_mode="embedding"`` or when ``ltr_model`` is
        provided and the LTR feature set includes embedding cosine similarity.
    pre_ranking_results:
        Candidate pool size when LTR re-ranking is active.
    ltr_model:
        Optional LTR re-ranker.  ``None`` means no re-ranking.
    ltr_device:
        The torch device the ``ltr_model`` lives on (ignored when
        ``ltr_model`` is None).
    feature_extractor:
        Required when ``ltr_model`` is provided.
    detailed_results:
        When ``True`` and the actual search mode is hybrid, each
        ``SearchResult`` is annotated with its retrieval origin
        (``boolean``, ``embedding``, or ``both``).
    show_feature_relevance:
        When ``True`` and an LTR model is active, compute LRP attributions
        and attach the top-3 most relevant features (with their percentage
        share of total absolute relevance) to each ``SearchResult``.
    """
    if search_mode == SearchMode.EMBEDDING and embedder is None:
        raise ValueError("search_mode='embedding' requires an Embedder")
    if ltr_model is not None and feature_extractor is None:
        raise ValueError("ltr_model requires a FeatureExtractor")

    if search_mode == SearchMode.HYBRID:
        can_hybrid = (
            ltr_model is not None
            and embedder is not None
            and not _query_has_negation_or_exact(text_query)
        )
        if not can_hybrid:
            search_mode = SearchMode.BOOLEAN

    parsed_query = parse_query(text_query)
    snippeter = Snippeter(collect_search_terms(parsed_query))
    if ltr_model is not None:
        num_candidates = max(min_candidates, pre_ranking_results, num_results)
    else:
        num_candidates = num_results

    boolean_idx_set: set[int] = set()
    embedding_idx_set: set[int] = set()

    if search_mode == SearchMode.HYBRID:
        boolean_doc_set = _boolean_search(
            inverted_index,
            parsed_query,
            min_results=num_candidates,
        )

        boolean_idxs = list(boolean_doc_set.documents.keys())

        embed_query = " ".join(_extract_text_terms(parsed_query))
        embedding_idxs = embedder.search(embed_query, num_candidates)
        if detailed_results:
            boolean_idx_set = set(boolean_idxs)
            embedding_idx_set = set(embedding_idxs)

        seen: set[int] = set()
        doc_idxs: list[int] = []
        for idx in boolean_idxs + embedding_idxs:
            if idx not in seen:
                seen.add(idx)
                doc_idxs.append(idx)
    elif search_mode == SearchMode.BOOLEAN:
        document_set = _boolean_search(
            inverted_index,
            parsed_query,
            min_results=num_candidates,
        )
        doc_idxs = list(document_set.documents.keys())
    else:
        doc_idxs = embedder.search(text_query, num_candidates)

    doc_relevance_map: dict[int, list[tuple[str, float]]] = {}
    if ltr_model is not None:
        doc_idxs = doc_idxs[:num_candidates]
        if doc_idxs:
            features = (
                feature_extractor.get_feature_tensor(
                    query=text_query,
                    doc_idxs=doc_idxs,
                    inverted_index=inverted_index,
                )
                .unsqueeze(0)
                .to(ltr_device)
            )
            if show_feature_relevance:
                output, relevance = compute_feature_relevance(ltr_model, features)
                scores = output.squeeze(0).squeeze(-1)
                # relevance shape: (1, num_docs, num_features) -> (num_docs, num_features)
                rel_per_doc = relevance.squeeze(0)
                feature_names = [
                    FEATURE_DISPLAY_NAMES[f] for f in feature_extractor.doc_features
                ]
                for i, doc_idx in enumerate(doc_idxs):
                    doc_rel = rel_per_doc[i].abs()
                    total = doc_rel.sum().item()
                    if total > 0:
                        pct = (doc_rel / total * 100).tolist()
                    else:
                        pct = [0.0] * len(feature_names)
                    top3_indices = sorted(
                        range(len(feature_names)), key=lambda j: pct[j], reverse=True
                    )[:3]
                    doc_relevance_map[doc_idx] = [
                        (feature_names[j], pct[j]) for j in top3_indices
                    ]
            else:
                with torch.no_grad():
                    scores = ltr_model(features).squeeze(0).squeeze(-1)
            ranked = torch.argsort(scores, descending=True)
            doc_idxs = [doc_idxs[i] for i in ranked]
    top_doc_idxs = doc_idxs[: min(num_results, len(doc_idxs))]
    top_docs = [inverted_index.get_document(idx) for idx in top_doc_idxs]

    source_map: dict[int, ResultSource] = {}
    if detailed_results and search_mode == SearchMode.HYBRID:
        for idx in top_doc_idxs:
            in_b = idx in boolean_idx_set
            in_e = idx in embedding_idx_set
            source_map[idx] = (
                ResultSource.BOTH
                if in_b and in_e
                else ResultSource.BOOLEAN
                if in_b
                else ResultSource.EMBEDDING
            )

    return SearchResponse(
        results=[
            SearchResult(
                doc_id=doc.id,
                url=doc.url,
                title=snippeter.get_highlighted_snippet(doc.title, doc.title_tokens),
                snippet=snippeter.get_highlighted_snippet(doc.body, doc.body_tokens),
                source=source_map.get(top_doc_idxs[i]),
                top_features=doc_relevance_map.get(top_doc_idxs[i]),
            )
            for i, doc in enumerate(top_docs)
        ],
        actual_mode=search_mode,
    )
