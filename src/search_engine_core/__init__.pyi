from typing import Iterator, ItemsView, KeysView, Optional

class StemmedToken:
    stemmed: str
    start: int
    end: int

    def __init__(self) -> None: ...
    def __repr__(self) -> str: ...

class Tokenizer:
    def __init__(self) -> None: ...
    def tokenize(self, text: str) -> list[StemmedToken]: ...

class IndexBuildResult:
    total_time: float
    counting_time: float
    tokenization_time: float
    bm25_time: float
    bm25_collection_time: float
    tokenize_time: float
    register_time: float
    add_tokens_time: float
    memory_estimation_time: float
    persist_time: float
    merge_time: float
    num_documents: int
    tier_doc_counts: list[int]
    index_path: str

    def __init__(self) -> None: ...
    def __repr__(self) -> str: ...

def build_tiered_index(
    filename: str,
    index_dir: str,
    percentiles: list[float] = [],
    max_memory_mb: int = 500,
    verbose: bool = False,
) -> IndexBuildResult: ...

class PostingMap:
    def __contains__(self, key: int) -> bool: ...
    def __getitem__(self, key: int) -> list[int]: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[int]: ...
    def keys(self) -> KeysView[int]: ...
    def items(self) -> ItemsView[int, list[int]]: ...
    def values(self) -> Iterator[list[int]]: ...

class PostingLists:
    title: PostingMap
    body: PostingMap

    def __init__(self) -> None: ...
    def __repr__(self) -> str: ...

class Document:
    id: str
    url: str
    title: str
    body: str
    title_tokens: list[StemmedToken]
    body_tokens: list[StemmedToken]

    @property
    def title_token_count(self) -> int: ...
    @property
    def body_token_count(self) -> int: ...
    @property
    def title_stems(self) -> list[str]: ...
    @property
    def body_stems(self) -> list[str]: ...

    def __init__(
        self,
        id: str,
        url: str,
        title: str,
        body: str,
        title_tokens: list[StemmedToken],
        body_tokens: list[StemmedToken],
    ) -> None: ...
    def __repr__(self) -> str: ...

class InvertedIndex:
    def __init__(self, index_dir: str) -> None: ...
    def __repr__(self) -> str: ...
    @property
    def num_tiers(self) -> int: ...
    @property
    def num_documents(self) -> int: ...
    @property
    def vocab_size(self) -> int: ...
    def get_vocab_size(self, tier: int) -> int: ...
    def contains(self, token: str, tier: int = -1) -> bool: ...
    def get_postings(self, token: str, tier: int) -> Optional[PostingLists]: ...
    def get_document(self, docid: int) -> Optional[Document]: ...

class Snippeter:
    window_size: int

    def __init__(
        self,
        queries: list[str],
        window_size: int = 250,
        highlight_start: str = "[bold yellow]",
        highlight_end: str = "[/bold yellow]",
    ) -> None: ...
    def __repr__(self) -> str: ...
    def get_highlighted_snippet(self, input: str, input_tokens: list[StemmedToken]) -> str: ...

class TextFeatureResults:
    bm25_url: list[float]
    bm25_title: list[float]
    bm25_body: list[float]
    num_matched_terms: list[int]
    frac_matched_terms: list[float]
    first_occurrence_title: list[float]
    first_occurrence_body: list[float]
    exact_phrase_match: list[int]
    bigram_coverage: list[int]
    tfidf_cosine: list[float]
    url_depth: list[float]
    len_title: list[float]
    len_body: list[float]

def compute_text_features(
    tokenized_query: list[str],
    docs: list[Document],
    tokenized_urls: list[list[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> TextFeatureResults: ...

def compute_text_features_by_idx(
    index: InvertedIndex,
    doc_idxs: list[int],
    raw_query: str,
    k1: float = 1.5,
    b: float = 0.75,
) -> TextFeatureResults: ...

def get_bm25_scores(
    tokenized_query: list[str],
    tokenized_texts: list[list[str]],
    k1: float = 1.5,
    b: float = 0.75
) -> list[float]: ...

def get_num_matched_terms(
    tokenized_query: list[str], tokenized_texts: list[list[str]]
) -> list[int]: ...

def get_frac_matched_terms(
    tokenized_query: list[str], tokenized_texts: list[list[str]]
) -> list[float]: ...

def get_first_occurrence(
    tokenized_query: list[str], tokenized_texts: list[list[str]]
) -> list[float]: ...

def get_exact_phrase_match(
    tokenized_query: list[str], tokenized_texts: list[list[str]]
) -> list[int]: ...

def get_bigram_coverage(
    tokenized_query: list[str], tokenized_texts: list[list[str]]
) -> list[int]: ...
