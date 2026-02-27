"""
Storage breakdown analyzers for inverted index binary files.

Each public function is independent and can be called on a single file.
All functions return FileAnalysis objects with per-component byte breakdowns.
Sampling-based functions draw a random subset of records to estimate the
share each component takes of the total file, then extrapolate to the full size.

Binary format reference (from the C++ builder):

documents.bin
    Per document (sequential):
        uint32  id_len      + id_len bytes       (id string)
        uint32  url_len     + url_len bytes       (url string)
        uint32  title_len   + title_len bytes     (title string)
        uint32  body_len    + body_len bytes      (body string)
        uint32  title_tok_count
            per token: uint32 stem_len + stem_len bytes + size_t start + size_t end
        uint32  body_tok_count
            per token: uint32 stem_len + stem_len bytes + size_t start + size_t end

documents.idx
    uint32  doc_count
    per doc: uint64 offset + uint64 length   (16 bytes per entry)

tier_N/tokens.idx
    uint32  N
    per token: uint16 len + len bytes + uint64 offset + uint64 length

tier_N/postings.bin
    Per token (addressed via tokens.idx):
        int32   title_doc_count
        per doc: int32 docid + int32 pos_count + pos_count * int32
        int32   body_doc_count
        per doc: int32 docid + int32 pos_count + pos_count * int32

embeddings.bin
    Raw packed numpy array: num_docs * embed_dim * sizeof(dtype)
    Default dtype=float64, embed_dim=64  =>  512 bytes per doc
"""

from __future__ import annotations

import random
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# size_t on 64-bit Linux is 8 bytes
_SIZET = 8


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class ComponentBreakdown:
    name: str
    bytes: int
    share: float  # percentage of total file size (0-100)

    def __repr__(self) -> str:
        return f"ComponentBreakdown({self.name!r}, {self.bytes} B, {self.share:.1f}%)"


@dataclass
class FileAnalysis:
    file_path: Path
    total_bytes: int
    components: list[ComponentBreakdown] = field(default_factory=list)
    note: Optional[str] = None

    def _fill_shares(self) -> None:
        for c in self.components:
            c.share = (c.bytes / self.total_bytes * 100) if self.total_bytes else 0.0


@dataclass
class IndexAnalysis:
    index_dir: Path
    files: list[FileAnalysis] = field(default_factory=list)
    missing_optional: list[str] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(f.total_bytes for f in self.files)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_index_dir(index_dir: Path) -> list[str]:
    """Return a list of missing required file paths (strings).

    An empty return value means the directory is a valid index.
    Required: documents.bin, documents.idx, and at least one tier_N/ with
    postings.bin and tokens.idx inside.
    """
    missing: list[str] = []

    for name in ("documents.bin", "documents.idx"):
        p = index_dir / name
        if not p.exists():
            missing.append(str(p))

    tier_dirs = _discover_tiers(index_dir)
    if not tier_dirs:
        missing.append(str(index_dir / "tier_1") + "  (no tier_N/ directories found)")
    else:
        for td in tier_dirs:
            for name in ("postings.bin", "tokens.idx"):
                p = td / name
                if not p.exists():
                    missing.append(str(p))

    return missing


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _discover_tiers(index_dir: Path) -> list[Path]:
    tiers = sorted(
        (d for d in index_dir.iterdir() if d.is_dir() and d.name.startswith("tier_")),
        key=lambda d: int(d.name.split("_", 1)[1]),
    )
    return tiers


def _read_u16(f) -> int:
    return struct.unpack("<H", f.read(2))[0]


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_i32(f) -> int:
    return struct.unpack("<i", f.read(4))[0]


def _read_sizet(f) -> int:
    return struct.unpack("<Q", f.read(_SIZET))[0]


def _read_string_raw(f) -> tuple[int, int]:
    """Read a length-prefixed string.  Returns (prefix_bytes, data_bytes)."""
    length = _read_u32(f)
    if length:
        f.read(length)
    return 4, length


def _measure_string(f) -> dict[str, int]:
    """Read a uint32-prefixed string, return byte counts per component."""
    length = _read_u32(f)
    if length:
        f.read(length)
    return {"prefix": 4, "data": length}


def _measure_stemmed_tokens(f) -> dict[str, int]:
    """Read a token list.  Returns byte counts split into sub-components."""
    count = _read_u32(f)
    count_prefix = 4
    stem_prefix_total = 0
    stem_data_total = 0
    offsets_total = 0

    for _ in range(count):
        stem_len = _read_u32(f)
        if stem_len:
            f.read(stem_len)
        stem_prefix_total += 4
        stem_data_total += stem_len
        _read_sizet(f)  # start
        _read_sizet(f)  # end
        offsets_total += _SIZET * 2

    return {
        "count_prefix": count_prefix,
        "stem_prefix": stem_prefix_total,
        "stem_data": stem_data_total,
        "token_offsets": offsets_total,
    }


# ---------------------------------------------------------------------------
# documents.idx
# ---------------------------------------------------------------------------


def analyze_documents_idx(path: Path) -> FileAnalysis:
    """Exact breakdown of documents.idx (fully deterministic, no sampling needed)."""
    path = Path(path)
    total = path.stat().st_size

    with path.open("rb") as f:
        doc_count = _read_u32(f)

    header_bytes = 4
    entry_bytes = doc_count * 16  # uint64 offset + uint64 length

    analysis = FileAnalysis(file_path=path, total_bytes=total)
    analysis.components = [
        ComponentBreakdown("header (doc_count u32)", header_bytes, 0.0),
        ComponentBreakdown(
            f"entries ({doc_count} docs × 16 B)",
            entry_bytes,
            0.0,
        ),
    ]
    analysis._fill_shares()
    return analysis


# ---------------------------------------------------------------------------
# documents.bin
# ---------------------------------------------------------------------------


def analyze_documents_bin(
    path: Path,
    idx_path: Path,
    sample_size: int = 100,
) -> FileAnalysis:
    """Estimate per-component storage in documents.bin by sampling documents.

    Components:
        id (prefix + data), url (prefix + data), title (prefix + data),
        body (prefix + data), title_tokens (count + stem prefixes + stem data + offsets),
        body_tokens (count + stem prefixes + stem data + offsets)
    """
    path = Path(path)
    idx_path = Path(idx_path)
    total = path.stat().st_size

    # Load all (offset, length) pairs from the index
    with idx_path.open("rb") as f:
        doc_count = _read_u32(f)
        offsets = [
            (_read_u64(f), _read_u64(f)) for _ in range(doc_count)
        ]

    n = min(sample_size, doc_count)
    sampled = random.sample(range(doc_count), n) if doc_count > n else list(range(doc_count))

    accum: dict[str, int] = {
        "id_prefix": 0,
        "id_data": 0,
        "url_prefix": 0,
        "url_data": 0,
        "title_prefix": 0,
        "title_data": 0,
        "body_prefix": 0,
        "body_data": 0,
        "title_tokens_count_prefix": 0,
        "title_tokens_stem_prefix": 0,
        "title_tokens_stem_data": 0,
        "title_tokens_offsets": 0,
        "body_tokens_count_prefix": 0,
        "body_tokens_stem_prefix": 0,
        "body_tokens_stem_data": 0,
        "body_tokens_offsets": 0,
    }
    sampled_bytes = 0

    with path.open("rb") as f:
        for idx in sampled:
            doc_offset, doc_len = offsets[idx]
            sampled_bytes += doc_len
            f.seek(doc_offset)

            for field_name in ("id", "url", "title", "body"):
                m = _measure_string(f)
                accum[f"{field_name}_prefix"] += m["prefix"]
                accum[f"{field_name}_data"] += m["data"]

            for tok_field in ("title_tokens", "body_tokens"):
                m = _measure_stemmed_tokens(f)
                accum[f"{tok_field}_count_prefix"] += m["count_prefix"]
                accum[f"{tok_field}_stem_prefix"] += m["stem_prefix"]
                accum[f"{tok_field}_stem_data"] += m["stem_data"]
                accum[f"{tok_field}_offsets"] += m["token_offsets"]

    # Extrapolate: scale by total_bytes / sampled_bytes
    scale = total / sampled_bytes if sampled_bytes else 1.0

    def scaled(v: int) -> int:
        return round(v * scale)

    components = [
        ComponentBreakdown("id (length prefix)", scaled(accum["id_prefix"]), 0.0),
        ComponentBreakdown("id (string data)", scaled(accum["id_data"]), 0.0),
        ComponentBreakdown("url (length prefix)", scaled(accum["url_prefix"]), 0.0),
        ComponentBreakdown("url (string data)", scaled(accum["url_data"]), 0.0),
        ComponentBreakdown("title (length prefix)", scaled(accum["title_prefix"]), 0.0),
        ComponentBreakdown("title (string data)", scaled(accum["title_data"]), 0.0),
        ComponentBreakdown("body (length prefix)", scaled(accum["body_prefix"]), 0.0),
        ComponentBreakdown("body (string data)", scaled(accum["body_data"]), 0.0),
        ComponentBreakdown(
            "title_tokens (count prefix)", scaled(accum["title_tokens_count_prefix"]), 0.0
        ),
        ComponentBreakdown(
            "title_tokens (stem length prefixes)", scaled(accum["title_tokens_stem_prefix"]), 0.0
        ),
        ComponentBreakdown(
            "title_tokens (stem string data)", scaled(accum["title_tokens_stem_data"]), 0.0
        ),
        ComponentBreakdown(
            "title_tokens (start/end offsets)", scaled(accum["title_tokens_offsets"]), 0.0
        ),
        ComponentBreakdown(
            "body_tokens (count prefix)", scaled(accum["body_tokens_count_prefix"]), 0.0
        ),
        ComponentBreakdown(
            "body_tokens (stem length prefixes)", scaled(accum["body_tokens_stem_prefix"]), 0.0
        ),
        ComponentBreakdown(
            "body_tokens (stem string data)", scaled(accum["body_tokens_stem_data"]), 0.0
        ),
        ComponentBreakdown(
            "body_tokens (start/end offsets)", scaled(accum["body_tokens_offsets"]), 0.0
        ),
    ]

    analysis = FileAnalysis(
        file_path=path,
        total_bytes=total,
        components=components,
        note=f"Estimated from {n}/{doc_count} sampled documents",
    )
    analysis._fill_shares()
    return analysis


# ---------------------------------------------------------------------------
# tokens.idx  (per tier)
# ---------------------------------------------------------------------------


def analyze_tokens_idx(path: Path, sample_size: int = 100) -> FileAnalysis:
    """Breakdown of a tier tokens.idx file.

    Components:
        header (N count), token string length prefixes,
        token string data, postings offset+length metadata
    """
    path = Path(path)
    total = path.stat().st_size

    with path.open("rb") as f:
        n_tokens = _read_u32(f)
        header_bytes = 4

        # Each entry: 2 (u16 len) + len (token chars) + 8 (offset) + 8 (length)
        # We read all entries to get exact counts (tokens.idx is small enough)
        n = min(sample_size, n_tokens)
        indices = (
            sorted(random.sample(range(n_tokens), n))
            if n_tokens > n
            else list(range(n_tokens))
        )

        # We must read sequentially, so read everything and only measure sampled entries
        all_entries: list[tuple[int, int]] = []  # (token_len, entry_start_pos)
        for _ in range(n_tokens):
            token_len = _read_u16(f)
            f.read(token_len)
            f.read(8 + 8)  # offset + length
            all_entries.append((token_len, 0))

    sampled_token_data = sum(all_entries[i][0] for i in indices)
    sampled_token_prefix = n * 2      # u16 per entry
    sampled_meta = n * 16             # 8+8 per entry
    sampled_total_entry_bytes = sampled_token_prefix + sampled_token_data + sampled_meta

    full_entry_bytes = total - header_bytes
    scale = full_entry_bytes / sampled_total_entry_bytes if sampled_total_entry_bytes else 1.0

    def scaled(v: int) -> int:
        return round(v * scale)

    components = [
        ComponentBreakdown("header (token count u32)", header_bytes, 0.0),
        ComponentBreakdown(
            "token length prefixes (u16 each)", scaled(sampled_token_prefix), 0.0
        ),
        ComponentBreakdown("token string data", scaled(sampled_token_data), 0.0),
        ComponentBreakdown(
            "postings offset+length metadata (2×u64 each)", scaled(sampled_meta), 0.0
        ),
    ]

    analysis = FileAnalysis(
        file_path=path,
        total_bytes=total,
        components=components,
        note=f"Estimated from {n}/{n_tokens} sampled tokens",
    )
    analysis._fill_shares()
    return analysis


# ---------------------------------------------------------------------------
# postings.bin  (per tier)
# ---------------------------------------------------------------------------


def analyze_postings_bin(
    path: Path,
    tokens_idx_path: Path,
    sample_size: int = 100,
) -> FileAnalysis:
    """Estimate per-component storage in postings.bin by sampling token posting lists.

    Components (split by title vs body):
        doc-count headers, docid fields,
        position-count fields, position data
    """
    path = Path(path)
    tokens_idx_path = Path(tokens_idx_path)
    total = path.stat().st_size

    # Load all ByteRanges from tokens.idx
    with tokens_idx_path.open("rb") as f:
        n_tokens = _read_u32(f)
        ranges: list[tuple[int, int]] = []
        for _ in range(n_tokens):
            token_len = _read_u16(f)
            f.read(token_len)
            offset = _read_u64(f)
            length = _read_u64(f)
            ranges.append((offset, length))

    n = min(sample_size, n_tokens)
    sampled_indices = (
        random.sample(range(n_tokens), n) if n_tokens > n else list(range(n_tokens))
    )

    accum: dict[str, int] = {
        "title_doc_count_header": 0,
        "title_docid": 0,
        "title_pos_count": 0,
        "title_positions": 0,
        "body_doc_count_header": 0,
        "body_docid": 0,
        "body_pos_count": 0,
        "body_positions": 0,
    }
    sampled_bytes = 0

    with path.open("rb") as f:
        for idx in sampled_indices:
            offset, length = ranges[idx]
            sampled_bytes += length
            f.seek(offset)

            for field_name in ("title", "body"):
                doc_count = _read_i32(f)
                accum[f"{field_name}_doc_count_header"] += 4
                for _ in range(doc_count):
                    _read_i32(f)  # docid
                    pos_count = _read_i32(f)
                    f.read(pos_count * 4)  # positions
                    accum[f"{field_name}_docid"] += 4
                    accum[f"{field_name}_pos_count"] += 4
                    accum[f"{field_name}_positions"] += pos_count * 4

    scale = total / sampled_bytes if sampled_bytes else 1.0

    def scaled(v: int) -> int:
        return round(v * scale)

    components = [
        ComponentBreakdown(
            "title: doc-count headers (i32)", scaled(accum["title_doc_count_header"]), 0.0
        ),
        ComponentBreakdown("title: docid fields (i32)", scaled(accum["title_docid"]), 0.0),
        ComponentBreakdown(
            "title: position-count fields (i32)", scaled(accum["title_pos_count"]), 0.0
        ),
        ComponentBreakdown(
            "title: position data (i32 per position)", scaled(accum["title_positions"]), 0.0
        ),
        ComponentBreakdown(
            "body: doc-count headers (i32)", scaled(accum["body_doc_count_header"]), 0.0
        ),
        ComponentBreakdown("body: docid fields (i32)", scaled(accum["body_docid"]), 0.0),
        ComponentBreakdown(
            "body: position-count fields (i32)", scaled(accum["body_pos_count"]), 0.0
        ),
        ComponentBreakdown(
            "body: position data (i32 per position)", scaled(accum["body_positions"]), 0.0
        ),
    ]

    analysis = FileAnalysis(
        file_path=path,
        total_bytes=total,
        components=components,
        note=f"Estimated from {n}/{n_tokens} sampled tokens",
    )
    analysis._fill_shares()
    return analysis


# ---------------------------------------------------------------------------
# embeddings.bin
# ---------------------------------------------------------------------------


def analyze_embeddings_bin(
    path: Path,
    embed_dim: int = 64,
    dtype: str = "float64",
) -> FileAnalysis:
    """Exact breakdown of embeddings.bin.

    The file is a raw packed numpy array of shape (num_docs, embed_dim).
    """
    import numpy as np

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"embeddings.bin not found: {path}")

    total = path.stat().st_size
    bytes_per_element = np.dtype(dtype).itemsize
    bytes_per_vec = embed_dim * bytes_per_element
    num_docs = total // bytes_per_vec if bytes_per_vec else 0

    components = [
        ComponentBreakdown(
            f"embedding vectors ({num_docs} docs × {embed_dim} dims × {bytes_per_element} B)",
            num_docs * bytes_per_vec,
            0.0,
        ),
    ]
    if total % bytes_per_vec != 0:
        leftover = total % bytes_per_vec
        components.append(ComponentBreakdown("unaligned tail bytes", leftover, 0.0))

    analysis = FileAnalysis(
        file_path=path,
        total_bytes=total,
        components=components,
        note=f"dtype={dtype}, embed_dim={embed_dim}, {num_docs} vectors",
    )
    analysis._fill_shares()
    return analysis


# ---------------------------------------------------------------------------
# Tier-level convenience wrapper
# ---------------------------------------------------------------------------


def analyze_tier(tier_dir: Path, sample_size: int = 100) -> list[FileAnalysis]:
    """Analyze both files in a tier directory.

    Returns [tokens_idx_analysis, postings_bin_analysis].
    """
    tier_dir = Path(tier_dir)
    tokens_idx_path = tier_dir / "tokens.idx"
    postings_bin_path = tier_dir / "postings.bin"

    return [
        analyze_tokens_idx(tokens_idx_path, sample_size=sample_size),
        analyze_postings_bin(postings_bin_path, tokens_idx_path, sample_size=sample_size),
    ]


# ---------------------------------------------------------------------------
# Full-index analysis
# ---------------------------------------------------------------------------


def analyze_index(index_dir: Path, sample_size: int = 100) -> IndexAnalysis:
    """Analyze all files in an inverted index directory.

    Raises ValueError if required files are missing.
    embeddings.bin is optional; if absent it is recorded in missing_optional.
    """
    index_dir = Path(index_dir)
    missing = validate_index_dir(index_dir)
    if missing:
        raise ValueError(
            "Index directory is missing required files:\n  "
            + "\n  ".join(missing)
        )

    result = IndexAnalysis(index_dir=index_dir)

    # documents.idx (exact)
    result.files.append(analyze_documents_idx(index_dir / "documents.idx"))

    # documents.bin (sampled)
    result.files.append(
        analyze_documents_bin(
            index_dir / "documents.bin",
            index_dir / "documents.idx",
            sample_size=sample_size,
        )
    )

    # tiers
    for tier_dir in _discover_tiers(index_dir):
        for fa in analyze_tier(tier_dir, sample_size=sample_size):
            result.files.append(fa)

    # embeddings.bin (optional)
    embeddings_path = index_dir / "embeddings.bin"
    if embeddings_path.exists():
        result.files.append(analyze_embeddings_bin(embeddings_path))
    else:
        result.missing_optional.append(
            "embeddings.bin (not yet created — run the embedder step)"
        )

    return result
