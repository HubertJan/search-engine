from __future__ import annotations

import hashlib
import shutil
import tomllib
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

CONFIG_DIR = Path.home() / ".search-engine"
CONFIG_FILE = CONFIG_DIR / "config.toml"
INDEXES_DIR = CONFIG_DIR / "indexes"
MODELS_DIR = CONFIG_DIR / "models"
HISTORY_FILE = CONFIG_DIR / "history"


class IndexLinkMode(StrEnum):
    SAFE_LINK = "safe_link"
    UNSAFE_LINK = "unsafe_link"
    COPY = "copy"


class SearchMode(StrEnum):
    BOOLEAN = "boolean"
    EMBEDDING = "embedding"
    HYBRID = "hybrid"


@dataclass
class Profile:
    index_name: str
    num_results: int = 10
    search_mode: SearchMode = SearchMode.BOOLEAN
    embed_dim: int = 64
    embed_results: int = 100
    active_ltr_model: str = ""
    ltr_models: list[str] = field(default_factory=list)
    index_link_mode: IndexLinkMode = IndexLinkMode.COPY
    index_hash: str = ""
    detailed_results: bool = False
    min_candidates: int = 100
    show_feature_relevance: bool = False

    def to_dict(self) -> dict:
        return {
            "index_name": self.index_name,
            "num_results": self.num_results,
            "search_mode": self.search_mode,
            "embed_dim": self.embed_dim,
            "embed_results": self.embed_results,
            "active_ltr_model": self.active_ltr_model,
            "ltr_models": self.ltr_models,
            "index_link_mode": self.index_link_mode,
            "index_hash": self.index_hash,
            "detailed_results": self.detailed_results,
            "min_candidates": self.min_candidates,
            "show_feature_relevance": self.show_feature_relevance,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Profile:
        return cls(
            index_name=data["index_name"],
            num_results=data.get("num_results", 10),
            search_mode=SearchMode(data.get("search_mode", "boolean")),
            embed_dim=data.get("embed_dim", 64),
            embed_results=data.get("embed_results", 100),
            active_ltr_model=data.get("active_ltr_model", ""),
            ltr_models=data.get("ltr_models", []),
            index_link_mode=IndexLinkMode(data.get("index_link_mode", "copy")),
            index_hash=data.get("index_hash", ""),
            detailed_results=data.get("detailed_results", False),
            min_candidates=data.get("min_candidates", 100),
            show_feature_relevance=data.get("show_feature_relevance", False),
        )


@dataclass
class Config:
    last_profile: str = ""
    profiles: dict[str, Profile] = field(default_factory=dict)


def _ensure_dirs() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    INDEXES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_config() -> Config:
    if not CONFIG_FILE.exists():
        return Config()
    with open(CONFIG_FILE, "rb") as f:
        data = tomllib.load(f)
    profiles = {}
    for name, pdata in data.get("profiles", {}).items():
        profiles[name] = Profile.from_dict(pdata)
    return Config(
        last_profile=data.get("last_profile", ""),
        profiles=profiles,
    )


def save_config(config: Config) -> None:
    _ensure_dirs()
    lines: list[str] = []
    lines.append(f'last_profile = "{config.last_profile}"')
    lines.append("")
    for name, profile in config.profiles.items():
        lines.append(f"[profiles.{name}]")
        lines.append(f'index_name = "{profile.index_name}"')
        lines.append(f"num_results = {profile.num_results}")
        lines.append(f'search_mode = "{profile.search_mode.value}"')
        lines.append(f"embed_dim = {profile.embed_dim}")
        lines.append(f"embed_results = {profile.embed_results}")
        lines.append(f'active_ltr_model = "{profile.active_ltr_model}"')
        models_str = ", ".join(f'"{m}"' for m in profile.ltr_models)
        lines.append(f"ltr_models = [{models_str}]")
        lines.append(f'index_link_mode = "{profile.index_link_mode}"')
        lines.append(f'index_hash = "{profile.index_hash}"')
        lines.append(f"detailed_results = {str(profile.detailed_results).lower()}")
        lines.append(f"min_candidates = {profile.min_candidates}")
        lines.append(f"show_feature_relevance = {str(profile.show_feature_relevance).lower()}")
        lines.append("")
    CONFIG_FILE.write_text("\n".join(lines))


def copy_index(source: Path, profile_name: str) -> str:
    """Copy an index directory into the private folder. Returns the index_name."""
    _ensure_dirs()
    dest = INDEXES_DIR / profile_name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(source, dest)
    return profile_name


def compute_index_hash(path: Path) -> str:
    """Compute a fast metadata-only hash over all files in *path*.

    For each regular file the hash input includes the relative path and the
    stat fields ``st_size``, ``st_mtime_ns``, ``st_ctime_ns`` and ``st_ino``.
    """
    entries: list[tuple[str, int, int, int, int]] = []
    for f in path.rglob("*"):
        if not f.is_file():
            continue
        st = f.stat()
        entries.append((
            str(f.relative_to(path)),
            st.st_size,
            st.st_mtime_ns,
            int(st.st_ctime * 10**9),
            st.st_ino,
        ))
    entries.sort(key=lambda e: e[0])
    h = hashlib.sha256()
    for rel, size, mtime_ns, ctime_ns, ino in entries:
        h.update(f"{rel}|{size}|{mtime_ns}|{ctime_ns}|{ino}\n".encode())
    return h.hexdigest()


def get_index_size_bytes(path: Path) -> int:
    """Return the total size in bytes of all files under *path*."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _make_symlink(source: Path, profile_name: str) -> None:
    _ensure_dirs()
    dest = INDEXES_DIR / profile_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        if dest.is_dir() and not dest.is_symlink():
            shutil.rmtree(dest)
        else:
            dest.unlink()
    dest.symlink_to(source)


def link_index_safe(source: Path, profile_name: str) -> str:
    """Create a symlink and return the SHA-256 metadata hash of *source*."""
    _make_symlink(source, profile_name)
    return compute_index_hash(source)


def link_index_unsafe(source: Path, profile_name: str) -> None:
    """Create a symlink without computing any hash."""
    _make_symlink(source, profile_name)


def copy_model(source: Path) -> str:
    """Copy a model file into the private folder. Returns the model filename."""
    _ensure_dirs()
    dest = MODELS_DIR / source.name
    shutil.copy2(source, dest)
    return source.name


def get_index_path(profile: Profile) -> Path:
    return INDEXES_DIR / profile.index_name


def get_model_path(model_name: str) -> Path:
    return MODELS_DIR / model_name


def has_embeddings(profile: Profile) -> bool:
    return (get_index_path(profile) / "embeddings.bin").exists()
