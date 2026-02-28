from __future__ import annotations

import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_DIR = Path.home() / ".search-engine"
CONFIG_FILE = CONFIG_DIR / "config.toml"
INDEXES_DIR = CONFIG_DIR / "indexes"
MODELS_DIR = CONFIG_DIR / "models"
HISTORY_FILE = CONFIG_DIR / "history"


@dataclass
class Profile:
    index_name: str
    num_results: int = 10
    search_mode: str = "boolean"
    embed_dim: int = 64
    embed_results: int = 100
    active_ltr_model: str = ""
    ltr_models: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "index_name": self.index_name,
            "num_results": self.num_results,
            "search_mode": self.search_mode,
            "embed_dim": self.embed_dim,
            "embed_results": self.embed_results,
            "active_ltr_model": self.active_ltr_model,
            "ltr_models": self.ltr_models,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Profile:
        return cls(
            index_name=data["index_name"],
            num_results=data.get("num_results", 10),
            search_mode=data.get("search_mode", "boolean"),
            embed_dim=data.get("embed_dim", 64),
            embed_results=data.get("embed_results", 100),
            active_ltr_model=data.get("active_ltr_model", ""),
            ltr_models=data.get("ltr_models", []),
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
        lines.append(f'search_mode = "{profile.search_mode}"')
        lines.append(f"embed_dim = {profile.embed_dim}")
        lines.append(f"embed_results = {profile.embed_results}")
        lines.append(f'active_ltr_model = "{profile.active_ltr_model}"')
        models_str = ", ".join(f'"{m}"' for m in profile.ltr_models)
        lines.append(f"ltr_models = [{models_str}]")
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
