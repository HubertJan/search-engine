from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

from prompt_toolkit import print_formatted_text, prompt
from prompt_toolkit.completion import PathCompleter
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.shortcuts import choice
from prompt_toolkit.validation import Validator

from search_engine.config import (
    INDEXES_DIR,
    Config,
    Profile,
    copy_index,
    copy_model,
    get_index_path,
    has_embeddings,
    load_config,
    save_config,
)
from search_engine.ltr import DocumentFeatures
from search_engine.repl import SearchRepl
from search_engine.search_engine import SearchEngine


def _print(html_str: str) -> None:
    print_formatted_text(HTML(html_str))


# ---------------------------------------------------------------------------
# Setup wizard
# ---------------------------------------------------------------------------

def _ask_profile_name(config: Config) -> str:
    existing = set(config.profiles.keys())
    validator = Validator.from_callable(
        lambda t: bool(t.strip()) and t.strip() not in existing,
        error_message="Name must be non-empty and unique",
    )
    return prompt(
        HTML("<b>Profile name: </b>"),
        validator=validator,
        validate_while_typing=False,
    ).strip()


def _ask_index(profile_name: str) -> tuple[str, Path | None]:
    """Ask user for an inverted index.

    Returns (index_name, temp_build_dir_or_None).
    If the user builds from TSV, temp_build_dir is the path that was built
    and already copied into the private folder.
    """
    source_type = choice(
        message=HTML("<b>How would you like to provide the inverted index?</b>"),
        options=[
            ("existing", "Select an existing index directory"),
            ("build", "Build from a TSV file"),
        ],
        default="existing",
    )

    if source_type == "existing":
        while True:
            path_str = prompt(
                HTML("<b>Path to index directory: </b>"),
                completer=PathCompleter(expanduser=True),
            ).strip()
            index_path = Path(path_str).expanduser().resolve()
            if index_path.is_dir():
                break
            _print(f"<ansired>Not a directory: {index_path}</ansired>")

        copy_to_private = choice(
            message=HTML(
                f"<b>Copy index to private folder</b> (~/.search-engine/indexes/{profile_name})?"
            ),
            options=[("yes", "Yes (copy)"), ("no", "No (symlink)")],
            default="yes",
        )
        if copy_to_private == "yes":
            _print("<ansiyellow>Copying index...</ansiyellow>")
            copy_index(index_path, profile_name)
        else:
            dest = INDEXES_DIR / profile_name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                shutil.rmtree(dest)
            dest.symlink_to(index_path)
        return profile_name, None

    # Build from TSV
    while True:
        tsv_str = prompt(
            HTML("<b>Path to TSV file: </b>"),
            completer=PathCompleter(expanduser=True),
        ).strip()
        tsv_path = Path(tsv_str).expanduser().resolve()
        if tsv_path.is_file():
            break
        _print(f"<ansired>Not a file: {tsv_path}</ansired>")

    default_out = f"indexes/{tsv_path.stem}_index"
    out_str = prompt(
        HTML(f"<b>Output directory for index</b> [{default_out}]: "),
    ).strip() or default_out
    out_path = Path(out_str).expanduser().resolve()

    use_tiers = choice(
        message=HTML("<b>Create multiple tiers for the index?</b>"),
        options=[("no", "No"), ("yes", "Yes")],
        default="no",
    ) == "yes"

    percentiles: list[float] = []
    if use_tiers:
        pct_str = prompt(
            HTML("<b>Tier percentiles</b> (comma-separated, e.g. 0.75,0.95) [0.75,0.95]: "),
        ).strip() or "0.75,0.95"
        percentiles = [float(p.strip()) for p in pct_str.split(",") if p.strip()]

    _print("<ansiyellow>Building index (this may take a while)...</ansiyellow>")
    engine = SearchEngine(doc_features=DocumentFeatures)
    build_result = engine.build_index(
        tsv_path=tsv_path,
        out_path=out_path,
        tier_percentiles=percentiles,
    )
    _print(
        f"<ansigreen>Index built with "
        f"{len(build_result.tier_doc_counts)} tier(s)</ansigreen>"
    )

    _print("<ansiyellow>Copying built index to private folder...</ansiyellow>")
    copy_index(out_path, profile_name)
    return profile_name, out_path


def _ask_ltr_models() -> tuple[list[str], str]:
    """Ask user about LTR models. Returns (ltr_models, active_ltr_model)."""
    enable_ltr = choice(
        message=HTML("<b>Enable Learning-to-Rank (LTR) model?</b>"),
        options=[("no", "No"), ("yes", "Yes")],
        default="no",
    )

    if enable_ltr != "yes":
        return [], ""

    models: list[str] = []
    while True:
        path_str = prompt(
            HTML("<b>Path to LTR model (.pth): </b>"),
            completer=PathCompleter(expanduser=True),
        ).strip()
        model_path = Path(path_str).expanduser().resolve()
        if not model_path.exists():
            _print(f"<ansired>File not found: {model_path}</ansired>")
            continue

        model_name = copy_model(model_path)
        if model_name not in models:
            models.append(model_name)
        _print(f"<ansigreen>Added: {model_name}</ansigreen>")

        add_more = choice(
            message=HTML("<b>Add another LTR model?</b>"),
            options=[("no", "No"), ("yes", "Yes")],
            default="no",
        )
        if add_more != "yes":
            break

    if len(models) == 1:
        active = models[0]
    else:
        active = choice(
            message=HTML("<b>Which model should be active?</b>"),
            options=[(m, m) for m in models],
            default=models[0],
        )

    return models, active


def _ask_defaults(profile: Profile) -> Profile:
    """Let the user review and optionally change default settings."""
    _print("")
    _print("<b>Default settings</b> (press Enter to accept):")
    _print("")

    val = prompt(
        HTML(f"  <b>num_results</b> [{profile.num_results}]: "),
    ).strip()
    if val:
        profile.num_results = int(val)

    mode = prompt(
        HTML(f"  <b>search_mode</b> (boolean/embedding) [{profile.search_mode}]: "),
    ).strip()
    if mode in ("boolean", "embedding"):
        profile.search_mode = mode

    if profile.search_mode == "embedding" and not has_embeddings(profile):
        _print(
            "<ansiyellow>No embeddings.bin found in index. "
            "You need to provide an embeddings file.</ansiyellow>"
        )
        while True:
            emb_str = prompt(
                HTML("<b>Path to embeddings.bin: </b>"),
                completer=PathCompleter(expanduser=True),
            ).strip()
            emb_path = Path(emb_str).expanduser().resolve()
            if emb_path.is_file():
                break
            _print(f"<ansired>File not found: {emb_path}</ansired>")

        dest = get_index_path(profile) / "embeddings.bin"
        shutil.copy2(emb_path, dest)
        _print("<ansigreen>Embeddings copied.</ansigreen>")

        dim_str = prompt(
            HTML(f"  <b>embed_dim</b> [{profile.embed_dim}]: "),
        ).strip()
        if dim_str:
            profile.embed_dim = int(dim_str)
    else:
        val = prompt(
            HTML(f"  <b>embed_dim</b> [{profile.embed_dim}]: "),
        ).strip()
        if val:
            profile.embed_dim = int(val)

    val = prompt(
        HTML(f"  <b>embed_results</b> [{profile.embed_results}]: "),
    ).strip()
    if val:
        profile.embed_results = int(val)

    _print("")
    return profile


def run_setup_wizard(config: Config) -> str:
    """Run the full setup wizard. Returns the new profile name."""
    _print("<b>--- New Profile Setup ---</b>")
    _print("")

    name = _ask_profile_name(config)
    index_name, _ = _ask_index(name)

    ltr_models, active_ltr = _ask_ltr_models()

    profile = Profile(
        index_name=index_name,
        ltr_models=ltr_models,
        active_ltr_model=active_ltr,
    )
    config.profiles[name] = profile

    profile = _ask_defaults(profile)

    config.last_profile = name
    save_config(config)
    _print(f"<ansigreen>Profile '{name}' created and saved.</ansigreen>")
    return name


# ---------------------------------------------------------------------------
# Profile selection
# ---------------------------------------------------------------------------

def select_profile(config: Config) -> str | None:
    """Let the user pick an existing profile or create a new one.

    Returns the profile name, or None if a new profile should be created.
    """
    options: list[tuple[str | None, str]] = []
    last = config.last_profile
    if last and last in config.profiles:
        options.append((last, f"{last} (last used)"))
    for name in sorted(config.profiles):
        if name != last:
            options.append((name, name))
    options.append(("__new__", "Create new profile"))

    result = choice(
        message=HTML("<b>Choose a profile to load:</b>"),
        options=options,
        default=last if last in config.profiles else "__new__",
    )

    return None if result == "__new__" else result


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def app() -> None:
    config = load_config()

    if not config.profiles:
        profile_name = run_setup_wizard(config)
    else:
        selected = select_profile(config)
        if selected is None:
            profile_name = run_setup_wizard(config)
        else:
            profile_name = selected
            config.last_profile = profile_name
            save_config(config)

    def on_profile_new():
        new_name = run_setup_wizard(config)
        _run_repl(config, new_name)

    def on_profile_switch():
        selected = select_profile(config)
        if selected is None:
            new_name = run_setup_wizard(config)
            _run_repl(config, new_name)
        else:
            config.last_profile = selected
            save_config(config)
            _run_repl(config, selected)

    _run_repl(config, profile_name, on_profile_new, on_profile_switch)


def _run_repl(
    config: Config,
    profile_name: str,
    on_profile_new: Callable[[], None] | None = None,
    on_profile_switch: Callable[[], None] | None = None,
) -> None:
    def _new():
        new_name = run_setup_wizard(config)
        _run_repl(config, new_name)

    def _switch():
        selected = select_profile(config)
        if selected is None:
            _new()
        else:
            config.last_profile = selected
            save_config(config)
            _run_repl(config, selected)

    repl = SearchRepl(
        config=config,
        profile_name=profile_name,
        on_profile_new=on_profile_new or _new,
        on_profile_switch=on_profile_switch or _switch,
    )
    repl.run()


if __name__ == "__main__":
    app()
