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
    Config,
    IndexLinkMode,
    Profile,
    SearchMode,
    compute_index_hash,
    copy_index,
    copy_model,
    get_index_path,
    get_index_size_bytes,
    has_embeddings,
    link_index_safe,
    link_index_unsafe,
    load_config,
    save_config,
)
from search_engine.repl import SearchRepl
from search_engine.search_engine import build_index as _build_index


class SetupCancelled(Exception):
    """User pressed Ctrl+C at the first step of the setup wizard."""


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


_FIVE_GB = 5 * 1024 * 1024 * 1024


def _format_size(size: int) -> str:
    n = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _ask_index(profile_name: str) -> tuple[str, Path | None, IndexLinkMode, str]:
    """Ask user for an inverted index.

    Returns ``(index_name, temp_build_dir | None, link_mode, index_hash)``.
    *index_hash* is non-empty only for :attr:`IndexLinkMode.SAFE_LINK`.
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

        while True:
            load_mode = IndexLinkMode(choice(
                message=HTML("<b>How should the index be loaded?</b>"),
                options=[
                    (IndexLinkMode.SAFE_LINK, "Safe symlink (hash-verified)"),
                    (IndexLinkMode.UNSAFE_LINK, "Unsafe symlink (no verification)"),
                    (IndexLinkMode.COPY, "Copy locally"),
                ],
                default=IndexLinkMode.SAFE_LINK,
            ))

            if load_mode is IndexLinkMode.COPY:
                size = get_index_size_bytes(index_path)
                if size > _FIVE_GB:
                    _print(
                        f"<ansiyellow>Warning: index is {_format_size(size)}, "
                        f"which exceeds 5 GB.</ansiyellow>"
                    )
                    confirm = choice(
                        message=HTML("<b>Copy anyway?</b>"),
                        options=[("yes", "Yes"), ("no", "No")],
                        default="no",
                    )
                    if confirm != "yes":
                        continue
                _print("<ansiyellow>Copying index...</ansiyellow>")
                copy_index(index_path, profile_name)
                return profile_name, None, IndexLinkMode.COPY, ""

            if load_mode is IndexLinkMode.SAFE_LINK:
                _print("<ansiyellow>Computing index hash...</ansiyellow>")
                index_hash = link_index_safe(index_path, profile_name)
                _print(f"<ansigreen>Hash: {index_hash[:16]}...</ansigreen>")
                return profile_name, None, IndexLinkMode.SAFE_LINK, index_hash

            link_index_unsafe(index_path, profile_name)
            return profile_name, None, IndexLinkMode.UNSAFE_LINK, ""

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
    build_result = _build_index(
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
    return profile_name, out_path, IndexLinkMode.COPY, ""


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
        HTML(f"  <b>search_mode</b> (boolean/embedding/hybrid) [{profile.search_mode}]: "),
    ).strip()
    if mode in ("boolean", "embedding", "hybrid"):
        profile.search_mode = SearchMode(mode)

    if profile.search_mode in (SearchMode.EMBEDDING, SearchMode.HYBRID) and not has_embeddings(profile):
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
    """Run the full setup wizard. Returns the new profile name.

    Ctrl+C (KeyboardInterrupt) goes back one step.
    Ctrl+D (EOFError) propagates to exit the session.
    Pressing Ctrl+C at the first step raises SetupCancelled.
    """
    _print("<b>--- New Profile Setup ---</b>")
    _print("")

    step = 0
    name: str = ""
    index_result: tuple[str, Path | None, IndexLinkMode, str] | None = None
    ltr_result: tuple[list[str], str] = ([], "")

    while step < 4:
        try:
            if step == 0:
                name = _ask_profile_name(config)
            elif step == 1:
                index_result = _ask_index(name)
            elif step == 2:
                ltr_result = _ask_ltr_models()
            elif step == 3:
                assert index_result is not None
                index_name, _, link_mode, index_hash = index_result
                ltr_models, active_ltr = ltr_result
                profile = Profile(
                    index_name=index_name,
                    ltr_models=ltr_models,
                    active_ltr_model=active_ltr,
                    index_link_mode=link_mode,
                    index_hash=index_hash,
                )
                config.profiles[name] = profile
                profile = _ask_defaults(profile)
                config.last_profile = name
                save_config(config)
                _print(f"<ansigreen>Profile '{name}' created and saved.</ansigreen>")
            step += 1
        except KeyboardInterrupt:
            _print("")
            if step == 0:
                raise SetupCancelled()
            _print("<ansiyellow>Going back...</ansiyellow>")
            _print("")
            step -= 1
        # EOFError propagates naturally to exit the session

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
# Index integrity check (safe-link mode)
# ---------------------------------------------------------------------------

def _check_index_integrity(config: Config, profile_name: str) -> bool:
    """Verify that a safe-linked index has not been modified since setup.

    Returns ``True`` if the REPL may proceed, ``False`` to abort.
    """
    profile = config.profiles[profile_name]
    if profile.index_link_mode is not IndexLinkMode.SAFE_LINK or not profile.index_hash:
        return True

    index_path = get_index_path(profile)
    if not index_path.exists():
        _print(f"<ansired>Index directory missing: {index_path}</ansired>")
        return False

    target = index_path.resolve()
    _print("<ansiyellow>Verifying index integrity...</ansiyellow>")
    current_hash = compute_index_hash(target)

    if current_hash == profile.index_hash:
        _print("<ansigreen>Index integrity OK.</ansigreen>")
        return True

    _print(
        f"<ansired>Index integrity check FAILED.\n"
        f"  Expected hash: {profile.index_hash[:16]}...\n"
        f"  Current hash:  {current_hash[:16]}...</ansired>"
    )
    proceed = choice(
        message=HTML("<b>The linked index has changed. Continue anyway?</b>"),
        options=[("yes", "Yes"), ("no", "No")],
        default="no",
    )
    return proceed == "yes"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def app() -> None:
    config = load_config()

    try:
        if not config.profiles:
            try:
                profile_name = run_setup_wizard(config)
            except SetupCancelled:
                _print("<ansiyellow>Setup cancelled. Exiting.</ansiyellow>")
                return
        else:
            try:
                selected = select_profile(config)
            except (EOFError, KeyboardInterrupt):
                _print("")
                return
            if selected is None:
                try:
                    profile_name = run_setup_wizard(config)
                except SetupCancelled:
                    # Fall back to profile selection
                    try:
                        selected = select_profile(config)
                    except (EOFError, KeyboardInterrupt):
                        _print("")
                        return
                    if selected is None:
                        _print("<ansiyellow>Setup cancelled. Exiting.</ansiyellow>")
                        return
                    profile_name = selected
                    config.last_profile = profile_name
                    save_config(config)
            else:
                profile_name = selected
                config.last_profile = profile_name
                save_config(config)
    except EOFError:
        _print("")
        return

    def on_profile_new():
        try:
            new_name = run_setup_wizard(config)
        except SetupCancelled:
            return
        except EOFError:
            _print("")
            return
        _run_repl(config, new_name)

    def on_profile_switch():
        try:
            selected = select_profile(config)
        except (EOFError, KeyboardInterrupt):
            _print("")
            return
        if selected is None:
            try:
                new_name = run_setup_wizard(config)
            except SetupCancelled:
                return
            except EOFError:
                _print("")
                return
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
    if not _check_index_integrity(config, profile_name):
        _print("<ansired>Aborting.</ansired>")
        return

    def _new():
        try:
            new_name = run_setup_wizard(config)
        except SetupCancelled:
            return
        except EOFError:
            _print("")
            return
        _run_repl(config, new_name)

    def _switch():
        try:
            selected = select_profile(config)
        except (EOFError, KeyboardInterrupt):
            _print("")
            return
        if selected is None:
            try:
                new_name = run_setup_wizard(config)
            except SetupCancelled:
                return
            except EOFError:
                _print("")
                return
            _run_repl(config, new_name)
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
