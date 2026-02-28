from __future__ import annotations

import time
from collections.abc import Callable
from html import escape
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import HTML, FormattedText
from prompt_toolkit.history import FileHistory

from search_engine.config import (
    HISTORY_FILE,
    Config,
    Profile,
    SearchMode,
    copy_model,
    get_index_path,
    get_model_path,
    has_embeddings,
    save_config,
)
from search_engine.embedder import Embedder
from search_engine.ltr import DocumentFeatures, FeatureExtractor, LTRModel
from search_engine.search_engine import (
    SearchResponse,
    load_embeddings,
    load_index,
    load_ltr_model,
    search,
)
from search_engine_core import InvertedIndex

HELP_TEXT = """\
<b>Available commands:</b>
  <ansicyan>:set num_results &lt;n&gt;</ansicyan>         Number of results to display
  <ansicyan>:set search_mode &lt;mode&gt;</ansicyan>      Search mode: boolean | embedding | hybrid
  <ansicyan>:set ltr_model &lt;name|off&gt;</ansicyan>    Active LTR model (or 'off' to disable; no value to list)
  <ansicyan>:set embed_dim &lt;n&gt;</ansicyan>           Embedding dimension (profile saved; reload to apply)
  <ansicyan>:set embed_results &lt;n&gt;</ansicyan>       Pre-ranking result count
  <ansicyan>:set min_candidates &lt;n&gt;</ansicyan>        Minimum candidate pool size for LTR re-ranking
  <ansicyan>:set detailed_results &lt;true|false&gt;</ansicyan>  Show retrieval source per result in hybrid mode
  <ansicyan>:set show_feature_relevance &lt;true|false&gt;</ansicyan>  Show top-3 LRP feature contributions per result (requires LTR model)
  <ansicyan>:add model &lt;path&gt;</ansicyan>             Add a new LTR model
  <ansicyan>:settings</ansicyan>                     Show current settings
  <ansicyan>:profile new</ansicyan>                  Create a new profile
  <ansicyan>:profile switch</ansicyan>               Switch to a different profile
  <ansicyan>:profile list</ansicyan>                 List all profiles
  <ansicyan>:help</ansicyan>                         Show this help
  <ansicyan>:quit</ansicyan>                         Exit the search engine
"""

COMMAND_WORDS = [
    ":set",
    ":add",
    ":settings",
    ":profile",
    ":help",
    ":quit",
    ":exit",
]

SET_OPTIONS = ["num_results", "search_mode", "ltr_model", "embed_dim", "embed_results", "min_candidates", "detailed_results", "show_feature_relevance"]
PROFILE_SUBCOMMANDS = ["new", "switch", "list"]


class CommandCompleter(Completer):
    """Context-aware completer for : commands."""

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if not text.startswith(":"):
            return

        parts = text.split()
        if len(parts) <= 1:
            word = parts[0] if parts else ":"
            for cmd in COMMAND_WORDS:
                if cmd.startswith(word):
                    yield Completion(cmd, start_position=-len(word))
        elif parts[0] == ":set" and len(parts) == 2:
            for opt in SET_OPTIONS:
                if opt.startswith(parts[1]):
                    yield Completion(opt, start_position=-len(parts[1]))
        elif parts[0] == ":profile" and len(parts) == 2:
            for sub in PROFILE_SUBCOMMANDS:
                if sub.startswith(parts[1]):
                    yield Completion(sub, start_position=-len(parts[1]))


class SearchRepl:
    def __init__(
        self,
        config: Config,
        profile_name: str,
        on_profile_new: Callable[[], None],
        on_profile_switch: Callable[[], None],
    ):
        self.config = config
        self.profile_name = profile_name
        self.on_profile_new = on_profile_new
        self.on_profile_switch = on_profile_switch

        self.inverted_index: InvertedIndex | None = None
        self.embedder: Embedder | None = None
        self.ltr_model: LTRModel | None = None
        self.ltr_device = None
        self.feature_extractor: FeatureExtractor = FeatureExtractor(
            doc_features=list(DocumentFeatures)
        )
        self._last_actual_mode: str | None = None

    @property
    def profile(self) -> Profile:
        return self.config.profiles[self.profile_name]

    def _load_resources(self) -> None:
        profile = self.profile
        index_path = get_index_path(profile)

        self._print(f"Loading index from <ansiyellow>{escape(str(index_path))}</ansiyellow> ...")
        self.inverted_index = load_index(index_path)
        self._print(
            f"Total documents: <ansigreen>{self.inverted_index.num_documents}</ansigreen>"
        )

        if has_embeddings(profile):
            self._print("Loading embeddings...")
            self.embedder = load_embeddings(index_path, profile.embed_dim)
            self.feature_extractor.embedder = self.embedder
        else:
            self.embedder = None
            self._print(
                "<ansiyellow>Warning: embeddings.bin not found, "
                "embedding search not available</ansiyellow>"
            )

        self.ltr_model = None
        self.ltr_device = None
        if profile.active_ltr_model:
            model_path = get_model_path(profile.active_ltr_model)
            if model_path.exists():
                self.ltr_model, self.ltr_device = load_ltr_model(
                    model_path, DocumentFeatures
                )
                self._print(
                    f"Loaded LTR model: <ansigreen>{escape(profile.active_ltr_model)}</ansigreen>"
                    f" (device: {self.ltr_device})"
                )
            else:
                self._print(
                    f"<ansiyellow>Warning: LTR model {escape(profile.active_ltr_model)}"
                    f" not found, LTR disabled</ansiyellow>"
                )

    def _print(self, html_str: str) -> None:
        from prompt_toolkit import print_formatted_text

        print_formatted_text(HTML(html_str))

    def _toolbar(self) -> HTML:
        profile = self.profile
        mode = profile.search_mode
        n = profile.num_results
        ltr = profile.active_ltr_model or "off"
        parts = (
            f" <b>{escape(self.profile_name)}</b>"
            f" | mode: <b>{escape(mode)}</b>"
            f" | results: <b>{n}</b>"
            f" | ltr: <b>{escape(ltr)}</b>"
        )
        if self._last_actual_mode is not None:
            parts += f" | prev: <b>{escape(self._last_actual_mode)}</b>"
        return HTML(parts)

    def _prompt_message(self) -> FormattedText:
        return FormattedText([
            ("class:profile", f"[{self.profile_name}]"),
            ("class:prompt", " search> "),
        ])

    def run(self) -> None:
        self._load_resources()
        self._print("")

        session: PromptSession = PromptSession(
            history=FileHistory(str(HISTORY_FILE)),
            completer=CommandCompleter(),
            complete_while_typing=False,
            bottom_toolbar=self._toolbar,
            style=_repl_style(),
        )

        while True:
            try:
                text = session.prompt(self._prompt_message()).strip()
            except KeyboardInterrupt:
                continue
            except EOFError:
                break

            if not text:
                continue

            if text.startswith(":"):
                action = self._handle_command(text)
                if action == "quit":
                    break
                elif action == "profile_new":
                    self.on_profile_new()
                    return
                elif action == "profile_switch":
                    self.on_profile_switch()
                    return
                continue

            self._do_search(text)

    def _do_search(self, query: str) -> None:
        assert self.inverted_index is not None, "Index not loaded"
        profile = self.profile

        if profile.search_mode == SearchMode.EMBEDDING and self.embedder is None:
            self._print(
                "<ansired>Embedding search not available: no embeddings loaded. "
                "Switch to boolean mode with :set search_mode boolean</ansired>"
            )
            return

        if profile.search_mode == SearchMode.HYBRID and (
            self.embedder is None or self.ltr_model is None
        ):
            missing = []
            if self.embedder is None:
                missing.append("embeddings")
            if self.ltr_model is None:
                missing.append("LTR model")
            self._print(
                f"<ansiyellow>Hybrid mode: {' and '.join(missing)} not loaded, "
                f"falling back to boolean search</ansiyellow>"
            )

        try:
            start = time.perf_counter()
            response: SearchResponse = search(
                query,
                self.inverted_index,
                search_mode=profile.search_mode,
                num_results=profile.num_results,
                embedder=self.embedder,
                pre_ranking_results=profile.embed_results,
                ltr_model=self.ltr_model,
                ltr_device=self.ltr_device,
                feature_extractor=self.feature_extractor if self.ltr_model else None,
                detailed_results=profile.detailed_results,
                min_candidates=profile.min_candidates,
                show_feature_relevance=profile.show_feature_relevance and self.ltr_model is not None,
            )
            elapsed = time.perf_counter() - start
        except Exception as e:
            self._print(f"<ansired>Error: {escape(str(e))}</ansired>")
            return

        self._last_actual_mode = response.actual_mode
        results = response.results

        if not results:
            self._print("<ansired>No documents found.</ansired>")
            return

        count = len(results)
        self._print(
            f"<ansiyellow>Found {count} document{'s' if count != 1 else ''} "
            f"in {elapsed:.6f} seconds:</ansiyellow>"
        )
        self._print("")
        for i, r in enumerate(results, 1):
            self._print(
                f"  <ansigreen>[{i}]</ansigreen> <b>{escape(r.doc_id)}</b>"
            )
            title = escape(r.title).replace("[bold yellow]", "<ansiyellow>").replace("[/bold yellow]", "</ansiyellow>")
            snippet = escape(r.snippet).replace("[bold yellow]", "<ansiyellow>").replace("[/bold yellow]", "</ansiyellow>")
            self._print(f"      Title:   {title}")
            self._print(f"      URL:     <ansiblue>{escape(r.url)}</ansiblue>")
            self._print(f"      Snippet: {snippet}")
            if profile.detailed_results and response.actual_mode == SearchMode.HYBRID and r.source is not None:
                self._print(f"      Source:  {r.source}")
            if r.top_features:
                parts = ", ".join(
                    f"{name} ({pct:.1f}%)" for name, pct in r.top_features
                )
                self._print(f"      Top features: {parts}")
            self._print("")

    def _handle_command(self, text: str) -> str | None:
        parts = text.split(maxsplit=2)
        cmd = parts[0]

        if cmd in (":quit", ":exit"):
            return "quit"
        elif cmd == ":help":
            self._print(HELP_TEXT)
        elif cmd == ":settings":
            self._show_settings()
        elif cmd == ":set":
            self._handle_set(parts[1:])
        elif cmd == ":add":
            self._handle_add(parts[1:])
        elif cmd == ":profile":
            return self._handle_profile(parts[1:])
        else:
            self._print(f"<ansired>Unknown command: {escape(cmd)}</ansired>")
            self._print("Type <ansicyan>:help</ansicyan> for available commands.")
        return None

    def _show_settings(self) -> None:
        p = self.profile
        ltr_status = escape(p.active_ltr_model) if p.active_ltr_model else "off"
        ltr_loaded = " (loaded)" if self.ltr_model is not None else " (not loaded)"
        self._print("<b>Current settings:</b>")
        self._print(f"  Profile:        <ansigreen>{escape(self.profile_name)}</ansigreen>")
        self._print(f"  Index:          {escape(p.index_name)}")
        self._print(f"  num_results:    {p.num_results}")
        self._print(f"  search_mode:    {p.search_mode}")
        self._print(f"  embed_dim:      {p.embed_dim}")
        self._print(f"  embed_results:  {p.embed_results}")
        self._print(f"  active LTR:     {ltr_status}{ltr_loaded if p.active_ltr_model else ''}")
        if p.ltr_models:
            self._print(f"  LTR models:     {', '.join(escape(m) for m in p.ltr_models)}")
        emb_state = "loaded" if self.embedder is not None else "not loaded"
        self._print(f"  Embeddings:     {emb_state}")
        self._print(f"  min_candidates: {p.min_candidates}")
        self._print(f"  detailed_results: {p.detailed_results}")
        self._print(f"  show_feature_relevance: {p.show_feature_relevance}")

    def _list_ltr_models(self) -> None:
        profile = self.profile
        models = profile.ltr_models
        if not models:
            self._print("<ansiyellow>No LTR models registered. Use <ansicyan>:add model &lt;path&gt;</ansicyan> to add one.</ansiyellow>")
            return
        self._print("<b>Available LTR models:</b>")
        for name in models:
            active_marker = " <ansigreen>(active)</ansigreen>" if name == profile.active_ltr_model else ""
            self._print(f"  - {escape(name)}{active_marker}")

    def _handle_set(self, args: list[str]) -> None:
        if len(args) == 1 and args[0] == "ltr_model":
            self._list_ltr_models()
            return
        if len(args) < 2:
            self._print("<ansired>Usage: :set &lt;option&gt; &lt;value&gt;</ansired>")
            return

        key, value = args[0], args[1]
        profile = self.profile

        if key == "num_results":
            try:
                n = int(value)
                if n < 1:
                    raise ValueError
            except ValueError:
                self._print("<ansired>num_results must be a positive integer</ansired>")
                return
            profile.num_results = n
            self._print(f"num_results set to <ansigreen>{n}</ansigreen>")

        elif key == "search_mode":
            try:
                mode = SearchMode(value)
            except ValueError:
                self._print("<ansired>search_mode must be 'boolean', 'embedding', or 'hybrid'</ansired>")
                return
            if mode == SearchMode.EMBEDDING and self.embedder is None:
                self._print(
                    "<ansired>Cannot switch to embedding mode: "
                    "no embeddings loaded for this index</ansired>"
                )
                return
            profile.search_mode = mode
            self._print(f"search_mode set to <ansigreen>{value}</ansigreen>")

        elif key == "ltr_model":
            if value == "off":
                profile.active_ltr_model = ""
                self.ltr_model = None
                self.ltr_device = None
                self._print("LTR model <ansigreen>disabled</ansigreen>")
            elif value in profile.ltr_models:
                model_path = get_model_path(value)
                if not model_path.exists():
                    self._print(f"<ansired>Model file not found: {escape(value)}</ansired>")
                    return
                self.ltr_model, self.ltr_device = load_ltr_model(
                    model_path, DocumentFeatures
                )
                profile.active_ltr_model = value
                self._print(f"LTR model set to <ansigreen>{escape(value)}</ansigreen>")
            else:
                available = ", ".join(escape(m) for m in profile.ltr_models) or "none"
                self._print(
                    f"<ansired>Unknown model '{escape(value)}'. "
                    f"Available: {available}</ansired>"
                )
                return

        elif key == "embed_dim":
            try:
                n = int(value)
                if n < 1:
                    raise ValueError
            except ValueError:
                self._print("<ansired>embed_dim must be a positive integer</ansired>")
                return
            profile.embed_dim = n
            self._print(f"embed_dim set to <ansigreen>{n}</ansigreen>")
            self._print(
                "<ansiyellow>Embeddings will be reloaded with the new dimension "
                "next time this profile is opened</ansiyellow>"
            )

        elif key == "embed_results":
            try:
                n = int(value)
                if n < 1:
                    raise ValueError
            except ValueError:
                self._print("<ansired>embed_results must be a positive integer</ansired>")
                return
            profile.embed_results = n
            self._print(f"embed_results set to <ansigreen>{n}</ansigreen>")

        elif key == "min_candidates":
            try:
                n = int(value)
                if n < 1:
                    raise ValueError
            except ValueError:
                self._print("<ansired>min_candidates must be a positive integer</ansired>")
                return
            profile.min_candidates = n
            self._print(f"min_candidates set to <ansigreen>{n}</ansigreen>")

        elif key == "detailed_results":
            if value in ("true", "on", "1"):
                profile.detailed_results = True
                self._print("detailed_results set to <ansigreen>true</ansigreen>")
            elif value in ("false", "off", "0"):
                profile.detailed_results = False
                self._print("detailed_results set to <ansigreen>false</ansigreen>")
            else:
                self._print("<ansired>detailed_results must be 'true' or 'false'</ansired>")
                return

        elif key == "show_feature_relevance":
            if value in ("true", "on", "1"):
                profile.show_feature_relevance = True
                self._print("show_feature_relevance set to <ansigreen>true</ansigreen>")
            elif value in ("false", "off", "0"):
                profile.show_feature_relevance = False
                self._print("show_feature_relevance set to <ansigreen>false</ansigreen>")
            else:
                self._print("<ansired>show_feature_relevance must be 'true' or 'false'</ansired>")
                return

        else:
            self._print(
                f"<ansired>Unknown setting '{escape(key)}'.</ansired> "
                f"Options: {', '.join(SET_OPTIONS)}"
            )
            return

        save_config(self.config)

    def _handle_add(self, args: list[str]) -> None:
        if len(args) < 2 or args[0] != "model":
            self._print("<ansired>Usage: :add model &lt;path&gt;</ansired>")
            return

        model_path = Path(args[1]).expanduser()
        if not model_path.exists():
            self._print(f"<ansired>File not found: {escape(str(model_path))}</ansired>")
            return

        model_name = copy_model(model_path)
        profile = self.profile
        if model_name not in profile.ltr_models:
            profile.ltr_models.append(model_name)
        save_config(self.config)
        self._print(
            f"Model <ansigreen>{escape(model_name)}</ansigreen> added. "
            f"Use <ansicyan>:set ltr_model {escape(model_name)}</ansicyan> to activate it."
        )

    def _handle_profile(self, args: list[str]) -> str | None:
        if not args:
            self._print("<ansired>Usage: :profile &lt;new|switch|list&gt;</ansired>")
            return None

        sub = args[0]
        if sub == "new":
            return "profile_new"
        elif sub == "switch":
            return "profile_switch"
        elif sub == "list":
            self._print("<b>Profiles:</b>")
            for name in self.config.profiles:
                marker = " (active)" if name == self.profile_name else ""
                self._print(f"  - {escape(name)}{marker}")
        else:
            self._print(f"<ansired>Unknown subcommand: {escape(sub)}</ansired>")
        return None


def _repl_style():
    from prompt_toolkit.styles import Style

    return Style.from_dict(
        {
            "profile": "bold ansicyan",
            "prompt": "bold",
            "bottom-toolbar": "bg:#333333 #aaaaaa",
        }
    )
