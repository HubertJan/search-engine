import time
from pathlib import Path
from typing import Optional, TextIO

import typer
from rich.console import Console
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from search_engine.ltr import DocumentFeatures
from search_engine.search_engine import SearchEngine

try:
    import readline  # noqa: F401 — ensures readline is active
except ImportError:
    pass
import re
from getpass import getpass

from rich.text import TextType

# Matches any ANSI/VT escape sequence
_ANSI_ESCAPE_RE = re.compile(r"(\x1b\[[0-9;]*[mGKHF]|\x1b\][^\x07]*\x07|\x1b.)")


def _wrap_ansi_for_readline(s: str) -> str:
    """Wrap ANSI escape sequences with readline non-printing markers."""

    def replacer(m):
        return f"\x01{m.group(0)}\x02"

    return _ANSI_ESCAPE_RE.sub(replacer, s)


class ConsoleWithInputBackspaceFixed(Console):
    def input(
        self,
        prompt: TextType = "",
        *,
        markup: bool = True,
        emoji: bool = True,
        password: bool = False,
        stream: Optional[TextIO] = None,
    ) -> str:
        prompt_str = ""
        if prompt:
            with self.capture() as capture:
                self.print(prompt, markup=markup, emoji=emoji, end="")
            # Wrap escape sequences so readline counts width correctly
            prompt_str = _wrap_ansi_for_readline(capture.get())
        if self.legacy_windows:
            self.file.write(capture.get())  # write raw ANSI on windows, no readline
            prompt_str = ""
        if password:
            return getpass(prompt_str, stream=stream)
        if stream:
            self.file.write(prompt_str)
            return stream.readline()
        return input(prompt_str)


app = typer.Typer()
console = ConsoleWithInputBackspaceFixed()

MODEL_PATH = Path(__file__).parent / "ltr" / "ranking_model_pairwise_human.pth"


@app.command()
def search(
    index_path: Optional[str] = typer.Argument(
        None, help="Path to index directory or text file to index"
    ),
    num_results: Optional[int] = typer.Option(
        None, "--results", "-n", help="Number of results to display"
    ),
    embed_results: int = typer.Option(
        100,
        "--embed-results",
        help="Number of results from embedding search (before reranking)",
    ),
    embed_dim: int = typer.Option(64, "--embed-dim", help="Embedding dimension"),
):
    if index_path is None:
        index_path_str = Prompt.ask(
            "[bold cyan]Enter path to index directory or text file[/bold cyan]",
            default="indexes/small_index",
        )
    else:
        index_path_str = index_path

    index_path_obj = Path(index_path_str).expanduser()

    if not index_path_obj.exists():
        console.print(f"[red]Error: Path {index_path_obj} does not exist[/red]")
        raise typer.Exit(1)

    engine = SearchEngine(
        pre_ranking_results=embed_results,
        embed_dim=embed_dim,
        doc_features=DocumentFeatures,
    )

    # Handle text file vs index directory
    if index_path_obj.is_file():
        console.print("[yellow]Text file detected. Building index...[/yellow]")
        output_dir = Prompt.ask(
            "[bold cyan]Enter output directory for the index[/bold cyan]",
            default=f"indexes/{index_path_obj.stem}_index",
        )
        output_path = Path(output_dir).expanduser()

        use_tiers = Confirm.ask(
            "[bold cyan]Create multiple tiers for the index?[/bold cyan]", default=False
        )
        percentiles = []
        if use_tiers:
            percentiles_str = Prompt.ask(
                "[bold cyan]Enter percentiles (comma-separated, e.g. 0.75,0.95)[/bold cyan]",
                default="0.75,0.95",
            )
            percentiles = [
                float(p.strip()) for p in percentiles_str.split(",") if p.strip()
            ]

        console.print("[yellow]Building index...[/yellow]")
        build_result = engine.build_index(
            tsv_path=index_path_obj,
            out_path=output_path,
            tier_percentiles=percentiles,
        )
        console.print(
            f"[green]Index built successfully with {len(build_result.tier_doc_counts)} tier(s)[/green]"
        )
        final_index_dir = output_path
    else:
        final_index_dir = index_path_obj

    if not final_index_dir.exists():
        console.print(
            f"[red]Error: Index directory {final_index_dir} does not exist[/red]"
        )
        raise typer.Exit(1)

    if num_results is None:
        num_results = IntPrompt.ask(
            "[bold cyan]Number of results to display[/bold cyan]", default=5
        )
    engine.num_results = num_results

    console.print(f"[yellow]Loading index from {final_index_dir}...[/yellow]")
    engine.load_index(final_index_dir)

    embeddings_path = final_index_dir / "embeddings.bin"
    semantic_search_available = MODEL_PATH.exists() and embeddings_path.exists()

    if semantic_search_available:
        engine.load_ranking_model(MODEL_PATH)
        console.print(f"[yellow]Using device: {engine.device}[/yellow]")
        console.print("[green]Loaded ranking model[/green]")
    else:
        if not MODEL_PATH.exists():
            console.print(
                f"[yellow]Warning: {MODEL_PATH} not found, semantic search not available[/yellow]"
            )
        if not embeddings_path.exists():
            console.print(
                "[yellow]Warning: embeddings.bin not found, semantic search not available[/yellow]"
            )

    console.print(
        f"[green]Total documents: {engine.inverted_index.num_documents}[/green]"
    )
    console.print()

    while True:
        text_query = Prompt.ask(
            "[bold cyan]Enter your search query[/bold cyan]",
            console=console,
        )

        try:
            start = time.perf_counter()
            results = engine.search(
                text_query, use_ranking_model=semantic_search_available
            )
            end = time.perf_counter()
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            continue

        if results:
            table = Table("Document ID", "Title", "URL", "Snippet")
            for result in results:
                table.add_row(result.doc_id, result.title, result.url, result.snippet)
            console.print(
                f"[yellow]Found {len(results)} document{'s' if len(results) != 1 else ''} in {end - start:.6f} seconds:[/yellow]"
            )
            console.print(table)
        else:
            console.print("[red]No documents found.[/red]")


if __name__ == "__main__":
    app()
