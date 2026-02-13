import sys
import time
from enum import Enum, auto
from pathlib import Path
from typing import Optional
import os
import psutil

import torch
import typer
from rich.console import Console
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from search_engine_core import Snippeter, build_tiered_index

from search_engine import search as search_engine
from search_engine.embedder import Embedder
from search_engine.inverted_index import InvertedIndex
from search_engine.ltr import FEATURE_NAMES, FeatureExtractor, LTRModel
from search_engine.query_parser import parse_query, collect_search_terms


class SearchMode(Enum):
    CLASSIC = auto()
    EMBEDDING = auto()


app = typer.Typer()
console = Console()


def detect_tiers(index_path: Path) -> list[str]:
    """Detect available tiers in an index directory."""
    tiers = []
    if not index_path.is_dir():
        return tiers

    for item in index_path.iterdir():
        if item.is_dir():
            # Check if this directory contains index files
            has_index_files = (
                (item / "documents.idx").exists()
                and (item / "tokens.idx").exists()
                and (item / "document_tokens.idx").exists()
            )
            if has_index_files:
                tiers.append(item.name)

    return sorted(tiers)


def select_tier(index_path: Path) -> Optional[str]:
    """Let user select a tier if multiple are available."""
    tiers = detect_tiers(index_path)

    if not tiers:
        console.print(f"[red]No valid tiers found in {index_path}[/red]")
        return None

    if len(tiers) == 1:
        console.print(f"[green]Using tier: {tiers[0]}[/green]")
        return tiers[0]

    console.print(f"[yellow]Found {len(tiers)} tiers:[/yellow]")
    for i, tier in enumerate(tiers, 1):
        console.print(f"  {i}. {tier}")

    while True:
        choice = IntPrompt.ask("[bold cyan]Select tier number[/bold cyan]", default=1)
        if 1 <= choice <= len(tiers):
            return tiers[choice - 1]
        console.print(f"[red]Please enter a number between 1 and {len(tiers)}[/red]")


@app.command()
def search(
    index_path: Optional[str] = typer.Argument(
        None, help="Path to index directory or text file to index"
    ),
    search_mode: Optional[str] = typer.Option(
        None, "--mode", "-m", help="Search mode: 'classic' or 'embedding'"
    ),
    num_results: Optional[int] = typer.Option(
        None, "--results", "-n", help="Number of results to display"
    ),
    embed_results: Optional[int] = typer.Option(
        None,
        "--embed-results",
        help="Number of results from embedding search (before reranking)",
    ),
    embed_dim: Optional[int] = typer.Option(
        None, "--embed-dim", help="Embedding dimension"
    ),
    tier: Optional[str] = typer.Option(
        None, "--tier", "-t", help="Tier to use if index has multiple tiers"
    ),
):
    """Interactive search engine CLI with customizable settings."""

    # Get index path
    if index_path is None:
        index_path_str = Prompt.ask(
            "[bold cyan]Enter path to index directory or text file[/bold cyan]",
            default="data/tiny_index",
        )
    else:
        index_path_str = index_path

    index_path_obj = Path(index_path_str).expanduser()

    # Check if path exists
    if not index_path_obj.exists():
        console.print(f"[red]Error: Path {index_path_obj} does not exist[/red]")
        raise typer.Exit(1)

    # Handle text file vs index directory
    if index_path_obj.is_file():
        # Build index from text file
        console.print("[yellow]Text file detected. Building index...[/yellow]")

        # Ask for output directory
        default_output_dir = str(index_path_obj.parent / f"{index_path_obj.stem}_index")
        output_dir = Prompt.ask(
            "[bold cyan]Enter output directory for the index[/bold cyan]",
            default=default_output_dir,
        )
        output_path = Path(output_dir).expanduser()

        # Ask about percentiles for tiering
        use_tiers = Confirm.ask(
            "[bold cyan]Create multiple tiers for the index?[/bold cyan]", default=False
        )

        percentiles = []
        if use_tiers:
            percentiles_str = Prompt.ask(
                "[bold cyan]Enter percentiles (comma-separated, e.g. 75,95)[/bold cyan]",
                default="75,95",
            )
            percentiles = [
                float(p.strip()) for p in percentiles_str.split(",") if p.strip()
            ]

        # Build the index
        console.print("[yellow]Building index...[/yellow]")
        result = build_tiered_index(
            filename=str(index_path_obj),
            index_dir=str(output_path),
            percentiles=percentiles,
            verbose=True,
        )

        console.print(
            f"[green]Index built successfully with {len(result.tier_paths)} tier(s)[/green]"
        )

        # Select tier from newly built index
        if tier is None:
            tier = select_tier(output_path)
            if tier is None:
                raise typer.Exit(1)

        final_index_dir = str(output_path / tier)
    else:
        # Handle tier selection for existing index
        if tier is None:
            tier = select_tier(index_path_obj)
            if tier is None:
                raise typer.Exit(1)

        final_index_dir = str(index_path_obj / tier)
    if not Path(final_index_dir).exists():
        console.print(
            f"[red]Error: Index directory {final_index_dir} does not exist[/red]"
        )
        raise typer.Exit(1)

    # Get search mode
    if search_mode is None:
        use_embedding = Confirm.ask(
            "[bold cyan]Use embedding search mode?[/bold cyan]", default=True
        )
        mode = SearchMode.EMBEDDING if use_embedding else SearchMode.CLASSIC
    else:
        mode_map = {
            "classic": SearchMode.CLASSIC,
            "embedding": SearchMode.EMBEDDING,
            "c": SearchMode.CLASSIC,
            "e": SearchMode.EMBEDDING,
        }
        mode = mode_map.get(search_mode.lower())
        if mode is None:
            console.print(f"[red]Invalid search mode: {search_mode}[/red]")
            console.print("[red]Use 'classic' or 'embedding'[/red]")
            raise typer.Exit(1)

    # Get number of results to display
    if num_results is None:
        num_results = IntPrompt.ask(
            "[bold cyan]Number of results to display[/bold cyan]", default=5
        )

    # Get embedding-specific parameters
    if mode == SearchMode.EMBEDDING:
        if embed_results is None:
            embed_results = IntPrompt.ask(
                "[bold cyan]Number of results from embedding search (before reranking)[/bold cyan]",
                default=100,
            )

        if embed_dim is None:
            embed_dim = IntPrompt.ask(
                "[bold cyan]Embedding dimension[/bold cyan]", default=64
            )
    else:
        # Set defaults for classic mode (not used but needed for type safety)
        if embed_results is None:
            embed_results = 100
        if embed_dim is None:
            embed_dim = 64

    # Load the index
    console.print(f"[yellow]Loading index from {final_index_dir}...[/yellow]")
    inverted_index = InvertedIndex.from_directory(final_index_dir)
    index_size = sys.getsizeof(inverted_index.tokens)

    # Setup embedding mode if selected
    embedder = None
    feature_extractor = None
    ranking_model = None
    device = None

    if mode == SearchMode.EMBEDDING:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        console.print(f"[yellow]Using device: {device}[/yellow]")

        embedder = Embedder(index_path=final_index_dir, embed_dim=embed_dim)
        embedder.load_embeddings_to_memory()

        feature_extractor = FeatureExtractor()

        ranking_model = LTRModel(len(FEATURE_NAMES)).to(device)
        model_path = Path("ranking_model.pth")

        if model_path.exists():
            ranking_model.load_state_dict(torch.load(model_path, map_location=device))
            ranking_model.eval()
            console.print("[green]Loaded ranking model[/green]")
        else:
            console.print(
                "[yellow]Warning: ranking_model.pth not found, using untrained model[/yellow]"
            )

        index_size += sys.getsizeof(embedder._index_embeddings)
        index_size += sys.getsizeof(ranking_model)

    console.print(
        f"[green]Successfully loaded index of size {(index_size / 1000**2):.2f} MB[/green]"
    )
    console.print(f"[green]Search mode: {mode.name}[/green]")
    console.print(f"[green]Total documents: {inverted_index.num_documents}[/green]")
    process = psutil.Process(os.getpid())
    mem = process.memory_full_info()
    print(f"PID: {os.getpid()}")
    print(f"USS (private memory): {mem.uss / 1024 / 1024:.2f} MB")
    console.print()

    # Interactive search loop
    while True:
        text_query = Prompt.ask("[bold cyan]Enter your search query[/bold cyan]")
        query = parse_query(text_query)
        search_terms = collect_search_terms(query)
        snippeter = Snippeter(search_terms)
        result = []

        try:
            start = time.perf_counter()

            if mode == SearchMode.CLASSIC:
                document_set = search_engine.search(
                    inverted_index,
                    query,
                )
                result = list(document_set.documents.keys())
            elif mode == SearchMode.EMBEDDING:
                # Type guards to ensure these are not None
                assert embedder is not None, "Embedder not initialized"
                assert feature_extractor is not None, (
                    "Feature extractor not initialized"
                )
                assert ranking_model is not None, "Ranking model not initialized"
                assert device is not None, "Device not set"

                embed_result = embedder.search(text_query, embed_results)
                docs = [
                    inverted_index.get_document(doc_idx) for doc_idx in embed_result
                ]
                input_features = feature_extractor.get_feature_tensor(
                    query=text_query,
                    urls=[doc.url for doc in docs],
                    titles=[doc.title for doc in docs],
                    bodies=[doc.body for doc in docs],
                ).to(device)

                with torch.no_grad():
                    scores = ranking_model(input_features)
                    ranked_indices = torch.argsort(scores, descending=True)

                result = [embed_result[i] for i in ranked_indices]

            end = time.perf_counter()

        except RuntimeError as e:
            console.print(f"[red]Error: {e}[/red]")
            continue

        console.print(
            f"[yellow]Found {len(result)} documents in {end - start:.6f} seconds:[/yellow]"
        )
        if result:
            table = Table("Document ID", "Title", "URL", "Snippet")
            for i in range(min(num_results, len(result))):
                doc = inverted_index.get_document(result[i])
                table.add_row(
                    doc.id,
                    snippeter.get_highlighted_title(doc),
                    doc.url,
                    snippeter.get_highlighted_snippet(doc),
                )
            console.print(table)
        else:
            console.print("[red]No documents found.[/red]")


if __name__ == "__main__":
    app()
