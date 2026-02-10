import sys
import time
from enum import Enum, auto

import torch
import typer
from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

from search_engine import search as search_engine
from search_engine.embedder import Embedder
from search_engine.inverted_index import InvertedIndex
from search_engine.ltr import FEATURE_NAMES, FeatureExtractor, LTRModel
from search_engine.query_parser import parse_query
from search_engine.snippeter import Snippeter


class SearchMode(Enum):
    CLASSIC = auto()
    EMBEDDING = auto()


INDEX_DIR = "/Users/huberttomaszczak/Documents/GitHub/search-engine/data/tiny_index/hot"
SEARCH_MODE = SearchMode.EMBEDDING
EMBED_RESULTS = 100
EMBED_DIM = 64
NUM_RESULTS = 5


app = typer.Typer()


@app.command()
def search():
    inverted_index = InvertedIndex.from_directory(INDEX_DIR)
    index_size = sys.getsizeof(inverted_index.tokens)
    if SEARCH_MODE is SearchMode.EMBEDDING:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        embedder = Embedder(index_path=INDEX_DIR, embed_dim=EMBED_DIM)
        embedder.load_embeddings_to_memory()
        feature_extractor = FeatureExtractor()
        ranking_model = LTRModel(len(FEATURE_NAMES)).to(device)
        ranking_model.load_state_dict(torch.load("ranking_model.pth"))
        ranking_model.eval()
        index_size += sys.getsizeof(embedder._index_embeddings)
        index_size += sys.getsizeof(ranking_model)

    console = Console()
    console.print(
        f"[green]Successfully loaded index of size {(index_size / 1000**2):.2f} MB:[/green]"
    )
    while True:
        text_query = Prompt.ask("[bold cyan]Enter your search query[/bold cyan]")
        query = parse_query(text_query)
        snippeter = Snippeter(query)

        try:
            start = time.perf_counter()

            if SEARCH_MODE is SearchMode.CLASSIC:
                result = search_engine.search(
                    inverted_index,
                    query,
                ).materialize()
                result = list(result.keys())
            elif SEARCH_MODE is SearchMode.EMBEDDING:
                embed_result = embedder.search(text_query, EMBED_RESULTS)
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
            for i in range(min(NUM_RESULTS, len(result))):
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
