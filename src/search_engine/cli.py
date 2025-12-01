import sys
import time
import typer
from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

from search_engine import search as search_engine
from search_engine.persistent_inverted_index import InvertedIndex
from search_engine.query_parser import parse_query
from search_engine.snippeter import Snippeter

app = typer.Typer()


@app.command()
def search():
    inverted_index = InvertedIndex.from_directory("index_msmarco")
    console = Console()
    index_size = sys.getsizeof(inverted_index.tokens)
    console.print(f"[green]Successfully loaded index of size {(index_size / 1000 ** 2):.2f} MB:[/green]")
    while True:
        text_query = Prompt.ask("[bold cyan]Enter your search query[/bold cyan]")
        query = parse_query(text_query)
        snippeter = Snippeter(query)

        try:
            start = time.perf_counter()
            result = search_engine.search(
                inverted_index,
                query,
            ).materialize()
            end = time.perf_counter()
        except RuntimeError as e:
            console.print(f"[red]Error: {e}[/red]")
            continue


        console.print(f"[yellow]Found {len(result)} documents in {end - start:.6f} seconds:[/yellow]")
        if result:
            table = Table("Document ID", "Title", "URL", "Snippet")
            for i in range(min(4, len(result))):
                doc_idx = list(result.keys())[i]
                doc = inverted_index.get_document(doc_idx)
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
