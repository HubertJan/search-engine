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
    inverted_index = InvertedIndex.from_directory("index_small")
    console = Console()
    while True:
        text_query = Prompt.ask("[bold cyan]Enter your search query[/bold cyan]")
        query = parse_query(text_query)
        snippeter = Snippeter(query)

        try:
            result = search_engine.search(
                inverted_index,
                query,
            ).materialize()
        except RuntimeError as e:
            console.print(f"[red]Error: {e}[/red]")
            continue

        console.print(f"[yellow]Found {len(result)} documents:[/yellow]")
        if result:
            table = Table("Document ID", "Title", "URL", "Snippet")
            for i in range(min(10, len(result))):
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
