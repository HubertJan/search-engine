"""Interactive CLI for analyzing inverted index storage distribution.

Usage:
    index-analyzer [INDEX_DIR]

The tool prompts for an index directory if not supplied, validates it,
then enters an interactive loop where you can request:
    overview        - full breakdown of every file
    documents       - documents.bin + documents.idx only
    tier <N>        - a specific tier (e.g. "tier 1")
    embeddings      - embeddings.bin only (if present)
    export          - write last analysis to CSV
    plot            - draw a storage chart (PNG + inline display)
    quit / exit     - leave
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from tools.analyzers import (
    FileAnalysis,
    IndexAnalysis,
    analyze_documents_bin,
    analyze_documents_idx,
    analyze_embeddings_bin,
    analyze_index,
    analyze_tier,
    validate_index_dir,
)

app = typer.Typer(add_completion=False)
console = Console()

# Palette for components in charts (cycles if more components than colours)
_PALETTE = [
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52",
    "#8172B3",
    "#937860",
    "#DA8BC3",
    "#8C8C8C",
    "#CCB974",
    "#64B5CD",
    "#2196F3",
    "#FF9800",
    "#4CAF50",
    "#F44336",
    "#9C27B0",
    "#00BCD4",
    "#FFEB3B",
    "#795548",
    "#607D8B",
    "#E91E63",
]


# ---------------------------------------------------------------------------
# Rich display helpers
# ---------------------------------------------------------------------------


def _fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024  # type: ignore[assignment]
    return f"{n:.1f} TB"


def _print_file_analysis(fa: FileAnalysis) -> None:
    label = (
        fa.file_path.relative_to(fa.file_path.parents[2])
        if fa.file_path.parts
        else fa.file_path
    )
    title = f"[bold cyan]{label}[/bold cyan]  [dim]({_fmt_bytes(fa.total_bytes)} total)[/dim]"
    if fa.note:
        title += f"  [italic dim]{fa.note}[/italic dim]"

    table = Table(
        show_header=True, header_style="bold magenta", box=None, padding=(0, 2)
    )
    table.add_column("Component", style="white", no_wrap=False)
    table.add_column("Bytes", style="cyan", justify="right")
    table.add_column("Share", style="yellow", justify="right")
    table.add_column("Bar", no_wrap=True)

    for comp in fa.components:
        bar_len = max(1, round(comp.share / 2))
        bar = "█" * bar_len
        table.add_row(
            comp.name,
            _fmt_bytes(comp.bytes),
            f"{comp.share:.1f}%",
            f"[green]{bar}[/green]",
        )

    console.print(Panel(table, title=title, border_style="dim"))


def _print_index_analysis(ia: IndexAnalysis) -> None:
    for fa in ia.files:
        _print_file_analysis(fa)

    if ia.missing_optional:
        console.print("[yellow]Optional files not present:[/yellow]")
        for m in ia.missing_optional:
            console.print(f"  [dim]•[/dim] {m}")

    console.print(
        f"\n[bold]Total index size:[/bold] [cyan]{_fmt_bytes(ia.total_bytes)}[/cyan]"
    )


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------


def _export_csv(analyses: list[FileAnalysis], out_path: Path) -> None:
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "total_bytes", "component", "bytes", "share_pct"])
        for fa in analyses:
            for comp in fa.components:
                writer.writerow([
                    str(fa.file_path),
                    fa.total_bytes,
                    comp.name,
                    comp.bytes,
                    f"{comp.share:.4f}",
                ])
    console.print(f"[green]Exported to {out_path}[/green]")


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------


def _plot_analyses(analyses: list[FileAnalysis], out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.patches as mpatches
        import matplotlib.pyplot as plt
    except ImportError:
        console.print("[red]matplotlib is not available. Cannot generate plot.[/red]")
        return

    if len(analyses) == 1:
        _plot_pie(analyses[0], out_path, plt)
    else:
        _plot_stacked_bar(analyses, out_path, plt, mpatches)


def _plot_pie(fa: FileAnalysis, out_path: Path, plt) -> None:
    import matplotlib

    matplotlib.use("Agg")

    labels = [c.name for c in fa.components]
    sizes = [c.bytes for c in fa.components]
    colours = [_PALETTE[i % len(_PALETTE)] for i in range(len(labels))]

    fig, ax = plt.subplots(figsize=(10, 8))
    wedges, _, autotexts = ax.pie(
        sizes,
        labels=None,
        autopct="%1.1f%%",
        colors=colours,
        startangle=140,
        pctdistance=0.8,
    )
    for at in autotexts:
        at.set_fontsize(8)

    ax.legend(
        wedges,
        labels,
        title="Components",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        fontsize=8,
    )
    title = fa.file_path.name
    ax.set_title(
        f"Storage breakdown: {title}\n({_fmt_bytes(fa.total_bytes)} total)", fontsize=12
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    console.print(f"[green]Plot saved to {out_path}[/green]")


def _plot_stacked_bar(
    analyses: list[FileAnalysis], out_path: Path, plt, mpatches
) -> None:
    import numpy as np

    # Collect all unique component names in order of first appearance
    all_components: list[str] = []
    seen: set[str] = set()
    for fa in analyses:
        for c in fa.components:
            if c.name not in seen:
                all_components.append(c.name)
                seen.add(c.name)

    colour_map = {
        name: _PALETTE[i % len(_PALETTE)] for i, name in enumerate(all_components)
    }
    file_labels = [fa.file_path.name for fa in analyses]
    x = np.arange(len(analyses))
    bar_width = 0.6

    fig, ax = plt.subplots(figsize=(max(10, len(analyses) * 1.5), 8))
    bottoms = np.zeros(len(analyses))

    for comp_name in all_components:
        heights = np.array(
            [
                next((c.bytes for c in fa.components if c.name == comp_name), 0)
                for fa in analyses
            ],
            dtype=float,
        )
        ax.bar(
            x,
            heights,
            bar_width,
            bottom=bottoms,
            color=colour_map[comp_name],
            label=comp_name,
        )
        bottoms += heights

    ax.set_xticks(x)
    ax.set_xticklabels(file_labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Bytes")
    ax.set_title("Index storage breakdown by file and component")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _fmt_bytes(int(v))))

    handles = [
        mpatches.Patch(color=colour_map[name], label=name) for name in all_components
    ]
    ax.legend(
        handles=handles,
        title="Components",
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        fontsize=7,
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    console.print(f"[green]Plot saved to {out_path}[/green]")


# ---------------------------------------------------------------------------
# Menu loop state
# ---------------------------------------------------------------------------


class _Session:
    def __init__(self, index_dir: Path, sample_size: int):
        self.index_dir = index_dir
        self.sample_size = sample_size
        self._tiers: list[Path] = sorted(
            (
                d
                for d in index_dir.iterdir()
                if d.is_dir() and d.name.startswith("tier_")
            ),
            key=lambda d: int(d.name.split("_", 1)[1]),
        )
        self._last_analyses: list[FileAnalysis] = []

    # ---- Actions -----------------------------------------------------------

    def do_overview(self) -> None:
        console.print("[yellow]Analyzing full index…[/yellow]")
        try:
            ia: IndexAnalysis = analyze_index(
                self.index_dir, sample_size=self.sample_size
            )
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            return
        _print_index_analysis(ia)
        self._last_analyses = ia.files

    def do_documents(self) -> None:
        console.print("[yellow]Analyzing documents…[/yellow]")
        fas: list[FileAnalysis] = []
        try:
            fas.append(analyze_documents_idx(self.index_dir / "documents.idx"))
            fas.append(
                analyze_documents_bin(
                    self.index_dir / "documents.bin",
                    self.index_dir / "documents.idx",
                    sample_size=self.sample_size,
                )
            )
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            return
        for fa in fas:
            _print_file_analysis(fa)
        self._last_analyses = fas

    def do_tier(self, tier_num: int) -> None:
        tier_dir = self.index_dir / f"tier_{tier_num}"
        if not tier_dir.exists():
            console.print(f"[red]Tier directory not found: {tier_dir}[/red]")
            return
        console.print(f"[yellow]Analyzing tier {tier_num}…[/yellow]")
        try:
            fas = analyze_tier(tier_dir, sample_size=self.sample_size)
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            return
        for fa in fas:
            _print_file_analysis(fa)
        self._last_analyses = fas

    def do_embeddings(self) -> None:
        emb_path = self.index_dir / "embeddings.bin"
        if not emb_path.exists():
            console.print(
                "[yellow]embeddings.bin not found — it has not been created yet.[/yellow]"
            )
            return
        console.print("[yellow]Analyzing embeddings…[/yellow]")
        try:
            fa = analyze_embeddings_bin(emb_path)
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            return
        _print_file_analysis(fa)
        self._last_analyses = [fa]

    def do_export(self) -> None:
        if not self._last_analyses:
            console.print(
                "[yellow]No analysis loaded yet. Run an analysis first.[/yellow]"
            )
            return
        default = str(self.index_dir / "storage_breakdown.csv")
        out_str = Prompt.ask("[bold cyan]CSV output path[/bold cyan]", default=default)
        out_path = Path(out_str).expanduser()
        try:
            _export_csv(self._last_analyses, out_path)
        except Exception as e:
            console.print(f"[red]Error writing CSV: {e}[/red]")

    def do_plot(self) -> None:
        if not self._last_analyses:
            console.print(
                "[yellow]No analysis loaded yet. Run an analysis first.[/yellow]"
            )
            return
        default = str(self.index_dir / "storage_breakdown.png")
        out_str = Prompt.ask("[bold cyan]PNG output path[/bold cyan]", default=default)
        out_path = Path(out_str).expanduser()
        try:
            _plot_analyses(self._last_analyses, out_path)
        except Exception as e:
            console.print(f"[red]Error generating plot: {e}[/red]")

    # ---- Helpers -----------------------------------------------------------

    def print_help(self) -> None:
        tier_names = " | ".join(f"tier {i + 1}" for i in range(len(self._tiers)))
        has_embeddings = (self.index_dir / "embeddings.bin").exists()
        lines = [
            "  [bold]overview[/bold]          – full breakdown of all files",
            "  [bold]documents[/bold]         – documents.bin + documents.idx",
        ]
        if self._tiers:
            lines.append(f"  [bold]{tier_names}[/bold]  – analyze that tier")
        if has_embeddings:
            lines.append("  [bold]embeddings[/bold]        – embeddings.bin")
        else:
            lines.append("  [bold]embeddings[/bold]        – [dim](not present)[/dim]")
        lines += [
            "  [bold]export[/bold]            – save last result to CSV",
            "  [bold]plot[/bold]              – save last result as PNG chart",
            "  [bold]help[/bold]              – show this menu",
            "  [bold]quit[/bold] / [bold]exit[/bold]      – exit",
        ]
        console.print(Panel("\n".join(lines), title="Commands", border_style="blue"))


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


@app.command()
def analyze(
    index_path: Optional[str] = typer.Argument(
        None, help="Path to inverted index directory"
    ),
    sample_size: int = typer.Option(
        100, "--sample-size", "-s", help="Number of records to sample per file"
    ),
) -> None:
    """Interactive storage analyzer for inverted index directories."""

    if index_path is None:
        index_path = Prompt.ask(
            "[bold cyan]Enter path to index directory[/bold cyan]",
            default="indexes/small_index",
        )

    index_dir = Path(index_path).expanduser()

    if not index_dir.exists() or not index_dir.is_dir():
        console.print(
            f"[red]Error: {index_dir} is not a directory or does not exist.[/red]"
        )
        raise typer.Exit(1)

    missing = validate_index_dir(index_dir)
    if missing:
        console.print(
            "[red bold]Cannot analyze index — required files are missing:[/red bold]"
        )
        for m in missing:
            console.print(f"  [red]•[/red] {m}")
        raise typer.Exit(1)

    console.print(
        Panel(
            f"[green]Index directory:[/green] [bold]{index_dir}[/bold]\n"
            f"[green]Sample size:[/green] {sample_size} records per file",
            title="[bold]Index Storage Analyzer[/bold]",
            border_style="green",
        )
    )

    session = _Session(index_dir, sample_size)
    session.print_help()

    while True:
        try:
            raw = Prompt.ask("\n[bold cyan]Command[/bold cyan]").strip().lower()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not raw:
            continue

        if raw in ("quit", "exit", "q"):
            console.print("[dim]Goodbye.[/dim]")
            break
        elif raw in ("overview", "o"):
            session.do_overview()
        elif raw in ("documents", "docs", "d"):
            session.do_documents()
        elif raw in ("embeddings", "emb", "e"):
            session.do_embeddings()
        elif raw in ("export", "csv"):
            session.do_export()
        elif raw in ("plot", "p"):
            session.do_plot()
        elif raw in ("help", "h", "?"):
            session.print_help()
        elif raw.startswith("tier"):
            parts = raw.split()
            if len(parts) == 2 and parts[1].isdigit():
                session.do_tier(int(parts[1]))
            else:
                console.print("[yellow]Usage: tier <N>   e.g.  tier 1[/yellow]")
        else:
            console.print(
                f"[yellow]Unknown command: {raw!r}. Type [bold]help[/bold] for options.[/yellow]"
            )


if __name__ == "__main__":
    app()
