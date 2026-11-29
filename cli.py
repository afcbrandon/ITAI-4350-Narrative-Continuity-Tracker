"""Standalone CLI for auditing fiction manuscripts and running NLI benchmarks."""

import os
import warnings

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")

import re
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.evaluate import run_benchmark
from src.extractor import OllamaStateExtractor
from src.nli_engine import NarrativeNLIEngine
from src.pipeline import NarrativeAuditorPipeline
from src.vector_store import NarrativeVectoreStore

app = typer.Typer(
    help="Offline Narrative Consistency & World-State Auditor (Ollama + ChromaDB + DeBERTa NLI)"
)
console = Console()


def parse_markdown_manuscript(path: Path) -> list[tuple[int, str]]:
    """Parses a Markdown manuscript split by `# Chapter <N>` headings."""

    if not path.exists():
        raise typer.BadParameter(f"Manuscript file not found: {path}")

    raw = path.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^#\s+Chapter\s+(\d+).*$", raw)
    chapters: list[tuple[int, str]] = []
    for i in range(1, len(sections), 2):
        chapters.append((int(sections[i]), sections[i + 1].strip()))

    if not chapters:
        raise typer.BadParameter(
            "No chapters found. Format headings as '# Chapter 1: Title'."
        )
    return chapters


@app.command()
def audit(
    manuscript: Path = typer.Argument(..., help="Path to Markdown Manuscript file."),
    ollama_model: str = typer.Option(
        "llama3.1:8b", help="Local Ollama model for extraction."
    ),
    nli_model: str = typer.Option(
        "./models/deberta-nli-narrative",
        help="Path to fine-tune NLI cross-encoder (falls back to base if not found).",
    ),
    threshold: float = typer.Option(0.75, help="Contradiction confidence threshold."),
) -> None:
    """Audit a multi-chapter manuscript for narrative continuity errors."""

    resolved_nli = (
        nli_model if Path(nli_model).exists() else "cross-encoder/nli-deberta-v3-base"
    )

    console.print(
        Panel.fit(
            f"[bold cyan]Narrative Consistency & World-State Auditor[/bold cyan]\n"
            f"[dim]Extractor: Ollama ({ollama_model}) | Verifier: {resolved_nli}[/dim]"
        )
    )

    chapters = parse_markdown_manuscript(manuscript)
    console.print(
        f"Loaded [bold]{len(chapters)}[/bold] chapters from [italic]{manuscript}[/italic].\n"
    )

    pipeline = NarrativeAuditorPipeline(
        extractor=OllamaStateExtractor(model=ollama_model),
        vector_store=NarrativeVectoreStore(),
        nli_engine=NarrativeNLIEngine(
            model_name_or_path=resolved_nli,
            contradiction_threshold=threshold,
        ),
    )

    with console.status("[bold green]Extracting world-states & verifying canon..."):
        report = pipeline.audit_manuscript(chapters)

    if not report["alerts"]:
        console.print("[bold green]No continuity contradictions detected![/bold green]")
    else:
        table = Table(title="Detected Narrative Continuity Alerts", show_lines=True)
        table.add_column("Entity & Domain", style="bold yellow")
        table.add_column("Established Canon", style="cyan")
        table.add_column("Conflicting Scene Fact", style="magenta")
        table.add_column("Confidence", justify="right", style="bold red")
        table.add_column("Diagnostic Classification", style="white")

        for alert in report["alerts"]:
            classification = (
                "[yellow]State Transition (Verify Plot)[/yellow]"
                if alert.is_likely_state_transition
                else "[bold red]CONTINUITY ERROR[/bold red]"
            )
            table.add_row(
                f"{alert.entity_name}\n[dim]({alert.category.value})[/dim]",
                f"[Ch.{alert.prior_chapter}] {alert.prior_assertion}",
                f"[Ch.{alert.new_chapter}] {alert.new_assertion}",
                f"{alert.contradiction_probability:.1%}",
                classification,
            )

        console.print(table)

    console.print(
        f"\n[bold]Pipeline Telemetry:[/bold] {report['scenes_processed']} scenes | "
        f"{report['total_assertions']} atomic facts indexed | "
        f"Mean Verification Latency: [bold green]{report['mean_verification_latency_sec']}s[/bold green]"
    )


@app.command()
def train(
    dataset: Path = typer.Option(
        Path("data/benchmark_pairs.jsonl"), help="Path to 150-pair JSONL dataset."
    ),
    output_dir: str = typer.Option(
        "./models/deberta-nli-narrative", help="Directory to save fine-tuned weights."
    ),
    epochs: int = typer.Option(4, help="Number of fine-tuning epochs."),
) -> None:
    """Fine-tune the DeBERTa NLI cross-encoder on narrative consistency pairs."""

    console.print(
        "[bold cyan]Fine-tuning DeBERTa NLI cross-encoder on narrative pairs...[/bold cyan]"
    )
    saved_path = NarrativeNLIEngine.fine_tune(
        dataset_path=str(dataset),
        output_dir=output_dir,
        epochs=epochs,
    )
    console.print(
        f"[bold green]Saved fine-tuning weights to:[/bold green] {saved_path}"
    )


@app.command()
def evaluate(
    dataset: Path = typer.Option(
        Path("data/benchmark_pairs.jsonl"), help="Path to benchmark JSONL dataset."
    ),
    model_path: str = typer.Option(
        "./models/deberta-nli-narrative", help="Path to fine-tuned NLI model."
    ),
) -> None:
    """Evaluate pipeline accuracy, Recall@5, and latency against proposal metrics."""

    resolved = (
        model_path if Path(model_path).exists() else "cross-encoder/nli-deberta-v3-base"
    )
    run_benchmark(dataset_path=str(dataset), model_path=resolved)


if __name__ == "__main__":
    app()
