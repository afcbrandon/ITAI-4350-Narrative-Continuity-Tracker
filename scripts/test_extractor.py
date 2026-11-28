"""Verification script for Milestone 2: Ollama atomic state extraction."""

import time

from rich.console import Console
from rich.table import Table

from src.extractor import OllamaStateExtractor

console = Console()

SAMPLE_PROSE = """
Ser Garrick Dayne adjusted his heavy wool cloak against the frost. Born with striking 
violet eyes inherited from his mother, he scanned the ridge above Oakhaven. 
His ironwood bow—a gift from the King—rested across his back. During the ambush 
at dusk, an enemy blade severed Ser Garrick's left index finger, leaving him 
unable to draw a standard longbow.
""".strip()


def run_smoke_test() -> None:
    console.print(
        "[bold cyan]Testing OllamaStateExtractor (llama3.1:8b)...[/bold cyan]\n"
    )
    extractor = OllamaStateExtractor(model="llama3.1:8b")

    t0 = time.perf_counter()
    assertions = extractor.extract_from_scene(
        prose=SAMPLE_PROSE, chapter_idx=1, scene_idx=1
    )
    elapsed = time.perf_counter() - t0

    table = Table(
        title=f"Extracted Atomic Assertions (Latency: {elapsed:.2f}s)", show_lines=True
    )
    table.add_column("Entity", style="bold yellow")
    table.add_column("Category", style="cyan")
    table.add_column("Atomic Assertion", style="white")
    table.add_column("State Change?", justify="center", style="magenta")

    for item in assertions:
        table.add_row(
            item.entity_name,
            item.category.value,
            item.assertion,
            "YES" if item.is_state_change else "No",
        )

    console.print(table)


if __name__ == "__main__":
    run_smoke_test()
