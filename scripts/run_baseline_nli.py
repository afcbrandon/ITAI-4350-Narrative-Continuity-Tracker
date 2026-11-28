"""Evaluates zero-shot NLI baseline performance on the 150-pair benchmark."""

import json
import time

from rich.console import Console
from rich.table import Table
from sklearn.metrics import f1_score, precision_score, recall_score

from src.nli_engine import NarrativeNLIEngine

console = Console()


def evaluate_baseline(dataset_path: str = "data/benchmark_pairs.jsonl") -> None:
    with open(dataset_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    engine = NarrativeNLIEngine(model_name_or_path="cross-encoder/nli-deberta-v3-base")
    pairs = [(r["premise"], r["hypothesis"]) for r in rows]

    t0 = time.perf_counter()
    scores = engine.score_pairs(pairs)
    total_time = time.perf_counter() - t0
    mean_latency = total_time / len(pairs)

    y_true = [int(r["label"] == "contradiction") for r in rows]
    y_pred = [int(s["contradiction"] >= engine.contradiction_threshold) for s in scores]

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    table = Table(title="Milestone 1: Zero-Shot NLI Baseline (n=150)")
    table.add_column("Metric", style="bold")
    table.add_column("Proposal Target", style="cyan")
    table.add_column("Zero-Shot Baseline", style="yellow")

    table.add_row("Contradiction F1", ">= 0.80", f"{f1:.3f}")
    table.add_row("Contradiction Precision", ">= 0.85", f"{precision:.3f}")
    table.add_row("Contradiction Recall", "N/A", f"{recall:.3f}")
    table.add_row("Mean Pair Latency", "< 2.00s", f"{mean_latency:.4f}s")
    console.print(table)


if __name__ == "__main__":
    evaluate_baseline()
