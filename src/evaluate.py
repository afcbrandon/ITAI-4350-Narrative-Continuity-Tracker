"""Quantitative benchmark runner validating proposal assessment targets."""

import json
import time

from rich.console import Console
from rich.table import Table
from sklearn.metrics import f1_score, precision_score, recall_score

from src.nli_engine import NarrativeNLIEngine
from src.schemas import AtomicAssertion, StateCategory
from src.vector_store import NarrativeVectoreStore

console = Console()


def run_benchmark(
    dataset_path: str = "data/benchmark_pairs.jsonl",
    model_path: str = "./models/deberta-nli-narrative",
    train_ratio: float = 0.8,
) -> None:
    """Evaluates retrieval + fine-tuned NLI on the unseen holdout split."""

    with open(dataset_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    split_idx = int(len(rows) * train_ratio)
    eval_rows = rows[split_idx:]

    engine = NarrativeNLIEngine(model_name_or_path=model_path)
    store = NarrativeVectoreStore(persist_dir="./.chroma_eval_m4")
    store.reset()

    # Index holdout premises in Chapter 1
    for idx, row in enumerate(eval_rows, start=1):
        premise_obj = AtomicAssertion(
            entity_name=row["entity"],
            category=StateCategory(row["category"]),
            assertion=row["premise"],
            source_quote=row["premise"],
        )
        store.index_assertions([premise_obj], chapter_idx=1, scene_idx=idx)

    y_true, y_pred = [], []
    recall_hits = 0
    latencies_s = []

    for row in eval_rows:
        t0 = time.perf_counter()
        query_obj = AtomicAssertion(
            entity_name=row["entity"],
            category=StateCategory(row["category"]),
            assertion=row["hypothesis"],
            source_quote=row["hypothesis"],
        )

        retrieved = store.retrieve_prior_states(
            assertion=query_obj, current_chapter=2, current_scene=1, top_k=5
        )
        retrieved_texts = [item["assertion"] for item in retrieved]
        if row["premise"] in retrieved_texts:
            recall_hits += 1

        scores = engine.score_pairs([(row["premise"], row["hypothesis"])])[0]
        pred_contradiction = int(
            scores["contradiction"] >= engine.contradiction_threshold
        )
        latencies_s.append(time.perf_counter() - t0)

        y_true.append(int(row["label"].lower() == "contradiction"))
        y_pred.append(pred_contradiction)

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    recall_at_5 = recall_hits / len(eval_rows)
    mean_latency = sum(latencies_s) / len(latencies_s)

    table = Table(
        title=f"Milestone 4: Holdout Benchmark Results (n={len(eval_rows)} unseen pairs)",
        show_lines=True,
    )
    table.add_column("Benchmark Metric", style="bold")
    table.add_column("Proposal Target", style="cyan")
    table.add_column("Measured Result", style="bold white")
    table.add_column("Status", justify="center")

    def badge(passed: bool) -> str:
        return (
            "[bold green]PASS[/bold green]" if passed else "[bold red]TUNE[/bold red]"
        )

    table.add_row("Contradiction F1-Score", ">= 0.80", f"{f1:.3f}", badge(f1 >= 0.80))
    table.add_row(
        "Contradiction Precision",
        ">= 0.85",
        f"{precision:.3f}",
        badge(precision >= 0.85),
    )
    table.add_row(
        "Contradiction Recall", "Diagnostic", f"{recall:.3f}", "[dim]INFO[/dim]"
    )
    table.add_row(
        "Context Retrieval Recall@5",
        ">= 85.0%",
        f"{recall_at_5:.1%}",
        badge(recall_at_5 >= 0.85),
    )
    table.add_row(
        "Mean Verification Latency",
        "< 2.00s",
        f"{mean_latency:.4f}s",
        badge(mean_latency < 2.0),
    )

    console.print(table)
