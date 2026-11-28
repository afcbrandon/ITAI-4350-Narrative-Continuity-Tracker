"""Verification script for Milestone 3: ChromaDB Recall@5 & temporal filtering."""

import json
import time

from rich.console import Console
from rich.table import Table

from src.schemas import AtomicAssertion, StateCategory
from src.vector_store import NarrativeVectoreStore

console = Console()


def evaluate_retrieval(dataset_path: str = "data/benchmark_pairs.jsonl") -> None:

    with open(dataset_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    store = NarrativeVectoreStore(persist_dir="./.chroma_test_m3")
    store.reset()

    # Index all ground-truth premises at Chapter 1, plus a future distractor at Chapter 5
    for idx, row in enumerate(rows, start=1):
        cat = StateCategory(row["category"])
        premise_assertion = AtomicAssertion(
            entity_name=row["entity"],
            category=cat,
            assertion=row["premise"],
            source_quote=row["premise"],
        )
        store.index_assertions([premise_assertion], chapter_idx=1, scene_idx=idx)

    # Plant a future Chapter 5 fact to verify temporal leakage protection
    future_fact = AtomicAssertion(
        entity_name=rows[0]["entity"],
        category=StateCategory.PHYSICAL_TRAIT,
        assertion=f"{rows[0]['entity']} vanished into the Shadowlands in the final battle.",
        source_quote="Future chapter spoiler",
    )
    store.index_assertions([future_fact], chapter_idx=5, scene_idx=1)

    hits_at_1 = 0
    hits_at_5 = 0
    temporal_leaks = 0
    latencies_ms = []

    for row in rows:
        query = AtomicAssertion(
            entity_name=row["entity"],
            category=StateCategory(row["category"]),
            assertion=row["hypothesis"],
            source_quote=row["hypothesis"],
        )

        t0 = time.perf_counter()
        retrieved = store.retrieve_prior_states(
            assertion=query, current_chapter=2, current_scene=1, top_k=5
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        texts = [r["assertion"] for r in retrieved]
        if any(r["metadata"]["chapter_index"] >= 2 for r in retrieved):
            temporal_leaks += 1

        if texts and texts[-1] == row["premise"]:
            hits_at_1 += 1
        if row["premise"] in texts:
            hits_at_5 += 1

    recall_at_5 = hits_at_5 / len(rows)
    mean_ms = sum(latencies_ms) / len(latencies_ms)

    table = Table(title="Milestone 3: Entity-Filtered Retrieval Benchmark (n=150)")
    table.add_column("Metric", style="bold")
    table.add_column("Proposal Target", style="cyan")
    table.add_column("Measured", style="green")

    table.add_row("Context Recall@5", ">= 85.0%", f"{recall_at_5:.1%}")
    table.add_row("Temporal Leakage Count", "0 leaks", str(temporal_leaks))
    table.add_row("Mean Query Latency", "< 2000 ms", f"{mean_ms:.2f}")
    console.print(table)


if __name__ == "__main__":
    evaluate_retrieval()
