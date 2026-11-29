# ITAI-4350-Narrative-Continuity-Tracker

# Narrative Consistency & World-State Auditor

An offline, privacy-first narrative continuity verification pipeline for long-form fiction. Built to eliminate "lost-in-the-middle" context degradation when auditing sprawling manuscripts.

## Architecture

Naive whole-manuscript LLM prompting suffers from position-dependent attention degradation and high inference cost. Modeling continuity checking as Natural Language Inference paired with entity-filtered dense retrieval decouples memory from reasoning:

```
[Markdown Scene]
       │
       ▼
┌──────────────────────────────────────────────┐
│ Stage 1: Atomic World-State Extraction       │
│ Local Ollama (llama3.1:8b) + Pydantic Schema │
└──────────────────────┬───────────────────────┘
                       │ AtomicAssertion + is_state_change
                       ▼
┌──────────────────────────────────────────────┐
│ Stage 2: Entity & Causal Temporal Retrieval  │
│ ChromaDB + BAAI/bge-small-en-v1.5            │
│ Filter: entity == X AND chapter < current    │
└──────────────────────┬───────────────────────┘
                       │ Chronological Prior Canon
                       ▼
┌──────────────────────────────────────────────┐
│ Stage 3: Contradiction Detection Engine      │
│ Fine-Tuned DeBERTa-v3 NLI Cross-Encoder      │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
          [Diagnostic Continuity Alert]
```

## Key Features:
- 100% Local & Offline Execution: Uses local Ollama (llama3.1:8b) with native JSON Schema enforcement so unpublished manuscripts never leave the author's machine.
- Temporal & Entity Isolation: Queries ChromaDB using canonical entity alias resolution and strict causal timeline filters (chapter_index < current_chapter), preventing cross-character noise and future-chapter leakage.
- State-Transition Awareness: Distinguishes intentional plot progression (is_state_change=True, such as a character losing a hand in battle) from accidental continuity errors (such as eye-color retcons or wielding a two-handed bow after an amputation).
- Sub-Second Verification Latency: Evaluates retrieved canon pairs in ~0.06s-0.17s per scene using a fine-tuned deberta-v3-base cross-encoder.

## Repository Structure:
narrative-auditor/
├── data/
│   ├── benchmark_pairs.jsonl       # 150 balanced (premise, hypothesis, label) narrative pairs
│   └── sample_manuscript.md        # Multi-chapter test manuscript with planted continuity errors
├── scripts/
│   ├── build_benchmark.py          # Deterministic generator for the 150-pair NLI dataset
│   ├── run_baseline_nli.py         # Milestone 1 zero-shot DeBERTa baseline evaluator
│   ├── test_extractor.py           # Milestone 2 Ollama schema extraction smoke test
│   └── test_retrieval.py           # Milestone 3 ChromaDB Recall@5 & temporal leak benchmark
├── src/
│   ├── schemas.py                  # Pydantic v2 models for atomic assertions & alerts
│   ├── extractor.py                # Local Ollama structured proposition extractor
│   ├── vector_store.py             # ChromaDB dense indexer with entity/temporal filtering
│   ├── nli_engine.py               # DeBERTa cross-encoder inference & 80/20 fine-tuning
│   ├── pipeline.py                 # End-to-end verification pipeline & telemetry
│   └── evaluate.py                 # Holdout benchmark runner (F1, Precision, Recall@5, Latency)
├── cli.py                          # Typer + Rich diagnostic CLI for authors
├── DEVMESSAGES.md                  # Milestone-by-milestone engineering changelog
└── requirements.txt

## Quickstart:
1. Environment & Local Model Setup: Create a virtual environment with python -m venv .venv, activate it, install packages via pip install -r requirements.txt, and pull the local model using ollama pull llama3.1:8b.
2. Fine-Tune the Narrative NLI Cross-Encoder: Run python cli.py train --epochs 4 to train cross-encoder/nli-deberta-v3-base on the 80% training split and save weights to ./models/deberta-nli-narrative.
3. Run Quantitative Evaluation (20% Unseen Holdout): Run python cli.py evaluate to validate F1, Precision, Recall@5, and verification latency.
4. Audit a Manuscript: Run python cli.py audit data/sample_manuscript.md to inspect continuity alerts and per-scene telemetry.

## Quantitative Benchmark Results:

![Narrative Auditor CLI Demo](assets/benchmark-results.png)

