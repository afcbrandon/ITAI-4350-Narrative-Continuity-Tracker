# Narrative Consistency & World-State Auditor

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20(llama3.1%3A8b)-000000?logo=ollama&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-FF6F00)
![DeBERTa](https://img.shields.io/badge/NLI%20Model-DeBERTa--v3--base-FFD21E?logo=huggingface&logoColor=black)
![Pydantic](https://img.shields.io/badge/Schema-Pydantic%20v2-E92063?logo=pydantic&logoColor=white)

An **offline, privacy-first narrative continuity verification pipeline** for long-form fiction. Built to eliminate "lost-in-the-middle" LLM degradation when auditing sprawling manuscripts-catching subtle character retcons, physical impossibilities, and timeline contradictions before editorial review.

---

## Live CLI Demonstration

Running `python cli.py audit data/sample_manuscript.md` extracts structured world-state assertions via local **Ollama (`llama3.1:8b`)**, retrieves causally prior entity states from **ChromaDB**, and flags contradictions with calibrated confidence scores via a fine-tuned **DeBERTa-v3 NLI Cross-Encoder**:

![Narrative Auditor CLI Output](assets/audit-demo.png)

---

## System Architecture

Naive whole-manuscript LLM prompting suffers from position-dependent attention degradation and high inference cost. Modeling continuity checking as Natural Language Inference paired with entity-filtered dense retrieval decouples memory from reasoning:

```mermaid
flowchart TD
    A[" Markdown Scene"] --> B["<b>Stage 1: Atomic World-State Extraction</b><br/>Local Ollama (llama3.1:8b) + Pydantic v2 Schema"]
    B -- "AtomicAssertion + is_state_change" --> C["<b>Stage 2: Entity & Causal Temporal Retrieval</b><br/>ChromaDB + BAAI/bge-small-en-v1.5<br/><i>Filter: entity == X AND chapter &lt; current</i>"]
    C -- "Chronological Prior Canon" --> D["<b>Stage 3: Contradiction Detection Engine</b><br/>Fine-Tuned DeBERTa-v3 NLI Cross-Encoder"]
    D --> E[" Diagnostic Continuity Alert"]
```

## Key Features:
- 100% Local & Offline Execution: Uses local Ollama (llama3.1:8b) with native JSON Schema enforcement so unpublished manuscripts never leave the author's machine.
- Temporal & Entity Isolation: Queries ChromaDB using canonical entity alias resolution and strict causal timeline filters (`chapter_index < current_chapter`), preventing cross-character noise and future-chapter leakage.
- State-Transition Awareness: Distinguishes intentional plot progression (`is_state_change=True`, such as a character losing a hand in battle) from accidental continuity errors (such as eye-color retcons or wielding a two-handed bow after an amputation).
- Sub-Second Verification Latency: Evaluates retrieved canon pairs in ~0.06s-0.17s per scene using a fine-tuned deberta-v3-base cross-encoder.

## Quickstart:
1. Environment & Local Model Setup: Create a virtual environment with `python -m venv .venv`, activate it, install packages via `pip install -r requirements.txt`, and pull the local model using `ollama pull llama3.1:8b`.
2. Fine-Tune the Narrative NLI Cross-Encoder: Run python `cli.py train --epochs 4` to train cross-encoder/nli-deberta-v3-base on the 80% training split and save weights to ./models/deberta-nli-narrative.
3. Run Quantitative Evaluation (20% Unseen Holdout): Run `python cli.py evaluate` to validate F1, Precision, Recall@5, and verification latency.
4. Audit a Manuscript: Run `python cli.py audit data/sample_manuscript.md` to inspect continuity alerts and per-scene telemetry.

## Quantitative Benchmark Results:

![Narrative Auditor CLI Demo](assets/benchmark-results.png)

---

## About the Developer

**Brandon Davila** - Dallas College Student 

* **Live Video Demo:** [Watch the Walkthrough](https://youtu.be/p-7JFA0LcSw)
* **Engineering Changelog:** [`DEVMESSAGES.md`](DEVMESSAGES.md)
* **GitHub:** [@afcbrandon](https://github.com/afcbrandon)
