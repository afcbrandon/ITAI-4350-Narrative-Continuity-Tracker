# ITAI-4350-Narrative-Continuity-Tracker

# Narrative Consistency & World-State Auditor

An offline, privacy-first narrative continuity verification pipeline for long-form fiction. Built to eliminate "lost-in-the-middle" context degradation when auditing sprawling manuscripts.

## Architecture

Naive whole-manuscript LLM prompting suffers from position-dependent attention degradation (Liu et al., 2024) and high inference cost. Modeling continuity checking as Natural Language Inference (Honovich et al., 2022) paired with entity-filtered dense retrieval decouples memory from reasoning:

```text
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
