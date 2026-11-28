# Changelog - Narrative Consistency Verifier

## [v0.1.0] - Milestone 1: Corpus Curation & Baseline NLI
### Added
- Initialized repository structure, `.gitignore`, and local-first `requirements.txt` (Ollama + Sentence-Transformers + ChromaDB).
- Curated 150 ground-truth narrative consistency pairs (`data/benchmark_pairs.jsonl`) balanced across contradiction, entailment, and neutral classes (50 per class).
- Implemented `NarrativeNLIEngine` (`src/nli_engine.py`) wrapping `cross-encoder/nli-deberta-v3-base`.
- Added zero-shot baseline evaluation script (`scripts/run_baseline_nli.py`).

### Baseline Metrics (Zero-Shot DeBERTa-v3-base, n=150)
- Contradiction F1: 0.789 (Target: >= 0.80)
- Contradiction Precision: 0.703 (Target: >= 0.85)
- Contradiction Recall: 0.900
- Mean Pair Latency: 0.0176s (Target: < 2.00s)
