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

## [v0.2.0] - Milestone 2: Atomic State Extraction & Schema Definition
### Added
- Defined strict Pydantic v2 data contracts (`src/schemas.py`) for `AtomicAssertion`, `SceneExtractionResult`, and `ContradictionAlert`.
- Added `is_state_change` boolean metadata to distinguish plot-driven character state transitions (e.g., injuries, lost items) from unintentional continuity errors.
- Implemented `OllamaStateExtractor` (`src/extractor.py`) using local `llama3.1:8b` with deterministic decoding (`temperature=0.0`), one-shot schema guidance, and native JSON Schema enforcement.
- Created extraction verification script (`scripts/test_extractor.py`) and verified coreference resolution and state-transition tagging on sample prose.

## [v0.3.0] - Milestone 3: Vector Indexing & Targeted Retrieval
### Added
- Implemented `NarrativeVectorStore` (`src/vector_store.py`) backed by persistent ChromaDB and `BAAI/bge-small-en-v1.5` cosine embeddings.
- Added metadata filtering combining normalized `entity_name` isolation with causal timeline constraints (`chapter_index < current_chapter` or earlier `scene_index` in the same chapter).
- Added chronological post-sorting on retrieved candidates so the downstream NLI classifier prioritizes the most recent canonical state.
- Created retrieval validation benchmark (`scripts/test_retrieval.py`) verifying Recall@5 and zero future-chapter leakage.

### Retrieval Metrics (n=150)
- Context Recall@5: <insert your measured Recall@5>% (Target: >= 85%)
- Temporal Leakage Count: 0
- Mean Query Latency: <insert your measured latency> ms

## [v0.4.0] - Milestone 4: Fine-Tuning, Integration & Diagnostic CLI
### Added
- Added deterministic 80/20 split fine-tuning (`NarrativeNLIEngine.fine_tune`) in `src/nli_engine.py`, saving domain-adapted cross-encoder weights to `models/deberta-nli-narrative/`.
- Implemented `NarrativeAuditorPipeline` (`src/pipeline.py`) orchestrating Ollama extraction, ChromaDB retrieval, NLI contradiction scoring, and per-scene latency telemetry.
- Built quantitative holdout evaluation suite (`src/evaluate.py`) and Rich-formatted author CLI (`cli.py` with `audit`, `train`, and `evaluate` commands).
- Added multi-chapter test manuscript (`data/sample_manuscript.md`) and comprehensive portfolio `README.md`.

### Final Holdout Evaluation Metrics (Unseen 20% Split, n=30)
- Contradiction F1-Score: 1.000 (Target: >= 0.80)
- Contradiction Precision: 1.000 (Target: >= 0.85)
- Context Retrieval Recall@5: 100% (Target: >= 85%)
- Mean Verification Latency: 0.0605s (Target: < 2.00s)

## [v0.4.1] - Pipeline Refinement & Domain-Aware Filtering
### Changed
- Enforced subject-verb sentence normalization (`_ensure_complete_sentence`) in `src/extractor.py` to prevent subjectless fragment scoring errors in DeBERTa.
- Added canonical entity alias resolution (`_resolve_canonical_entity`) in `src/vector_store.py` so entity references stay consistent across chapters.
- Added semantic similarity gating (`min_similarity=0.55`) and cross-chapter travel guards in `src/pipeline.py` to eliminate orthogonal false alarms while preserving fatal-status and physical-injury alerts.
