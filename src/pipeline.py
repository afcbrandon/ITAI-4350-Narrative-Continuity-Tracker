"""End-to-end Narrative Consistency & World-State Verification pipeline."""

import time
from typing import Any

from src.extractor import OllamaStateExtractor
from src.nli_engine import NarrativeNLIEngine
from src.schemas import ContradictionAlert
from src.vector_store import NarrativeVectoreStore


class NarrativeAuditorPipeline:
    """Orchestrates state extraction, temporal retrieval, and NLI contradiction scoring."""

    def __init__(
        self,
        extractor: OllamaStateExtractor,
        vector_store: NarrativeVectoreStore,
        nli_engine: NarrativeNLIEngine,
        top_k: int = 5,
        min_similarity: float = 0.55,
    ) -> None:
        self.extractor = extractor
        self.vector_store = vector_store
        self.nli_engine = nli_engine
        self.top_k = top_k
        self.min_similarity = min_similarity

    def audit_manuscript(
        self,
        chapters: list[tuple[int, str]],
        reset_index: bool = True,
    ) -> dict[str, Any]:
        """Audits an ordered list of (chapter_number, chapter_text) tuples."""
        if reset_index:
            self.vector_store.reset()

        alerts: list[ContradictionAlert] = []
        verification_latencies_s: list[float] = []
        total_assertions = 0
        scenes_processed = 0

        for chapter_idx, text in chapters:
            scenes = [s.strip() for s in text.split("\n\n---\n\n") if s.strip()]
            for scene_idx, scene_prose in enumerate(scenes, start=1):
                scenes_processed += 1

                # Stage 1: Atomic Proposition Extraction via local Ollama
                assertions = self.extractor.extract_from_scene(
                    prose=scene_prose,
                    chapter_index=chapter_idx,
                    scene_index=scene_idx,
                )
                total_assertions += len(assertions)

                # Stage 2 & 3: Temporal Retrieval + NLI Cross-Encoder Verification
                t_verify_start = time.perf_counter()
                for assertion in assertions:
                    prior_states = self.vector_store.retrieve_prior_states(
                        assertion=assertion,
                        current_chapter=chapter_idx,
                        current_scene=scene_idx,
                        top_k=self.top_k,
                    )
                    if not prior_states:
                        continue

                    # Keep semantically related prior factors OR prior irreversible state changes
                    relevant_priors = [
                        c
                        for c in prior_states
                        if c["similarity"] >= self.min_similarity
                        or c["metadata"].get("is_state_change", False)
                    ]
                    if not relevant_priors:
                        continue

                    # Evaluate against all retrieved prior states for the entity,
                    # prioritizing the highest-confidence contradiction
                    pairs = [
                        (candidate["assertion"], assertion.assertion)
                        for candidate in prior_states
                    ]
                    scores_list = self.nli_engine.score_pairs(pairs)

                    for candidate, scores in zip(relevant_priors, scores_list):
                        # For cross-chapter location facts, only flag conflicts against fatal/captivity states
                        if (
                            assertion.category.value == "location"
                            and candidate["metadata"]["chapter_index"] < chapter_idx
                        ):
                            prior_text = candidate["assertion"].lower()
                            is_incapacitated = (
                                candidate["metadata"]["category"] == "allegiance"
                                or any(
                                    w in prior_text
                                    for w in ("died", "dead", "killed", "slain", "deceased", "imprisoned")
                                )
                            )
                            if not is_incapacitated:
                                continue

                        if (
                            scores["contradiction"]
                            >= self.nli_engine.contradiction_threshold
                        ):
                            # Only flag as a state transition if the NEW scene introduces the change
                            is_transition = assertion.is_state_change and not candidate[
                                "metadata"
                            ].get("is_state_change", False)

                            alerts.append(
                                ContradictionAlert(
                                    entity_name=assertion.entity_name,
                                    category=assertion.category,
                                    new_assertion=assertion.assertion,
                                    new_chapter=chapter_idx,
                                    prior_assertion=candidate["assertion"],
                                    prior_chapter=candidate["metadata"][
                                        "chapter_index"
                                    ],
                                    contradiction_probability=round(
                                        scores["contradiction"], 4
                                    ),
                                    entailment_probability=round(
                                        scores["entailment"], 4
                                    ),
                                    neutral_probability=round(scores["neutral"], 4),
                                    is_likely_state_transition=is_transition,
                                    explanation=(
                                        "Explicit state transition flagged; confirm intentional plot event."
                                        if is_transition
                                        else "Direct factual conflict with prior established canon."
                                    ),
                                )
                            )

                verification_latencies_s.append(time.perf_counter() - t_verify_start)

                # Index newly verified assertions into ChromaDB for subsequent scenes
                self.vector_store.index_assertions(
                    assertions=assertions,
                    chapter_idx=chapter_idx,
                    scene_idx=scene_idx,
                )

        mean_verify_s = (
            sum(verification_latencies_s) / len(verification_latencies_s)
            if verification_latencies_s
            else 0.0
        )

        return {
            "alerts": alerts,
            "total_assertions": total_assertions,
            "scenes_processed": scenes_processed,
            "mean_verification_latency_sec": round(mean_verify_s, 4),
        }
