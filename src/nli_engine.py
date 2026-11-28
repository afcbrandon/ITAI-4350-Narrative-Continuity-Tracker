"""Natural Language Inference (NLI) Cross-Encoder wrapper for contradiction detection."""

import torch
from sentence_transformers import CrossEncoder

LABEL_MAP = {0: "contradiction", 1: "entailment", 2: "neutral"}


class NarrativeNLIEngine:
    """Evaluates whether a prior narrative premise contradicts a new hypothesis."""

    def __init__(
        self,
        model_name_or_path: str = "cross-encoder/nli-deberta-v3-base",
        contradiction_threshold: float = 0.75,
    ) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(model_name_or_path, num_labels=3, device=self.device)
        self.contradiction_threshold = contradiction_threshold

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """Computes calibrated softmax probabilities for (premise, hypothesis) pairs.

        Args:
            pairs: List of (established_canon, new_assertion) tuples.

        Returns:
            List of probability dicts with keys: contradiction, entailment, neutral.
        """
        if not pairs:
            return []

        probs = self.model.predict(pairs, apply_softmax=True, convert_to_numpy=True)
        return [
            {
                "contradiction": float(row[0]),
                "entailment": float(row[1]),
                "neutral": float(row[2]),
            }
            for row in probs
        ]
