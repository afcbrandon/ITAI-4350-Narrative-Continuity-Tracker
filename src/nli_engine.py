"""Natural Language Inference (NLI) Cross-Encoder wrapper for contradiction detection."""

import json
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader

LABEL_MAP = {0: "contradiction", 1: "entailment", 2: "neutral"}
STR_TO_ID = {"contradiction": 0, "entailment": 1, "neutral": 2}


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

    @staticmethod
    def fine_tune(
        dataset_path: str = "data/benchmark_pairs.jsonl",
        output_dir: str = "./models/deberta-nli-narrative",
        base_model: str = "cross-encoder/nli-deberta-v3-base",
        train_ratio: float = 0.8,
        epochs: int = 4,
        batch_size: int = 16,
        lr: float = 2e-5,
    ) -> str:
        """Fine-tunes the NLI cross-encoder on the 80% training split of the benchmark dataset."""

        with open(dataset_path, "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]

        split_idx = int(len(rows) * train_ratio)
        train_rows = rows[:split_idx]

        examples: list[InputExample] = [
            InputExample(
                texts=[row["premise"], row["hypothesis"]],
                label=STR_TO_ID[row["label"].lower()],
            )
            for row in train_rows
        ]

        train_dataloader = DataLoader(examples, shuffle=True, batch_size=batch_size)
        model = CrossEncoder(base_model, num_labels=3)

        warmup_steps = max(1, int(len(train_dataloader) * epochs * 0.1))
        model.fit(
            train_dataloader=train_dataloader,
            epochs=epochs,
            warmup_steps=warmup_steps,
            optimizer_params={"lr": lr},
            show_progress_bar=True,
        )

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        model.save(output_dir)
        return output_dir
