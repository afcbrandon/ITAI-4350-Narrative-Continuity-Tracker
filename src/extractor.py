"""LLM-based atomic proposition extractor powered by local Ollama."""

import ollama
from pydantic import ValidationError

from src.schemas import AtomicAssertion, SceneExtractionResult

SYSTEM_PROMPT = """You are a meticulous continuity editor extracting atomic world-state assertions from fiction.

Follow these strict extraction rules:
1. Extract ONLY explicit, verifiable facts: physical traits (including eye/hair color embedded in action clauses like "his dark brown eyes narrowing"), injuries, possessions, locations, alive/dead status, and world rules.
2. Strict Name Grounding: Use ONLY the exact proper name written in the text (e.g., "Ser Garrick", "Maester Orin"). NEVER invent surnames or alter spelling from outside knowledge, and never use pronouns ("he", "she", "it").
3. Atomicity: Split compound descriptions into separate assertions. Each assertion must be one concise, third-person declarative sentence.
4. State Transitions: Set `is_state_change=true` ONLY when the passage explicitly describes a transformative event occurring in that scene (e.g., "his right hand was severed", "died of fever"). Set `is_state_change=false` for static descriptions or routine movement.
5. Grounding: Copy the exact supporting phrase from the text into `source_quote`."""


class OllamaStateExtractor:
    """Extracts schema-validated atomic propositions from narrative text via Ollama."""

    def __init__(
        self,
        model: str = "llama3.1:8b",
        host: str | None = None,
    ) -> None:
        self.model = model
        self.client = ollama.Client(host=host) if host else ollama.Client()

    @staticmethod
    def _ensure_complete_sentence(entity_name: str, assertion: str) -> str:
        """Guarantees every assertion has an explicit subject and terminal punctuation."""
        text = " ".join(assertion.strip().split())
        if not text:
            return text
        if entity_name.lower() not in text.lower():
            text = f"{entity_name} {text[0].lower() + text[1:]}"
        if text[-1] not in ".!?":
            text += "."
        return text

    def extract_from_scene(
        self, prose: str, chapter_index: int, scene_index: int
    ) -> list[AtomicAssertion]:
        """Extracts validated atomic assertions from a single scene.

        Args:
            prose: Raw narrative text of the scene.
            chapter_index: 1-based chapter number.
            scene_index: 1-based scene number within the chapter.

        Returns:
            List of validated AtomicAssertion objects.
        """

        if not prose.strip():
            return []

        user_prompt = (
            f"Extract all atomic world-state assertions from Chapter {chapter_index}, "
            f"Scene {scene_index}:\n\n{prose}"
        )

        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            format=SceneExtractionResult.model_json_schema(),
            options={
                "temperature": 0.0,
                "num_ctx": 4096,
            },
        )

        raw_content = response["message"]["content"]
        try:
            parsed = SceneExtractionResult.model_validate_json(raw_content)
            for item in parsed.assertions:
                item.entity_name = " ".join(item.entity_name.strip().split())
                item.assertion = self._ensure_complete_sentence(
                    item.entity_name, item.assertion
                )
            return parsed.assertions
        except ValidationError as exc:
            raise RuntimeError(
                f"Ollama output failed Pydantic schema validation on "
                f"Ch.{chapter_index} Sc.{scene_index}: {exc}"
            ) from exc
