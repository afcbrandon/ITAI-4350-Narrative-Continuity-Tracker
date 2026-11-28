"""LLM-based atomic proposition extractor powered by local Ollama."""

import ollama
from pydantic import ValidationError

from src.schemas import AtomicAssertion, SceneExtractionResult

SYSTEM_PROMPT = """You are a meticulous continuity editor extracting atomic world-state assertions from fiction.

Follow these strict extraction rules:
1. Extract ONLY explicit, verifiable facts: physical traits, injuries, possessions, locations, alive/dead status, and world rules.
2. Resolve coreferences: Always use the character or location's canonical proper name (e.g., "Ser Garrick Dayne"), NEVER pronouns like "he", "she", or "it".
3. Atomicity: Split compound descriptions into separate assertions. Each assertion must be one concise, third-person declarative sentence.
4. State Transitions: Set `is_state_change=true` ONLY when the passage explicitly describes a transformative event occurring in the scene (e.g., "his right hand was severed", "the silver dagger melted"). Set `is_state_change=false` for static descriptions (e.g., "he had violet eyes").
5. Grounding: Copy the exact supporting phrase from the text into `source_quote`.
6. Valid categories: "physical_trait", "inventory_item", "location", "allegiance", "world_rule".

Example Output:
{
  "assertions": [
    {
      "entity_name": "Lord Vane",
      "category": "physical_trait",
      "assertion": "Lord Vane has a jagged scar across his left cheek.",
      "is_state_change": false,
      "source_quote": "a jagged scar across his left cheek"
    },
    {
      "entity_name": "Lord Vane",
      "category": "physical_trait",
      "assertion": "Lord Vane's right hand was severed during the duel.",
      "is_state_change": true,
      "source_quote": "a sweeping strike severed Lord Vane's right hand"
    }
  ]
}"""


class OllamaStateExtractor:
    """Extracts schema-validated atomic propositions from narrative text via Ollama."""

    def __init__(
        self,
        model: str = "llama3.1:8b",
        host: str | None = None,
    ) -> None:
        self.model = model
        self.client = ollama.Client(host=host) if host else ollama.Client()

    def extract_from_scene(
        self, prose: str, chapter_idx: int, scene_idx: int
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
            f"Extract all atomic world-state assertions from Chapter {chapter_idx}, "
            f"Scene {scene_idx}:\n\n{prose}"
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
            return parsed.assertions
        except ValidationError as exc:
            raise RuntimeError(
                f"Ollama output failed Pydantic schema validation on "
                f"Ch.{chapter_idx} Sc.{scene_idx}: {exc}"
            ) from exc
