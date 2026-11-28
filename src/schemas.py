"""Pydantic v2 schemas for atomic narrative assertions and contradiction alerts."""

from enum import Enum

from pydantic import BaseModel, Field


class StateCategory(str, Enum):
    """Domain taxonomy for narrative world-state facts."""

    PHYSICAL_TRAIT = "physical_trait"  # e.g., eye color, scars, missing limbs
    INVENTORY_ITEM = "inventory_item"  # e.g., weapons, heirlooms, mounts
    LOCATION = "location"  # e.g., current city, castle, geographic feature
    ALLEGIANCE_STATUS = "allegiance"  # e.g., alive/dead, sworn house, imprisonment
    WORLD_RULE = "world_rule"  # e.g., magic constraints, historical rules


class AtomicAssertion(BaseModel):
    """A single, self-contained factual proposition extracted from narrative prose."""

    entity_name: str = Field(
        ...,
        description="The canonical proper name of the character, object, or location.",
    )
    category: StateCategory = Field(
        ...,
        description="The narrative domain category this fact belongs to.",
    )
    assertion: str = Field(
        ...,
        description="Single, third-person declarative sentence stating one atomic fact.",
    )
    is_state_change: bool = Field(
        default=False,
        description=(
            "True ONLY if the scene explicitly depicts an event changing the state "
            "(e.g., suffering a wound, losing a weapon, dying), False if describing an existing trait."
        ),
    )
    source_quote: str = Field(
        ...,
        description="The exact verbatim substring from the scene supporting this assertion.",
    )


class SceneExtractionResult(BaseModel):
    """Structured extraction payload returned by Ollama for a single scene."""

    assertions: list[AtomicAssertion] = Field(
        ...,
        description="List of atomic world-state assertions present in the scene.",
    )


class ContradictionAlert(BaseModel):
    """Diagnostic alert emitted when a new assertion conflicts with prior canon."""

    entity_name: str
    category: StateCategory
    new_assertion: str
    new_chapter: int
    prior_assertion: str
    prior_chapter: int
    contradiction_probability: float
    entailment_probability: float
    neutral_probability: float
    is_likely_state_transition: bool
    explanation: str
