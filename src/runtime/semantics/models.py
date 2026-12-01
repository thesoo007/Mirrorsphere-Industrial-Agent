"""Strict models for LLM-assisted task understanding."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SortOrder(str, Enum):
    LEFT_TO_RIGHT = "left_to_right"
    RIGHT_TO_LEFT = "right_to_left"
    TOP_TO_BOTTOM = "top_to_bottom"
    BOTTOM_TO_TOP = "bottom_to_top"
    DENSITY_DESC = "density_desc"
    DENSITY_ASC = "density_asc"


class FallbackStrategy(str, Enum):
    NONE = "none"
    NEXT_FREE_SLOT = "next_free_slot"


class ConditionalTrigger(str, Enum):
    TARGET_SLOT_OCCUPIED = "target_slot_occupied"
    OBJECT_MISSING = "object_missing"
    BIN_FULL = "bin_full"
    SCENE_REVISION_CHANGED = "scene_revision_changed"


class ConditionalAction(str, Enum):
    NEXT_FREE_SLOT = "next_free_slot"
    REOBSERVE = "reobserve"
    CLARIFY = "clarify"
    STOP = "stop"


class ConditionalRule(BaseModel):
    """Small, deterministic condition language; never executable code."""

    model_config = ConfigDict(extra="forbid")

    trigger: ConditionalTrigger
    action: ConditionalAction
    description: str = Field(default="", max_length=200)


class SlotPosition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row: int = Field(ge=1, le=100)
    col: int = Field(ge=1, le=100)


class SemanticGoal(BaseModel):
    """Validated, bounded representation of the user's intent."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_default=True,
    )

    objective: str = Field(min_length=1, max_length=300)
    intent: str = Field(min_length=1, max_length=64)
    target_object: str = Field(default="", max_length=100)
    target_object_ids: list[str] = Field(default_factory=list, max_length=20)
    hard_constraints: list[str] = Field(default_factory=list, max_length=20)
    preferences: list[str] = Field(default_factory=list, max_length=20)
    success_criteria: list[str] = Field(
        default_factory=list,
        min_length=1,
        max_length=10,
    )
    unknowns: list[str] = Field(default_factory=list, max_length=20)
    sort_order: SortOrder | None = None
    require_upright: bool = False
    fallback_strategy: FallbackStrategy = FallbackStrategy.NONE
    fallback_slot: SlotPosition | None = None
    conditions: list[ConditionalRule] = Field(default_factory=list, max_length=10)
    expected_count: int | None = Field(default=None, ge=1, le=100)
    risk_level: Literal["low", "medium", "high"] = "low"
    source: Literal["deterministic", "llm", "fallback"] = "deterministic"
    notes: list[str] = Field(default_factory=list, max_length=10)

    def to_intent_overrides(self) -> dict[str, Any]:
        """Return intent fields that may influence internal planning only."""
        overrides: dict[str, Any] = {
            "constraints": list(self.hard_constraints),
            "preferences": list(self.preferences),
            "semantic_goal": self.model_dump(mode="json"),
        }
        if self.target_object:
            overrides["target_object"] = self.target_object
        if self.sort_order is not None:
            overrides["sort_order"] = self.sort_order.value
        return overrides
