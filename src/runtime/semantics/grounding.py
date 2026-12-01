"""Validate semantic goals against current scene truth."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.runtime.semantics.models import FallbackStrategy, SemanticGoal


_CLASS_ALIASES = {
    "real_cube": {"real_cube", "cube", "方块", "立方体"},
    "cube": {"real_cube", "cube", "方块", "立方体"},
    "螺纹紧固件": {"螺纹紧固件", "紧固件"},
    "ring_flange_part": {"ring_flange_part", "法兰环", "圆环零件"},
}


def target_matches_object(obj: dict[str, Any], target: str) -> bool:
    """Match exact classes plus a small explicit alias table."""
    value = str(target or "").strip().lower()
    if not value:
        return False
    object_class = str(obj.get("class", "")).strip().lower()
    class_id = str(obj.get("class_id", "")).strip().lower()
    if value in {object_class, class_id}:
        return True
    expected_aliases = _CLASS_ALIASES.get(value, {value})
    object_aliases = _CLASS_ALIASES.get(object_class, {object_class})
    return bool(expected_aliases & object_aliases)


@dataclass
class GroundingResult:
    valid: bool
    goal: SemanticGoal
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class GroundingValidator:
    """Fail closed when object ids or scene references cannot be proved."""

    def validate(
        self,
        goal: SemanticGoal,
        scene_data: dict[str, Any],
    ) -> GroundingResult:
        objects = scene_data.get("objects", []) or []
        valid_ids = {
            str(obj.get("id"))
            for obj in objects
            if obj.get("id") is not None
        }
        errors: list[str] = []
        warnings: list[str] = []

        if any("多轮指代目标不唯一" in item for item in goal.unknowns):
            errors.append("多轮指代目标不唯一，无法安全选择唯一物体")

        invalid_ids = set(goal.target_object_ids) - valid_ids
        if invalid_ids:
            errors.append(
                "目标物体不在当前场景: "
                + ", ".join(sorted(invalid_ids))
            )

        if goal.target_object and not goal.target_object_ids:
            matches = [
                str(obj.get("id"))
                for obj in objects
                if obj.get("id") is not None
                and target_matches_object(obj, goal.target_object)
            ]
            if matches:
                goal = goal.model_copy(
                    update={"target_object_ids": sorted(matches)[:20]}
                )
            elif goal.intent not in {
                "generate_scene",
                "reset_robot",
                "reset_scene",
                "query",
                "capture_keyframe",
            }:
                errors.append(
                    f"当前场景中找不到目标类别 {goal.target_object}"
                )

        layout = (
            (scene_data.get("scene_info", {}) or {}).get("bin_layout", {}) or {}
        )
        if (
            goal.fallback_strategy == FallbackStrategy.NEXT_FREE_SLOT
            and not layout
        ):
            warnings.append("缺少料箱布局，无法提前确认备用格位")
        if goal.fallback_slot is not None and layout:
            rows = int(layout.get("rows", 0) or 0)
            cols = int(layout.get("columns", 0) or 0)
            if rows and cols and not (
                1 <= goal.fallback_slot.row <= rows
                and 1 <= goal.fallback_slot.col <= cols
            ):
                errors.append(
                    "备用格位越界: "
                    f"{goal.fallback_slot.row}:{goal.fallback_slot.col}"
                )

        return GroundingResult(
            valid=not errors,
            goal=goal,
            errors=errors,
            warnings=warnings,
        )
