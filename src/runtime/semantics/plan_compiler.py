"""Compile semantic goal requirements into existing action-step dictionaries."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from src.runtime.semantics.models import SemanticGoal


class SemanticPlanCompiler:
    """Add deterministic preparation steps without introducing new actions."""

    def compile(
        self,
        steps: list[dict[str, Any]],
        goal: SemanticGoal,
        scene_data: dict[str, Any],
    ) -> list[dict[str, Any]]:
        objects = {
            str(obj.get("id")): obj
            for obj in scene_data.get("objects", []) or []
            if obj.get("id") is not None
        }
        compiled: list[dict[str, Any]] = []
        correction_index = 0
        for step in deepcopy(steps):
            action = str(step.get("action", ""))
            params = step.get("params", {}) or {}
            object_id = str(
                params.get("object_id")
                or params.get("target_object")
                or step.get("target", "")
            )
            if (
                goal.require_upright
                and action == "sort_object"
                and object_id in objects
                and str(objects[object_id].get("orientation", "normal"))
                in {"tilted", "upside_down"}
            ):
                already_reoriented = any(
                    item.get("action") == "reorient_object"
                    and (
                        (item.get("params") or {}).get("object_id")
                        == object_id
                    )
                    for item in compiled[-3:]
                )
                if not already_reoriented:
                    correction_index += 1
                    compiled.append({
                        "step": f"S{correction_index}",
                        "action": "reorient_object",
                        "target": object_id,
                        "params": {"object_id": object_id},
                        "expected_outcome": "将物体调整为正常姿态",
                        "reason": "语义目标要求正常姿态",
                    })
            compiled.append(step)
        return compiled
