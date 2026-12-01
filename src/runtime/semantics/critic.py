"""Deterministic task critic for semantic consistency and posture checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.runtime.models import AgentDecision, DecisionType, WorldState
from src.runtime.semantics.models import SemanticGoal


@dataclass
class CriticResult:
    approved: bool
    issues: list[str] = field(default_factory=list)
    suggested_action: dict[str, Any] | None = None


class SemanticCritic:
    """Read-only critic with veto power; it never sends device commands."""

    def review_decision(
        self,
        goal: SemanticGoal,
        decision: AgentDecision,
        world: WorldState,
    ) -> CriticResult:
        issues: list[str] = []
        if decision.decision_type != DecisionType.ACT or decision.step is None:
            return CriticResult(True)

        step = decision.step
        action = str(step.get("action", ""))
        params = step.get("params", {}) or {}
        object_id = str(
            params.get("object_id")
            or params.get("target_object")
            or step.get("target", "")
        )

        if goal.target_object_ids and action in {
            "sort_object",
            "reorient_object",
        }:
            if object_id not in goal.target_object_ids:
                issues.append(
                    f"动作目标 {object_id} 不在已接地目标集合中"
                )

        if (
            goal.require_upright
            and action == "sort_object"
            and object_id in world.objects
        ):
            orientation = str(
                world.objects[object_id].get("orientation", "normal")
            )
            if orientation in {"tilted", "upside_down"}:
                return CriticResult(
                    approved=False,
                    issues=["目标物体姿态异常，必须先翻正"],
                    suggested_action={
                        "step": f"R{step.get('step', '')}",
                        "action": "reorient_object",
                        "target": object_id,
                        "params": {"object_id": object_id},
                        "expected_outcome": "将目标物体调整为正常姿态",
                    },
                )

        return CriticResult(not issues, issues)
