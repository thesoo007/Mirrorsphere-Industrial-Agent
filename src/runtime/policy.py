"""Deterministic validation for every runtime decision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from src.runtime.models import AgentDecision, DecisionType, WorldState


@dataclass(frozen=True)
class PolicyResult:
    allowed: bool
    reason: str = ""
    failure_type: str = ""


class PolicyEngine:
    """Reject invalid or unsafe decisions before they reach existing tools."""

    def __init__(
        self,
        allowed_actions: Iterable[str],
        max_consecutive_failures: int = 3,
        max_no_progress_rounds: int = 2,
    ) -> None:
        self.allowed_actions = set(allowed_actions)
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self.max_no_progress_rounds = max(1, int(max_no_progress_rounds))

    def validate(
        self,
        decision: AgentDecision,
        world: WorldState,
        failed_signatures: set[str],
    ) -> PolicyResult:
        if decision.decision_type != DecisionType.ACT:
            return PolicyResult(True)
        if decision.step is None:
            return PolicyResult(False, "act 决策缺少执行步骤", "invalid_decision")

        step = decision.step
        action = str(step.get("action", ""))
        params = step.get("params") or {}
        if action not in self.allowed_actions:
            return PolicyResult(
                False,
                f"动作 {action} 不在当前 Agent 能力清单中",
                "unknown_action",
            )
        if not isinstance(params, dict):
            return PolicyResult(False, "动作参数必须是 dict", "invalid_params")

        signature = self.signature(action, params)
        if signature in failed_signatures:
            return PolicyResult(
                False,
                "拒绝重复执行已经明确失败的相同动作和参数",
                "duplicate_failed_action",
            )

        object_id = (
            params.get("object_id")
            or params.get("target_object")
            or step.get("target")
        )
        object_actions = {
            "sort_object",
            "reorient_object",
        }
        if (
            action in object_actions
            and object_id
            and world.objects
            and not world.object_exists(object_id)
            and str(object_id) not in world.completed_objects
        ):
            return PolicyResult(
                False,
                f"目标 {object_id} 不在当前 Agent 世界状态中",
                "unknown_object",
            )

        if action == "sort_object":
            slot = params.get("target_slot")
            if not isinstance(slot, dict):
                return PolicyResult(
                    False,
                    "sort_object 缺少 target_slot",
                    "invalid_params",
                )
            try:
                row, col = int(slot["row"]), int(slot["col"])
            except (KeyError, TypeError, ValueError):
                return PolicyResult(
                    False,
                    "target_slot 必须包含有效 row/col",
                    "invalid_params",
                )
            rows = world.bin_layout.get("rows")
            cols = world.bin_layout.get("columns")
            if rows is not None and cols is not None:
                if not (1 <= row <= int(rows) and 1 <= col <= int(cols)):
                    return PolicyResult(
                        False,
                        f"目标格位 {row}:{col} 越界",
                        "target_slot_invalid",
                    )
            if (row, col) in world.occupied_slots:
                return PolicyResult(
                    False,
                    f"目标格位 {row}:{col} 已被占用",
                    "slot_occupied",
                )

        return PolicyResult(True)

    def budget_exceeded(self, world: WorldState) -> PolicyResult:
        if world.consecutive_failures >= self.max_consecutive_failures:
            return PolicyResult(
                False,
                f"连续失败达到上限 {self.max_consecutive_failures}",
                "max_consecutive_failures",
            )
        if world.no_progress_rounds >= self.max_no_progress_rounds:
            return PolicyResult(
                False,
                f"连续无进展达到上限 {self.max_no_progress_rounds}",
                "max_no_progress_rounds",
            )
        return PolicyResult(True)

    @staticmethod
    def signature(action: str, params: dict[str, Any]) -> str:
        import json

        return action + ":" + json.dumps(
            params,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
