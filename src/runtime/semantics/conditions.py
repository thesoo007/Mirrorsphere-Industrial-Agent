"""Deterministic execution of the bounded semantic condition language."""

from __future__ import annotations


from src.runtime.models import AgentDecision, DecisionType, WorldState
from src.runtime.semantics.models import (
    ConditionalAction,
    ConditionalTrigger,
    FallbackStrategy,
    SemanticGoal,
)


class SemanticConditionEngine:
    """Adapt a proposed decision using explicit, whitelisted conditions."""

    def adapt_decision(
        self,
        goal: SemanticGoal,
        decision: AgentDecision,
        world: WorldState,
    ) -> AgentDecision:
        if decision.decision_type != DecisionType.ACT or decision.step is None:
            return decision
        step = decision.step
        if step.get("action") != "sort_object":
            return decision

        params = dict(step.get("params", {}) or {})
        slot = params.get("target_slot") or {}
        if not isinstance(slot, dict):
            return decision
        try:
            requested = (int(slot["row"]), int(slot["col"]))
        except (KeyError, TypeError, ValueError):
            return decision

        if requested not in world.occupied_slots:
            return decision
        rules = {
            rule.trigger: rule.action
            for rule in goal.conditions
        }
        action = rules.get(ConditionalTrigger.TARGET_SLOT_OCCUPIED)
        if (
            action is None
            and goal.fallback_strategy == FallbackStrategy.NEXT_FREE_SLOT
        ):
            action = ConditionalAction.NEXT_FREE_SLOT

        if action == ConditionalAction.NEXT_FREE_SLOT:
            replacement = None
            if goal.fallback_slot is not None:
                candidate = (
                    goal.fallback_slot.row,
                    goal.fallback_slot.col,
                )
                if candidate not in world.occupied_slots:
                    replacement = candidate
            if replacement is None:
                replacement = self._next_free_slot(world, requested)
            if replacement is None:
                return AgentDecision(
                    decision_type=DecisionType.STOP,
                    reason="目标格位已占用且没有其他空闲格位",
                    fallback_used=True,
                )
            adapted = {
                **step,
                "params": {
                    **params,
                    "target_slot": {
                        "row": replacement[0],
                        "col": replacement[1],
                    },
                },
                "expected_outcome": (
                    f"目标格位占用，改放到第{replacement[0]}排"
                    f"第{replacement[1]}列"
                ),
            }
            return AgentDecision(
                decision_type=DecisionType.ACT,
                reason=(
                    f"按确定性条件从占用格位 "
                    f"{requested[0]}:{requested[1]} 改选下一个空闲格位"
                ),
                step=adapted,
                expected_effect=str(adapted["expected_outcome"]),
                needs_observation=decision.needs_observation,
                fallback_used=True,
            )
        if action == ConditionalAction.REOBSERVE:
            return AgentDecision(
                decision_type=DecisionType.OBSERVE,
                reason="目标格位占用，按条件规则重新观察场景",
                needs_observation=True,
                fallback_used=True,
            )
        if action == ConditionalAction.CLARIFY:
            return AgentDecision(
                decision_type=DecisionType.CLARIFY,
                reason="目标格位占用，需要用户确认替代格位",
                fallback_used=True,
            )
        if action == ConditionalAction.STOP:
            return AgentDecision(
                decision_type=DecisionType.STOP,
                reason="目标格位占用，按任务条件停止",
                fallback_used=True,
            )
        return decision

    @staticmethod
    def _next_free_slot(
        world: WorldState,
        requested: tuple[int, int],
    ) -> tuple[int, int] | None:
        rows = int(world.bin_layout.get("rows", 0) or 0)
        cols = int(world.bin_layout.get("columns", 0) or 0)
        if rows <= 0 or cols <= 0:
            return None
        start = (requested[0] - 1) * cols + (requested[1] - 1)
        for offset in range(1, rows * cols):
            index = (start + offset) % (rows * cols)
            candidate = (index // cols + 1, index % cols + 1)
            if candidate not in world.occupied_slots:
                return candidate
        return None
