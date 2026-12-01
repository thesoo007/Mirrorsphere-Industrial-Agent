"""Single-step decision engine for the stateful runtime.

The initial implementation follows the current Planner sequence while checking
the live Agent world view before each action. Custom providers can be injected
later without changing execution or Unity adapters.
"""

from __future__ import annotations

from typing import Any, Callable

from src.runtime.models import AgentDecision, DecisionType, GoalSpec, WorldState


DecisionProvider = Callable[
    [GoalSpec, WorldState, dict[str, Any] | None],
    AgentDecision | None,
]


class DecisionEngine:
    def __init__(self, provider: DecisionProvider | None = None) -> None:
        self.provider = provider

    def decide(
        self,
        goal: GoalSpec,
        world: WorldState,
        next_plan_step: dict[str, Any] | None,
        needs_observation: bool = False,
    ) -> AgentDecision:
        if needs_observation:
            return AgentDecision(
                decision_type=DecisionType.OBSERVE,
                reason="执行状态已变化，需要重新观察当前世界状态",
                needs_observation=True,
            )

        if next_plan_step is None:
            return AgentDecision(
                decision_type=DecisionType.FINISH,
                reason="当前任务序列已执行完毕",
            )

        if self.provider is not None:
            custom = self.provider(goal, world, next_plan_step)
            if custom is not None:
                return custom

        action = str(next_plan_step.get("action", ""))
        params = next_plan_step.get("params", {}) or {}
        object_id = (
            params.get("object_id")
            or params.get("target_object")
            or next_plan_step.get("target")
        )
        if (
            action in {"sort_object", "reorient_object"}
            and object_id
            and world.objects
            and not world.object_exists(object_id)
            and str(object_id) not in world.completed_objects
        ):
            return AgentDecision(
                decision_type=DecisionType.OBSERVE,
                reason=f"计划目标 {object_id} 不在已知世界状态中，先重新观察",
                needs_observation=True,
            )

        return AgentDecision(
            decision_type=DecisionType.ACT,
            reason=(
                "从当前计划选择下一步；"
                f"当前动作 {action} 与最新世界状态不冲突"
            ),
            step={
                **next_plan_step,
                "params": dict(params),
            },
            expected_effect=str(next_plan_step.get("expected_outcome", "")),
            needs_observation=action in {
                "generate_scene",
                "reset_scene",
                "reset_robot",
                "sort_object",
                "reorient_object",
                "start_batch_sorting",
            },
        )
