"""Stateful one-step-at-a-time Agent loop.

This module intentionally imports no simulation or communication classes. It
executes every robot action through the existing ActionExecutor adapter, so the
Unity-facing message format and tool implementations remain unchanged.
"""

from __future__ import annotations

import threading
from typing import Any

from memory.short_term import ShortTermMemory
from src.runtime.decision_engine import DecisionEngine
from src.runtime.models import (
    AgentDecision,
    DecisionType,
    GoalSpec,
    RuntimeOutcome,
    StepRecord,
    WorldState,
)
from src.runtime.policy import PolicyEngine
from src.runtime.semantics.conditions import SemanticConditionEngine
from src.runtime.semantics.critic import SemanticCritic
from src.runtime.semantics.models import SemanticGoal
from src.runtime.verifier import StepVerifier


class AgentRuntime:
    """Observe, decide, validate, execute and verify one step at a time."""

    def __init__(
        self,
        memory: ShortTermMemory,
        executor,
        reflector,
        policy: PolicyEngine,
        decision_engine: DecisionEngine | None = None,
        verifier: StepVerifier | None = None,
        semantic_condition_engine: SemanticConditionEngine | None = None,
        semantic_critic: SemanticCritic | None = None,
        max_iterations: int = 30,
        refresh_after_mutation: bool = False,
    ) -> None:
        self.memory = memory
        self.executor = executor
        self.reflector = reflector
        self.policy = policy
        self.decision_engine = decision_engine or DecisionEngine()
        self.verifier = verifier or StepVerifier()
        self.semantic_condition_engine = (
            semantic_condition_engine or SemanticConditionEngine()
        )
        self.semantic_critic = semantic_critic or SemanticCritic()
        self.max_iterations = max(1, int(max_iterations))
        self.refresh_after_mutation = bool(refresh_after_mutation)
        self._interrupt_lock = threading.Lock()
        self._interrupt_reason = ""

    def request_stop(self, reason: str = "用户请求停止") -> None:
        """Thread-safe internal interrupt; no Unity message is sent here."""
        with self._interrupt_lock:
            self._interrupt_reason = reason

    def run(
        self,
        goal: GoalSpec,
        scene_data: dict[str, Any],
    ) -> RuntimeOutcome:
        """Run the current ShortTermMemory plan through the stateful loop."""
        world = WorldState.from_scene(scene_data)
        trace: list[StepRecord] = []
        failed_signatures: set[str] = set()
        policy_observations: dict[str, int] = {}
        decision_observations: dict[str, int] = {}
        force_observation = False
        iterations = 0
        with self._interrupt_lock:
            self._interrupt_reason = ""

        if not self.memory.task_sequence:
            return RuntimeOutcome(
                status="cancelled",
                reason="没有可执行的规划步骤",
                trace=[],
            )

        while iterations < self.max_iterations:
            iterations += 1
            with self._interrupt_lock:
                interrupt_reason = self._interrupt_reason
            if interrupt_reason:
                return self._outcome(
                    "stopped",
                    interrupt_reason,
                    iterations,
                    trace,
                )
            if self.memory.is_complete():
                completion = self.verifier.goal_complete(
                    goal, world, plan_finished=True
                )
                return RuntimeOutcome(
                    status="success" if completion.ok else "partial",
                    reason=completion.reason,
                    iterations=iterations,
                    trace=[item.to_dict() for item in trace],
                )

            budget = self.policy.budget_exceeded(world)
            if not budget.allowed:
                return self._outcome(
                    "stopped", budget.reason, iterations, trace
                )

            step = self.memory.get_current_step()
            current_signature = (
                self.policy.signature(
                    str(step.get("action", "")),
                    step.get("params", {}) or {},
                )
                if step is not None
                else ""
            )
            decision = self.decision_engine.decide(
                goal,
                world,
                step,
                needs_observation=force_observation,
            )
            requested_by_runtime = force_observation
            force_observation = False
            observed_state = world.summary()

            semantic_goal = self._parse_semantic_goal(goal)
            if semantic_goal is not None:
                critic = self.semantic_critic.review_decision(
                    semantic_goal,
                    decision,
                    world,
                )
                if not critic.approved:
                    if critic.suggested_action:
                        self.memory.insert_correction_steps(
                            [critic.suggested_action]
                        )
                        trace.append(StepRecord(
                            iteration=iterations,
                            decision_type="semantic_correction",
                            reason="; ".join(critic.issues),
                            observed_state=observed_state,
                            step=critic.suggested_action,
                            result=None,
                            verification={"approved": False},
                        ))
                        continue
                    return self._outcome(
                        "stopped",
                        "; ".join(critic.issues) or "语义Critic拒绝执行",
                        iterations,
                        trace,
                    )
                decision = self.semantic_condition_engine.adapt_decision(
                    semantic_goal,
                    decision,
                    world,
                )

            if decision.decision_type == DecisionType.FINISH:
                completion = self.verifier.goal_complete(
                    goal, world, self.memory.is_complete()
                )
                return self._outcome(
                    "success" if completion.ok else "partial",
                    completion.reason,
                    iterations,
                    trace,
                )
            if decision.decision_type in {
                DecisionType.CLARIFY,
                DecisionType.STOP,
            }:
                return self._outcome(
                    "stopped",
                    decision.reason,
                    iterations,
                    trace,
                )
            if decision.decision_type == DecisionType.OBSERVE:
                if not requested_by_runtime:
                    attempts = decision_observations.get(
                        current_signature, 0
                    ) + 1
                    decision_observations[current_signature] = attempts
                    if attempts > 1:
                        return self._outcome(
                            "stopped",
                            (
                                "重新观察后当前计划仍无法满足前置条件: "
                                f"{decision.reason}"
                            ),
                            iterations,
                            trace,
                        )
                observation = self._observation_step(iterations)
                result = self.executor.execute_step(observation)
                world.update_from_result(observation, result)
                trace.append(StepRecord(
                    iteration=iterations,
                    decision_type="observe",
                    reason=decision.reason,
                    observed_state=observed_state,
                    step=observation,
                    result=result,
                    verification=self.verifier.verify(
                        goal, world, observation, result
                    ).to_dict(),
                ))
                if not result.get("success"):
                    return self._outcome(
                        "stopped",
                        f"场景观察失败: {result.get('message', '')}",
                        iterations,
                        trace,
                    )
                failed_signatures.clear()
                continue

            if decision.step is None:
                return self._outcome(
                    "stopped",
                    "决策类型为 act，但没有执行步骤",
                    iterations,
                    trace,
                )

            policy_result = self.policy.validate(
                decision,
                world,
                failed_signatures,
            )
            if not policy_result.allowed:
                signature = self.policy.signature(
                    str(decision.step.get("action", "")),
                    decision.step.get("params", {}) or {},
                )
                if (
                    policy_result.failure_type in {
                        "unknown_object",
                        "slot_occupied",
                    }
                    and policy_observations.get(signature, 0) < 1
                ):
                    policy_observations[signature] = (
                        policy_observations.get(signature, 0) + 1
                    )
                    world.no_progress_rounds += 1
                    trace.append(StepRecord(
                        iteration=iterations,
                        decision_type="policy_observe",
                        reason=policy_result.reason,
                        observed_state=observed_state,
                        step=decision.step,
                        result=None,
                        verification={
                            "ok": False,
                            "failure_type": policy_result.failure_type,
                        },
                    ))
                    observation = self._observation_step(iterations)
                    observation_result = self.executor.execute_step(observation)
                    world.update_from_result(observation, observation_result)
                    trace.append(StepRecord(
                        iteration=iterations,
                        decision_type="observe",
                        reason="策略校验要求刷新世界状态",
                        observed_state=observed_state,
                        step=observation,
                        result=observation_result,
                        verification=self.verifier.verify(
                            goal, world, observation, observation_result
                        ).to_dict(),
                    ))
                    if not observation_result.get("success"):
                        return self._outcome(
                            "stopped",
                            (
                                "策略校验需要观察，但场景刷新失败: "
                                f"{observation_result.get('message', '')}"
                            ),
                            iterations,
                            trace,
                        )
                    failed_signatures.clear()
                    continue
                return self._outcome(
                    (
                        "partial"
                        if policy_result.failure_type == "duplicate_failed_action"
                        else "stopped"
                    ),
                    policy_result.reason,
                    iterations,
                    trace,
                )

            step = decision.step
            result = self.executor.execute_step(step)
            world.update_from_result(step, result)
            verification = self.verifier.verify(goal, world, step, result)
            trace.append(StepRecord(
                iteration=iterations,
                decision_type="act",
                reason=decision.reason,
                observed_state=observed_state,
                step=step,
                result=result,
                verification=verification.to_dict(),
            ))

            if result.get("success") and verification.ok:
                self.memory.advance_step()
                decision_observations.pop(current_signature, None)
                failed_signatures.discard(
                    self.policy.signature(
                        str(step.get("action", "")),
                        step.get("params", {}) or {},
                    )
                )
                if step.get("action") in {
                    "get_scene_snapshot",
                    "get_scene_objects",
                } and world.fresh:
                    failed_signatures.clear()
                if str(step.get("step", "")).startswith("C"):
                    failed_signatures.clear()
                world.no_progress_rounds = 0
                if (
                    self.refresh_after_mutation
                    and decision.needs_observation
                ):
                    force_observation = True
                continue

            failed_signatures.add(
                self.policy.signature(
                    str(step.get("action", "")),
                    step.get("params", {}) or {},
                )
            )
            reflection_result = result
            if result.get("success") and not verification.ok:
                reflection_result = {
                    **result,
                    "success": False,
                    "failure_type": (
                        verification.failure_type or "verification_failed"
                    ),
                    "message": verification.reason,
                    "command_success": True,
                }
            reflection = self.reflector.reflect(step, reflection_result)
            if reflection.get("step_status") == "success":
                self.memory.advance_step()
                world.no_progress_rounds = 0
                continue
            if reflection.get("decision") in {
                "safe_stop",
                "human_intervention",
                "clarification_request",
            }:
                return self._outcome(
                    "stopped",
                    str(
                        reflection.get("clarification")
                        or reflection.get("failure_reason")
                        or reflection.get("decision")
                    ),
                    iterations,
                    trace,
                )

            corrections = self.valid_corrections(
                reflection.get("correction_steps", []) or [],
                step,
                world,
                failed_signatures,
            )
            if corrections:
                self.memory.insert_correction_steps(corrections)
                world.no_progress_rounds = 0
                print(
                    f"\n  [Runtime] 插入 {len(corrections)} 个修正步骤，"
                    "进入下一轮决策"
                )
                continue

            world.no_progress_rounds += 1
            if world.no_progress_rounds >= self.policy.max_no_progress_rounds:
                return self._outcome(
                    "partial",
                    "失败后没有可执行的修正方案",
                    iterations,
                    trace,
                )

        return self._outcome(
            "stopped",
            f"执行循环达到上限 {self.max_iterations}",
            iterations,
            trace,
        )

    def valid_corrections(
        self,
        corrections: list[dict[str, Any]],
        failed_step: dict[str, Any],
        world: WorldState,
        failed_signatures: set[str],
    ) -> list[dict[str, Any]]:
        valid = []
        failed_action = str(failed_step.get("action", ""))
        failed_params = failed_step.get("params", {}) or {}
        for correction in corrections[:3]:
            if not isinstance(correction, dict):
                continue
            action = str(correction.get("action", ""))
            params = correction.get("params", {}) or {}
            if action not in self.policy.allowed_actions:
                continue
            if action == failed_action and params == failed_params:
                continue
            decision = AgentDecision(
                decision_type=DecisionType.ACT,
                reason="反思生成的修正步骤",
                step=correction,
            )
            policy_result = self.policy.validate(
                decision, world, failed_signatures
            )
            if policy_result.allowed:
                valid.append(correction)
        return valid

    @staticmethod
    def _observation_step(iteration: int) -> dict[str, Any]:
        return {
            "step": f"O{iteration}",
            "action": "get_scene_snapshot",
            "target": "当前场景",
            "params": {},
            "expected_outcome": "刷新当前世界状态",
        }

    @staticmethod
    def _parse_semantic_goal(goal: GoalSpec) -> SemanticGoal | None:
        if not goal.semantic_goal:
            return None
        try:
            return SemanticGoal.model_validate(goal.semantic_goal)
        except Exception:
            return None

    @staticmethod
    def _outcome(
        status: str,
        reason: str,
        iterations: int,
        trace: list[StepRecord],
    ) -> RuntimeOutcome:
        return RuntimeOutcome(
            status=status,
            reason=reason,
            iterations=iterations,
            trace=[item.to_dict() for item in trace],
        )
