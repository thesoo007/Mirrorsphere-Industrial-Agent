"""Step-level industrial control graph built with LangGraph.

This is the scheme-C runtime. The graph owns the control loop, while all
device operations still pass through the existing ActionExecutor, PolicyEngine,
tool registry, and Unity adapter.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import threading
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.runtime.models import (
    AgentDecision,
    DecisionType,
    GoalSpec,
    RuntimeOutcome,
    StepRecord,
    WorldState,
)
from src.runtime.semantics.models import SemanticGoal


class ControlGraphState(TypedDict, total=False):
    task_id: str
    goal_data: dict[str, Any]
    scene_data: dict[str, Any]
    plan: list[dict[str, Any]]
    current_step_index: int
    world: dict[str, Any]
    trace: list[dict[str, Any]]
    graph_trace: list[dict[str, Any]]
    action_journal: list[dict[str, Any]]
    failed_signatures: list[str]
    policy_observations: dict[str, int]
    decision_observations: dict[str, int]
    force_observation: bool
    iterations: int
    current_signature: str
    requested_by_runtime: bool
    observed_state: dict[str, Any]
    decision: dict[str, Any]
    semantic_route: str
    decision_route: str
    observe_route: str
    policy_route: str
    action_route: str
    failure_route: str
    action_status: str
    action_key: str
    result: dict[str, Any]
    verification: dict[str, Any]
    reflection: dict[str, Any]
    outcome: dict[str, Any]
    phase: str


def _world_to_data(world: WorldState) -> dict[str, Any]:
    data = asdict(world)
    data["occupied_slots"] = [
        {"row": int(row), "col": int(col)}
        for row, col in sorted(world.occupied_slots)
    ]
    return data


def _world_from_data(data: dict[str, Any] | None) -> WorldState:
    raw = dict(data or {})
    slots = raw.pop("occupied_slots", []) or []
    world = WorldState(**raw)
    world.occupied_slots = {
        (int(item.get("row")), int(item.get("col")))
        for item in slots
        if isinstance(item, dict)
        and item.get("row") is not None
        and item.get("col") is not None
    }
    return world


def _decision_to_data(decision: AgentDecision) -> dict[str, Any]:
    return {
        "decision_type": decision.decision_type.value,
        "reason": decision.reason,
        "step": deepcopy(decision.step),
        "expected_effect": decision.expected_effect,
        "needs_observation": decision.needs_observation,
        "fallback_used": decision.fallback_used,
    }


def _decision_from_data(data: dict[str, Any] | None) -> AgentDecision:
    raw = data or {}
    return AgentDecision(
        decision_type=DecisionType(str(raw.get("decision_type", "stop"))),
        reason=str(raw.get("reason", "")),
        step=deepcopy(raw.get("step")),
        expected_effect=str(raw.get("expected_effect", "")),
        needs_observation=bool(raw.get("needs_observation", False)),
        fallback_used=bool(raw.get("fallback_used", False)),
    )


def _outcome_data(
    status: str,
    reason: str,
    iterations: int,
    trace: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "iterations": iterations,
        "trace": list(trace),
    }


class AgentControlGraphRuntime:
    """Run the industrial control loop as a LangGraph step workflow."""

    engine_name = "langgraph-step-graph"

    def __init__(
        self,
        core_runtime: Any,
        *,
        use_checkpointer: bool = True,
    ) -> None:
        self.core_runtime = core_runtime
        self.memory = core_runtime.memory
        self.executor = core_runtime.executor
        self.reflector = core_runtime.reflector
        self.policy = core_runtime.policy
        self.decision_engine = core_runtime.decision_engine
        self.verifier = core_runtime.verifier
        self.semantic_condition_engine = (
            core_runtime.semantic_condition_engine
        )
        self.semantic_critic = core_runtime.semantic_critic
        self.max_iterations = core_runtime.max_iterations
        self.refresh_after_mutation = core_runtime.refresh_after_mutation
        self.last_graph_metadata: dict[str, Any] = {}
        self._interrupt_lock = threading.Lock()
        self._interrupt_reason = ""
        self._checkpointer = MemorySaver() if use_checkpointer else None
        self._workflow = self._build_workflow()
        self._compiled = self._workflow.compile(
            checkpointer=self._checkpointer
        )

    def _build_workflow(self) -> StateGraph:
        workflow = StateGraph(ControlGraphState)
        workflow.add_node("prepare", self._prepare)
        workflow.add_node("iteration_guard", self._iteration_guard)
        workflow.add_node("decide", self._decide)
        workflow.add_node("semantic_review", self._semantic_review)
        workflow.add_node("condition_adapt", self._condition_adapt)
        workflow.add_node("goal_finish", self._goal_finish)
        workflow.add_node("stop_decision", self._stop_decision)
        workflow.add_node("observe", self._observe)
        workflow.add_node("policy_check", self._policy_check)
        workflow.add_node("policy_observe", self._policy_observe)
        workflow.add_node("action_journal", self._action_journal)
        workflow.add_node("execute_action", self._execute_action)
        workflow.add_node("verify_action", self._verify_action)
        workflow.add_node("handle_success", self._handle_success)
        workflow.add_node("handle_failure", self._handle_failure)
        workflow.add_node("finalize", self._finalize)

        workflow.add_edge(START, "prepare")
        workflow.add_conditional_edges(
            "prepare",
            self._route_prepared,
            {"continue": "iteration_guard", "finalize": "finalize"},
        )
        workflow.add_conditional_edges(
            "iteration_guard",
            self._route_guard,
            {"continue": "decide", "finalize": "finalize"},
        )
        workflow.add_edge("decide", "semantic_review")
        workflow.add_conditional_edges(
            "semantic_review",
            self._route_semantic_review,
            {
                "approved": "condition_adapt",
                "correction": "iteration_guard",
                "stop": "finalize",
            },
        )
        workflow.add_conditional_edges(
            "condition_adapt",
            self._route_decided_decision,
            {
                "policy": "policy_check",
                "observe": "observe",
                "goal": "goal_finish",
                "stop": "stop_decision",
            },
        )
        workflow.add_edge("goal_finish", "finalize")
        workflow.add_edge("stop_decision", "finalize")
        workflow.add_conditional_edges(
            "observe",
            self._route_observe,
            {"continue": "iteration_guard", "finalize": "finalize"},
        )
        workflow.add_conditional_edges(
            "policy_check",
            self._route_policy,
            {
                "execute": "action_journal",
                "observe": "policy_observe",
                "finalize": "finalize",
            },
        )
        workflow.add_conditional_edges(
            "policy_observe",
            self._route_observe,
            {"continue": "iteration_guard", "finalize": "finalize"},
        )
        workflow.add_edge("action_journal", "execute_action")
        workflow.add_edge("execute_action", "verify_action")
        workflow.add_conditional_edges(
            "verify_action",
            self._route_action,
            {
                "success": "handle_success",
                "failure": "handle_failure",
            },
        )
        workflow.add_edge("handle_success", "iteration_guard")
        workflow.add_conditional_edges(
            "handle_failure",
            self._route_failure,
            {"continue": "iteration_guard", "finalize": "finalize"},
        )
        workflow.add_edge("finalize", END)
        return workflow

    @staticmethod
    def _trace(
        state: ControlGraphState,
        node: str,
        status: str = "ok",
        **fields: Any,
    ) -> list[dict[str, Any]]:
        trace = list(state.get("graph_trace", []) or [])
        trace.append({
            "node": node,
            "status": status,
            **fields,
        })
        return trace

    def _sync_memory(
        self,
        plan: list[dict[str, Any]],
        current_step_index: int,
    ) -> None:
        self.memory.task_sequence = deepcopy(plan)
        self.memory.current_step_index = int(current_step_index)

    @staticmethod
    def _goal(state: ControlGraphState) -> GoalSpec:
        return GoalSpec(**(state.get("goal_data") or {}))

    @staticmethod
    def _semantic_goal(goal: GoalSpec) -> SemanticGoal | None:
        if not goal.semantic_goal:
            return None
        try:
            return SemanticGoal.model_validate(goal.semantic_goal)
        except Exception:
            return None

    @staticmethod
    def _observation_step(iteration: int) -> dict[str, Any]:
        return {
            "step": f"O{iteration}",
            "action": "get_scene_snapshot",
            "target": "当前场景",
            "params": {},
            "expected_outcome": "刷新当前世界状态",
        }

    def _prepare(self, state: ControlGraphState) -> dict[str, Any]:
        plan = deepcopy(
            state.get("plan") or self.memory.task_sequence
        )
        current_step_index = int(
            state.get("current_step_index", self.memory.current_step_index)
            or 0
        )
        graph_trace = self._trace(
            state,
            "prepare",
            plan_steps=len(plan),
        )
        if not plan:
            return {
                "plan": [],
                "current_step_index": 0,
                "iterations": 0,
                "phase": "cancelled",
                "outcome": _outcome_data(
                    "cancelled",
                    "没有可执行的规划步骤",
                    0,
                    [],
                ),
                "graph_trace": graph_trace,
            }
        world = WorldState.from_scene(state.get("scene_data") or {})
        self._sync_memory(plan, current_step_index)
        return {
            "plan": plan,
            "current_step_index": current_step_index,
            "world": _world_to_data(world),
            "trace": [],
            "action_journal": [],
            "failed_signatures": [],
            "policy_observations": {},
            "decision_observations": {},
            "force_observation": False,
            "iterations": 0,
            "outcome": {},
            "action_status": "idle",
            "phase": "prepared",
            "graph_trace": graph_trace,
        }

    @staticmethod
    def _route_prepared(state: ControlGraphState) -> str:
        return "finalize" if state.get("outcome") else "continue"

    def _iteration_guard(
        self,
        state: ControlGraphState,
    ) -> dict[str, Any]:
        iterations = int(state.get("iterations", 0) or 0)
        if iterations >= self.max_iterations:
            outcome = _outcome_data(
                "stopped",
                f"执行循环达到上限 {self.max_iterations}",
                iterations,
                list(state.get("trace", []) or []),
            )
            return {
                "outcome": outcome,
                "phase": "stopped",
                "graph_trace": self._trace(
                    state,
                    "iteration_guard",
                    outcome_status="stopped",
                    iterations=iterations,
                ),
            }

        iterations += 1
        graph_trace = self._trace(
            state,
            "iteration_guard",
            iterations=iterations,
        )
        with self._interrupt_lock:
            interrupt_reason = self._interrupt_reason
        if interrupt_reason:
            return {
                "iterations": iterations,
                "outcome": _outcome_data(
                    "stopped",
                    interrupt_reason,
                    iterations,
                    list(state.get("trace", []) or []),
                ),
                "phase": "stopped",
                "graph_trace": graph_trace,
            }

        plan = list(state.get("plan", []) or [])
        current_step_index = int(state.get("current_step_index", 0) or 0)
        if current_step_index >= len(plan):
            goal = self._goal(state)
            world = _world_from_data(state.get("world"))
            completion = self.verifier.goal_complete(
                goal,
                world,
                plan_finished=True,
            )
            return {
                "iterations": iterations,
                "outcome": _outcome_data(
                    "success" if completion.ok else "partial",
                    completion.reason,
                    iterations,
                    list(state.get("trace", []) or []),
                ),
                "phase": "completed",
                "graph_trace": graph_trace,
            }

        world = _world_from_data(state.get("world"))
        budget = self.policy.budget_exceeded(world)
        if not budget.allowed:
            return {
                "iterations": iterations,
                "outcome": _outcome_data(
                    "stopped",
                    budget.reason,
                    iterations,
                    list(state.get("trace", []) or []),
                ),
                "phase": "stopped",
                "graph_trace": graph_trace,
            }
        return {
            "iterations": iterations,
            "phase": "deciding",
            "graph_trace": graph_trace,
        }

    @staticmethod
    def _route_guard(state: ControlGraphState) -> str:
        return "finalize" if state.get("outcome") else "continue"

    def _decide(self, state: ControlGraphState) -> dict[str, Any]:
        plan = list(state.get("plan", []) or [])
        current_step_index = int(state.get("current_step_index", 0) or 0)
        step = (
            plan[current_step_index]
            if current_step_index < len(plan)
            else None
        )
        current_signature = (
            self.policy.signature(
                str(step.get("action", "")),
                step.get("params", {}) or {},
            )
            if step is not None
            else ""
        )
        world = _world_from_data(state.get("world"))
        requested_by_runtime = bool(state.get("force_observation", False))
        decision = self.decision_engine.decide(
            self._goal(state),
            world,
            step,
            needs_observation=requested_by_runtime,
        )
        return {
            "decision": _decision_to_data(decision),
            "current_signature": current_signature,
            "requested_by_runtime": requested_by_runtime,
            "force_observation": False,
            "observed_state": world.summary(),
            "phase": "decision_ready",
            "graph_trace": self._trace(
                state,
                "decide",
                decision_type=decision.decision_type.value,
            ),
        }

    def _semantic_review(
        self,
        state: ControlGraphState,
    ) -> dict[str, Any]:
        goal = self._goal(state)
        semantic_goal = self._semantic_goal(goal)
        if semantic_goal is None:
            return {
                "semantic_route": "approved",
                "phase": "semantic_approved",
                "graph_trace": self._trace(
                    state,
                    "semantic_review",
                    decision="approved_without_semantic_goal",
                ),
            }

        decision = _decision_from_data(state.get("decision"))
        world = _world_from_data(state.get("world"))
        critic = self.semantic_critic.review_decision(
            semantic_goal,
            decision,
            world,
        )
        if critic.approved:
            return {
                "semantic_route": "approved",
                "phase": "semantic_approved",
                "graph_trace": self._trace(
                    state,
                    "semantic_review",
                    decision="approved",
                ),
            }
        if critic.suggested_action:
            plan = deepcopy(state.get("plan", []) or [])
            current_step_index = int(state.get("current_step_index", 0) or 0)
            plan.insert(current_step_index, critic.suggested_action)
            self._sync_memory(plan, current_step_index)
            trace = list(state.get("trace", []) or [])
            trace.append(StepRecord(
                iteration=int(state.get("iterations", 0) or 0),
                decision_type="semantic_correction",
                reason="; ".join(critic.issues),
                observed_state=dict(state.get("observed_state", {}) or {}),
                step=critic.suggested_action,
                result=None,
                verification={"approved": False},
            ).to_dict())
            return {
                "plan": plan,
                "trace": trace,
                "semantic_route": "correction",
                "phase": "semantic_correction",
                "graph_trace": self._trace(
                    state,
                    "semantic_review",
                    decision="correction",
                ),
            }
        iterations = int(state.get("iterations", 0) or 0)
        return {
            "semantic_route": "stop",
            "outcome": _outcome_data(
                "stopped",
                "; ".join(critic.issues) or "语义Critic拒绝执行",
                iterations,
                list(state.get("trace", []) or []),
            ),
            "phase": "stopped",
            "graph_trace": self._trace(
                state,
                "semantic_review",
                status="rejected",
                decision="stop",
            ),
        }

    @staticmethod
    def _route_semantic_review(state: ControlGraphState) -> str:
        return str(state.get("semantic_route", "stop"))

    def _condition_adapt(
        self,
        state: ControlGraphState,
    ) -> dict[str, Any]:
        decision = _decision_from_data(state.get("decision"))
        semantic_goal = self._semantic_goal(self._goal(state))
        if semantic_goal is not None:
            decision = self.semantic_condition_engine.adapt_decision(
                semantic_goal,
                decision,
                _world_from_data(state.get("world")),
            )
        return {
            "decision": _decision_to_data(decision),
            "phase": "condition_adapted",
            "graph_trace": self._trace(
                state,
                "condition_adapt",
                decision_type=decision.decision_type.value,
            ),
        }

    def _route_decided_decision(
        self,
        state: ControlGraphState,
    ) -> str:
        decision = _decision_from_data(state.get("decision"))
        if decision.decision_type == DecisionType.FINISH:
            return "goal"
        if decision.decision_type in {DecisionType.CLARIFY, DecisionType.STOP}:
            return "stop"
        if decision.decision_type == DecisionType.OBSERVE:
            return "observe"
        if decision.decision_type == DecisionType.ACT and decision.step is not None:
            return "policy"
        return "stop"

    def _goal_finish(self, state: ControlGraphState) -> dict[str, Any]:
        plan = list(state.get("plan", []) or [])
        current_step_index = int(state.get("current_step_index", 0) or 0)
        completion = self.verifier.goal_complete(
            self._goal(state),
            _world_from_data(state.get("world")),
            plan_finished=current_step_index >= len(plan),
        )
        iterations = int(state.get("iterations", 0) or 0)
        return {
            "outcome": _outcome_data(
                "success" if completion.ok else "partial",
                completion.reason,
                iterations,
                list(state.get("trace", []) or []),
            ),
            "phase": "completed",
            "graph_trace": self._trace(
                state,
                "goal_finish",
                outcome_status="success" if completion.ok else "partial",
            ),
        }

    def _stop_decision(self, state: ControlGraphState) -> dict[str, Any]:
        decision = _decision_from_data(state.get("decision"))
        iterations = int(state.get("iterations", 0) or 0)
        return {
            "outcome": _outcome_data(
                "stopped",
                decision.reason,
                iterations,
                list(state.get("trace", []) or []),
            ),
            "phase": "stopped",
            "graph_trace": self._trace(
                state,
                "stop_decision",
                reason=decision.reason,
            ),
        }

    def _run_observation(
        self,
        state: ControlGraphState,
        node: str,
        reason: str,
    ) -> dict[str, Any]:
        iterations = int(state.get("iterations", 0) or 0)
        observation = self._observation_step(iterations)
        self._sync_memory(
            list(state.get("plan", []) or []),
            int(state.get("current_step_index", 0) or 0),
        )
        try:
            result = self.executor.execute_step(observation)
        except Exception as exc:
            result = {
                "success": False,
                "message": str(exc),
                "failure_type": "adapter_exception",
            }
        world = _world_from_data(state.get("world"))
        world.update_from_result(observation, result)
        verification = self.verifier.verify(
            self._goal(state),
            world,
            observation,
            result,
        )
        trace = list(state.get("trace", []) or [])
        trace.append(StepRecord(
            iteration=iterations,
            decision_type="observe",
            reason=reason,
            observed_state=dict(state.get("observed_state", {}) or {}),
            step=observation,
            result=result,
            verification=verification.to_dict(),
        ).to_dict())
        graph_trace = self._trace(
            state,
            node,
            status="ok" if result.get("success") else "error",
        )
        if not result.get("success"):
            return {
                "result": result,
                "world": _world_to_data(world),
                "trace": trace,
                "observe_route": "finalize",
                "outcome": _outcome_data(
                    "stopped",
                    f"场景观察失败: {result.get('message', '')}",
                    iterations,
                    trace,
                ),
                "phase": "stopped",
                "graph_trace": graph_trace,
            }
        failed_signatures: list[str] = []
        return {
            "result": result,
            "world": _world_to_data(world),
            "trace": trace,
            "failed_signatures": failed_signatures,
            "observe_route": "continue",
            "phase": "observed",
            "graph_trace": graph_trace,
        }

    def _observe(self, state: ControlGraphState) -> dict[str, Any]:
        decision = _decision_from_data(state.get("decision"))
        requested_by_runtime = bool(
            state.get("requested_by_runtime", False)
        )
        decision_observations = dict(
            state.get("decision_observations", {}) or {}
        )
        signature = str(state.get("current_signature", ""))
        if not requested_by_runtime:
            attempts = decision_observations.get(signature, 0) + 1
            decision_observations[signature] = attempts
            if attempts > 1:
                iterations = int(state.get("iterations", 0) or 0)
                return {
                    "decision_observations": decision_observations,
                    "observe_route": "finalize",
                    "outcome": _outcome_data(
                        "stopped",
                        "重新观察后当前计划仍无法满足前置条件: "
                        f"{decision.reason}",
                        iterations,
                        list(state.get("trace", []) or []),
                    ),
                    "phase": "stopped",
                    "graph_trace": self._trace(
                        state,
                        "observe",
                        status="rejected",
                    ),
                }
        updated = self._run_observation(state, "observe", decision.reason)
        updated["decision_observations"] = decision_observations
        return updated

    @staticmethod
    def _route_observe(state: ControlGraphState) -> str:
        return str(state.get("observe_route", "finalize"))

    def _policy_check(self, state: ControlGraphState) -> dict[str, Any]:
        decision = _decision_from_data(state.get("decision"))
        world = _world_from_data(state.get("world"))
        failed_signatures = set(state.get("failed_signatures", []) or [])
        policy_result = self.policy.validate(
            decision,
            world,
            failed_signatures,
        )
        iterations = int(state.get("iterations", 0) or 0)
        if policy_result.allowed:
            return {
                "policy_route": "execute",
                "phase": "policy_approved",
                "graph_trace": self._trace(
                    state,
                    "policy_check",
                    decision="allowed",
                ),
            }

        step = decision.step or {}
        signature = self.policy.signature(
            str(step.get("action", "")),
            step.get("params", {}) or {},
        )
        policy_observations = dict(
            state.get("policy_observations", {}) or {}
        )
        if (
            policy_result.failure_type in {"unknown_object", "slot_occupied"}
            and policy_observations.get(signature, 0) < 1
        ):
            policy_observations[signature] = (
                policy_observations.get(signature, 0) + 1
            )
            world.no_progress_rounds += 1
            trace = list(state.get("trace", []) or [])
            trace.append(StepRecord(
                iteration=iterations,
                decision_type="policy_observe",
                reason=policy_result.reason,
                observed_state=dict(state.get("observed_state", {}) or {}),
                step=decision.step,
                result=None,
                verification={
                    "ok": False,
                    "failure_type": policy_result.failure_type,
                },
            ).to_dict())
            return {
                "policy_observations": policy_observations,
                "world": _world_to_data(world),
                "trace": trace,
                "policy_route": "observe",
                "phase": "policy_observe",
                "graph_trace": self._trace(
                    state,
                    "policy_check",
                    decision="reobserve",
                    failure_type=policy_result.failure_type,
                ),
            }

        status = (
            "partial"
            if policy_result.failure_type == "duplicate_failed_action"
            else "stopped"
        )
        return {
            "policy_route": "finalize",
            "outcome": _outcome_data(
                status,
                policy_result.reason,
                iterations,
                list(state.get("trace", []) or []),
            ),
            "phase": status,
            "graph_trace": self._trace(
                state,
                "policy_check",
                status="rejected",
                failure_type=policy_result.failure_type,
            ),
        }

    @staticmethod
    def _route_policy(state: ControlGraphState) -> str:
        return str(state.get("policy_route", "finalize"))

    def _policy_observe(self, state: ControlGraphState) -> dict[str, Any]:
        updated = self._run_observation(
            state,
            "policy_observe",
            "策略校验要求刷新世界状态",
        )
        if updated.get("observe_route") == "finalize":
            updated["outcome"] = _outcome_data(
                "stopped",
                "策略校验需要观测，但场景刷新失败: "
                f"{(updated.get('result') or {}).get('message', '')}",
                int(state.get("iterations", 0) or 0),
                list(updated.get("trace", []) or []),
            )
        return updated

    def _action_journal(
        self,
        state: ControlGraphState,
    ) -> dict[str, Any]:
        decision = _decision_from_data(state.get("decision"))
        step = decision.step or {}
        iterations = int(state.get("iterations", 0) or 0)
        signature = self.policy.signature(
            str(step.get("action", "")),
            step.get("params", {}) or {},
        )
        action_key = f"{state.get('task_id', '')}:{iterations}:{signature}"
        journal = list(state.get("action_journal", []) or [])
        journal.append({
            "phase": "intent",
            "key": action_key,
            "iteration": iterations,
            "action": step.get("action", ""),
            "params": deepcopy(step.get("params", {}) or {}),
        })
        self._sync_memory(
            list(state.get("plan", []) or []),
            int(state.get("current_step_index", 0) or 0),
        )
        return {
            "action_key": action_key,
            "action_status": "pending",
            "action_journal": journal,
            "phase": "action_pending",
            "graph_trace": self._trace(
                state,
                "action_journal",
                action=step.get("action", ""),
                action_key=action_key,
            ),
        }

    def _execute_action(
        self,
        state: ControlGraphState,
    ) -> dict[str, Any]:
        decision = _decision_from_data(state.get("decision"))
        step = decision.step or {}
        try:
            result = self.executor.execute_step(step)
            status = "ok"
            action_status = "executed"
        except Exception as exc:
            result = {
                "success": False,
                "message": str(exc),
                "failure_type": "adapter_exception",
                "action": step.get("action", ""),
            }
            status = "error"
            action_status = "failed"
        return {
            "result": result,
            "action_status": action_status,
            "phase": "action_executed",
            "graph_trace": self._trace(
                state,
                "execute_action",
                status=status,
                result_success=bool(result.get("success")),
            ),
        }

    def _verify_action(
        self,
        state: ControlGraphState,
    ) -> dict[str, Any]:
        decision = _decision_from_data(state.get("decision"))
        step = decision.step or {}
        result = dict(state.get("result", {}) or {})
        world = _world_from_data(state.get("world"))
        try:
            world.update_from_result(step, result)
            verification = self.verifier.verify(
                self._goal(state),
                world,
                step,
                result,
            )
        except Exception as exc:
            iterations = int(state.get("iterations", 0) or 0)
            return {
                "action_status": "failed",
                "action_route": "failure",
                "outcome": _outcome_data(
                    "stopped",
                    f"动作验证异常: {exc}",
                    iterations,
                    list(state.get("trace", []) or []),
                ),
                "phase": "stopped",
                "graph_trace": self._trace(
                    state,
                    "verify_action",
                    status="error",
                ),
            }

        iterations = int(state.get("iterations", 0) or 0)
        trace = list(state.get("trace", []) or [])
        trace.append(StepRecord(
            iteration=iterations,
            decision_type="act",
            reason=decision.reason,
            observed_state=dict(state.get("observed_state", {}) or {}),
            step=step,
            result=result,
            verification=verification.to_dict(),
        ).to_dict())
        journal = list(state.get("action_journal", []) or [])
        journal.append({
            "phase": "settled",
            "key": state.get("action_key", ""),
            "iteration": iterations,
            "action": step.get("action", ""),
            "command_success": bool(result.get("success")),
            "verification_ok": verification.ok,
            "failure_type": verification.failure_type,
        })
        success = bool(result.get("success")) and verification.ok
        return {
            "world": _world_to_data(world),
            "verification": verification.to_dict(),
            "trace": trace,
            "action_journal": journal,
            "action_status": "settled",
            "action_route": "success" if success else "failure",
            "phase": "action_verified",
            "graph_trace": self._trace(
                state,
                "verify_action",
                verification_ok=verification.ok,
                failure_type=verification.failure_type,
            ),
        }

    @staticmethod
    def _route_action(state: ControlGraphState) -> str:
        return str(state.get("action_route", "failure"))

    def _handle_success(
        self,
        state: ControlGraphState,
    ) -> dict[str, Any]:
        plan = list(state.get("plan", []) or [])
        current_step_index = int(state.get("current_step_index", 0) or 0)
        next_index = current_step_index + 1
        current_signature = str(state.get("current_signature", ""))
        decision = _decision_from_data(state.get("decision"))
        step = decision.step or {}
        world = _world_from_data(state.get("world"))
        decision_observations = dict(
            state.get("decision_observations", {}) or {}
        )
        decision_observations.pop(current_signature, None)
        failed_signatures = [
            item
            for item in (state.get("failed_signatures", []) or [])
            if item != self.policy.signature(
                str(step.get("action", "")),
                step.get("params", {}) or {},
            )
        ]
        if (
            step.get("action") in {"get_scene_snapshot", "get_scene_objects"}
            and world.fresh
        ):
            failed_signatures = []
        if str(step.get("step", "")).startswith("C"):
            failed_signatures = []
        world.no_progress_rounds = 0
        force_observation = bool(
            self.refresh_after_mutation
            and decision.needs_observation
        )
        self._sync_memory(plan, next_index)
        return {
            "current_step_index": next_index,
            "decision_observations": decision_observations,
            "failed_signatures": failed_signatures,
            "force_observation": force_observation,
            "world": _world_to_data(world),
            "action_status": "idle",
            "phase": "step_completed",
            "graph_trace": self._trace(
                state,
                "handle_success",
                action=step.get("action", ""),
            ),
        }

    def _handle_failure(
        self,
        state: ControlGraphState,
    ) -> dict[str, Any]:
        if state.get("outcome"):
            return {
                "failure_route": "finalize",
                "graph_trace": self._trace(
                    state,
                    "handle_failure",
                    status="stopped_after_node_error",
                ),
            }
        decision = _decision_from_data(state.get("decision"))
        step = decision.step or {}
        result = dict(state.get("result", {}) or {})
        verification = dict(state.get("verification", {}) or {})
        world = _world_from_data(state.get("world"))
        plan = list(state.get("plan", []) or [])
        current_step_index = int(state.get("current_step_index", 0) or 0)
        iterations = int(state.get("iterations", 0) or 0)
        signature = self.policy.signature(
            str(step.get("action", "")),
            step.get("params", {}) or {},
        )
        failed_signatures = list(state.get("failed_signatures", []) or [])
        if signature not in failed_signatures:
            failed_signatures.append(signature)

        reflection_result = result
        if result.get("success") and not verification.get("ok"):
            reflection_result = {
                **result,
                "success": False,
                "failure_type": (
                    verification.get("failure_type")
                    or "verification_failed"
                ),
                "message": verification.get("reason", ""),
                "command_success": True,
            }
        reflection = self.reflector.reflect(step, reflection_result)
        graph_trace = self._trace(
            state,
            "handle_failure",
            reflection_decision=reflection.get("decision", ""),
        )
        if reflection.get("step_status") == "success":
            next_index = current_step_index + 1
            world.no_progress_rounds = 0
            self._sync_memory(plan, next_index)
            return {
                "reflection": reflection,
                "current_step_index": next_index,
                "failed_signatures": failed_signatures,
                "world": _world_to_data(world),
                "action_status": "idle",
                "failure_route": "continue",
                "phase": "reflection_success",
                "graph_trace": graph_trace,
            }
        if reflection.get("decision") in {
            "safe_stop",
            "human_intervention",
            "clarification_request",
        }:
            return {
                "reflection": reflection,
                "failed_signatures": failed_signatures,
                "failure_route": "finalize",
                "outcome": _outcome_data(
                    "stopped",
                    str(
                        reflection.get("clarification")
                        or reflection.get("failure_reason")
                        or reflection.get("decision")
                    ),
                    iterations,
                    list(state.get("trace", []) or []),
                ),
                "phase": "stopped",
                "graph_trace": graph_trace,
            }

        corrections = self.core_runtime.valid_corrections(
            reflection.get("correction_steps", []) or [],
            step,
            world,
            set(failed_signatures),
        )
        if corrections:
            corrected_plan = deepcopy(plan)
            corrected_plan[current_step_index:current_step_index] = corrections
            self._sync_memory(corrected_plan, current_step_index)
            world.no_progress_rounds = 0
            return {
                "plan": corrected_plan,
                "reflection": reflection,
                "failed_signatures": failed_signatures,
                "world": _world_to_data(world),
                "action_status": "idle",
                "failure_route": "continue",
                "phase": "correction_inserted",
                "graph_trace": graph_trace,
            }

        world.no_progress_rounds += 1
        if world.no_progress_rounds >= self.policy.max_no_progress_rounds:
            return {
                "reflection": reflection,
                "failed_signatures": failed_signatures,
                "world": _world_to_data(world),
                "failure_route": "finalize",
                "outcome": _outcome_data(
                    "partial",
                    "失败后没有可执行的修正方案",
                    iterations,
                    list(state.get("trace", []) or []),
                ),
                "phase": "partial",
                "graph_trace": graph_trace,
            }
        return {
            "reflection": reflection,
            "failed_signatures": failed_signatures,
            "world": _world_to_data(world),
            "action_status": "idle",
            "failure_route": "continue",
            "phase": "no_progress",
            "graph_trace": graph_trace,
        }

    @staticmethod
    def _route_failure(state: ControlGraphState) -> str:
        return str(state.get("failure_route", "finalize"))

    def _finalize(self, state: ControlGraphState) -> dict[str, Any]:
        plan = list(state.get("plan", []) or [])
        current_step_index = int(state.get("current_step_index", 0) or 0)
        self._sync_memory(plan, current_step_index)
        outcome = dict(state.get("outcome", {}) or {})
        status = str(outcome.get("status", "stopped"))
        if status not in {"success", "partial", "stopped", "cancelled"}:
            status = "stopped"
        outcome["status"] = status
        return {
            "outcome": outcome,
            "phase": "finished",
            "graph_trace": self._trace(
                state,
                "finalize",
                outcome_status=status,
            ),
        }

    def run(
        self,
        goal: GoalSpec,
        scene_data: dict[str, Any],
    ) -> RuntimeOutcome:
        with self._interrupt_lock:
            self._interrupt_reason = ""
        initial: ControlGraphState = {
            "task_id": goal.task_id,
            "goal_data": asdict(goal),
            "scene_data": deepcopy(scene_data),
            "plan": deepcopy(self.memory.task_sequence),
            "current_step_index": int(self.memory.current_step_index),
            "trace": [],
            "graph_trace": [],
            "action_journal": [],
            "failed_signatures": [],
            "policy_observations": {},
            "decision_observations": {},
            "force_observation": False,
            "iterations": 0,
            "current_signature": "",
            "requested_by_runtime": False,
            "observed_state": {},
            "decision": {},
            "semantic_route": "",
            "observe_route": "",
            "policy_route": "",
            "action_route": "",
            "failure_route": "",
            "action_status": "idle",
            "action_key": "",
            "result": {},
            "verification": {},
            "reflection": {},
            "outcome": {},
            "phase": "created",
        }
        config = {
            "configurable": {"thread_id": goal.task_id},
            "recursion_limit": max(64, self.max_iterations * 20 + 20),
        }
        graph_result = self._compiled.invoke(initial, config=config)
        outcome_data = graph_result.get("outcome") or {}
        status = str(outcome_data.get("status", "stopped"))
        if status not in {"success", "partial", "stopped", "cancelled"}:
            status = "stopped"
        self.last_graph_metadata = {
            "engine": self.engine_name,
            "mode": "step_graph",
            "checkpoint_enabled": self._checkpointer is not None,
            "task_id": goal.task_id,
            "phase": graph_result.get("phase", ""),
            "iterations": int(graph_result.get("iterations", 0) or 0),
            "action_journal": list(
                graph_result.get("action_journal", []) or []
            ),
            "graph_trace": list(graph_result.get("graph_trace", []) or []),
        }
        return RuntimeOutcome(
            status=status,
            reason=str(
                outcome_data.get(
                    "reason",
                    "LangGraph returned no outcome",
                )
            ),
            iterations=int(outcome_data.get("iterations", 0) or 0),
            trace=list(outcome_data.get("trace", []) or []),
        )

    def request_stop(self, reason: str = "用户请求停止") -> None:
        """Interrupt the next graph iteration without sending a device command."""
        with self._interrupt_lock:
            self._interrupt_reason = reason
        self.core_runtime.request_stop(reason)

    def get_task_snapshot(self, task_id: str) -> dict[str, Any]:
        if self._checkpointer is None:
            return {}
        snapshot = self._compiled.get_state({
            "configurable": {"thread_id": task_id},
        })
        return dict(snapshot.values) if snapshot else {}
