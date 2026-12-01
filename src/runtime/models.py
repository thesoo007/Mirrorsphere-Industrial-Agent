"""Internal data models for the stateful Agent runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any


class DecisionType(str, Enum):
    ACT = "act"
    OBSERVE = "observe"
    CLARIFY = "clarify"
    FINISH = "finish"
    STOP = "stop"


def _step_copy(step: dict[str, Any] | None) -> dict[str, Any] | None:
    if step is None:
        return None
    return {
        **step,
        "params": dict(step.get("params") or {}),
    }


@dataclass
class GoalSpec:
    """User goal and conditions used to decide when the task is complete."""

    task_id: str
    instruction: str
    objective: str
    intent: str
    target_object: str = ""
    hard_constraints: list[str] = field(default_factory=list)
    preferences: list[str] = field(default_factory=list)
    success_criteria: list[str] = field(default_factory=list)
    unknowns: list[str] = field(default_factory=list)
    status: str = "active"
    intent_data: dict[str, Any] = field(default_factory=dict)
    semantic_goal: dict[str, Any] = field(default_factory=dict)
    expected_object_ids: list[str] = field(default_factory=list)
    condition_rules: list[dict[str, Any]] = field(default_factory=list)
    fallback_strategy: str = "none"
    fallback_slot: dict[str, int] | None = None
    risk_level: str = "low"

    @classmethod
    def from_intent(
        cls,
        task_id: str,
        instruction: str,
        intent: dict[str, Any],
    ) -> "GoalSpec":
        intent_type = str(intent.get("intent", "pick_and_place"))
        constraints = [
            str(item) for item in (intent.get("constraints", []) or [])
        ]
        success_criteria = _default_success_criteria(intent_type)
        return cls(
            task_id=task_id,
            instruction=instruction,
            objective=str(
                intent.get("objective")
                or intent.get("action")
                or intent_type
            ),
            intent=intent_type,
            target_object=str(intent.get("target_object", "") or ""),
            hard_constraints=constraints,
            preferences=[
                str(item)
                for item in (intent.get("preferences", []) or [])
            ],
            success_criteria=success_criteria,
            unknowns=[
                str(item) for item in (intent.get("unknowns", []) or [])
            ],
            intent_data=dict(intent),
        )

    @classmethod
    def from_semantic(
        cls,
        task_id: str,
        instruction: str,
        semantic: Any,
        intent: dict[str, Any],
    ) -> "GoalSpec":
        return cls(
            task_id=task_id,
            instruction=instruction,
            objective=str(getattr(semantic, "objective", "")),
            intent=str(getattr(semantic, "intent", intent.get("intent", ""))),
            target_object=str(getattr(semantic, "target_object", "")),
            hard_constraints=list(
                getattr(semantic, "hard_constraints", []) or []
            ),
            preferences=list(
                getattr(semantic, "preferences", []) or []
            ),
            success_criteria=list(
                getattr(semantic, "success_criteria", []) or []
            ),
            unknowns=list(getattr(semantic, "unknowns", []) or []),
            intent_data=dict(intent),
            semantic_goal=semantic.model_dump(mode="json"),
            expected_object_ids=list(
                getattr(semantic, "target_object_ids", []) or []
            ),
            condition_rules=[
                rule.model_dump(mode="json")
                for rule in (getattr(semantic, "conditions", []) or [])
            ],
            fallback_strategy=str(
                getattr(
                    getattr(semantic, "fallback_strategy", "none"),
                    "value",
                    "none",
                )
            ),
            fallback_slot=(
                getattr(semantic, "fallback_slot", None).model_dump()
                if getattr(semantic, "fallback_slot", None) is not None
                else None
            ),
            risk_level=str(getattr(semantic, "risk_level", "low")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "instruction": self.instruction,
            "objective": self.objective,
            "intent": self.intent,
            "target_object": self.target_object,
            "hard_constraints": self.hard_constraints,
            "preferences": self.preferences,
            "success_criteria": self.success_criteria,
            "unknowns": self.unknowns,
            "status": self.status,
            "semantic_goal": self.semantic_goal,
            "condition_rules": self.condition_rules,
            "fallback_strategy": self.fallback_strategy,
            "fallback_slot": self.fallback_slot,
            "risk_level": self.risk_level,
        }


def _default_success_criteria(intent: str) -> list[str]:
    if intent == "sort":
        return ["目标物体完成装箱", "执行过程满足用户约束"]
    if intent in {"generate_scene", "reset_robot", "reset_scene"}:
        return ["系统操作返回成功", "后续场景状态可用于继续任务"]
    if intent == "query":
        return ["已获取并报告当前场景信息"]
    if intent == "capture_keyframe":
        return ["关键帧采集请求已完成"]
    return ["任务动作完成", "执行结果满足用户约束"]


@dataclass
class WorldState:
    """Agent-local world view built only from existing observation outputs."""

    scene_revision: int = 0
    objects: dict[str, dict[str, Any]] = field(default_factory=dict)
    bin_layout: dict[str, Any] = field(default_factory=dict)
    robot_state: dict[str, Any] = field(default_factory=dict)
    completed_objects: list[str] = field(default_factory=list)
    completed_steps: list[dict[str, Any]] = field(default_factory=list)
    occupied_slots: set[tuple[int, int]] = field(default_factory=set)
    last_action: str = ""
    last_result: dict[str, Any] = field(default_factory=dict)
    fresh: bool = True
    consecutive_failures: int = 0
    no_progress_rounds: int = 0
    updated_at: float = field(default_factory=time.time)

    @classmethod
    def from_scene(cls, scene_data: dict[str, Any] | None) -> "WorldState":
        state = cls()
        state.apply_scene(scene_data or {})
        return state

    def apply_scene(self, scene_data: dict[str, Any]) -> None:
        objects = {}
        for obj in scene_data.get("objects", []) or []:
            object_id = str(obj.get("id", "")).strip()
            if object_id:
                objects[object_id] = dict(obj)
        scene_info = scene_data.get("scene_info", {}) or {}
        layout = dict(scene_info.get("bin_layout", {}) or {})
        self.objects = objects
        self.bin_layout = layout
        self.robot_state = dict(scene_info.get("robot", {}) or {})
        self.occupied_slots = {
            (int(item.get("row")), int(item.get("col")))
            for item in layout.get("occupied_slots", []) or []
            if isinstance(item, dict)
            and item.get("row") is not None
            and item.get("col") is not None
        }
        revision = scene_data.get(
            "scene_revision",
            scene_info.get("scene_revision", 0),
        )
        if isinstance(revision, (int, float)):
            self.scene_revision = int(revision)
        self.fresh = True
        self.updated_at = time.time()

    def apply_unity_snapshot(self, snapshot: dict[str, Any]) -> None:
        from src.tools.perception import _from_unity_snapshot

        self.apply_scene(_from_unity_snapshot(snapshot))

    def object_exists(self, object_id: Any) -> bool:
        value = str(object_id or "")
        if not value:
            return False
        if value in self.objects:
            return True
        return any(
            str(obj.get("target_id")) == value
            for obj in self.objects.values()
        )

    def update_from_result(
        self,
        step: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        action = str(step.get("action", ""))
        params = step.get("params", {}) or {}
        self.last_action = action
        self.last_result = dict(result or {})
        self.updated_at = time.time()
        if result.get("success"):
            self.consecutive_failures = 0
            self.completed_steps.append({
                "step": step.get("step"),
                "action": action,
                "target": step.get("target"),
                "params": dict(params),
            })
            if action in {"generate_scene", "reset_scene", "reset_robot"}:
                self.fresh = False
            elif action in {"sort_object", "reorient_object"}:
                object_id = params.get("object_id") or step.get("target")
                if action == "sort_object" and object_id:
                    value = str(object_id)
                    if value not in self.completed_objects:
                        self.completed_objects.append(value)
                if (
                    action == "reorient_object"
                    and object_id
                    and str(object_id) in self.objects
                ):
                    self.objects[str(object_id)]["orientation"] = "normal"
                slot = params.get("target_slot") or {}
                if (
                    action == "sort_object"
                    and isinstance(slot, dict)
                    and slot.get("row") is not None
                    and slot.get("col") is not None
                ):
                    self.occupied_slots.add(
                        (int(slot["row"]), int(slot["col"]))
                    )
                self.fresh = False
        else:
            self.consecutive_failures += 1
        snapshot = result.get("snapshot")
        if isinstance(snapshot, dict):
            self.apply_unity_snapshot(snapshot)
        elif action == "get_scene_objects" and isinstance(result.get("objects"), list):
            self.apply_scene(result)

    def summary(self) -> dict[str, Any]:
        return {
            "scene_revision": self.scene_revision,
            "objects": len(self.objects),
            "completed_objects": len(self.completed_objects),
            "bin_rows": self.bin_layout.get("rows"),
            "bin_cols": self.bin_layout.get("columns"),
            "occupied_slots": sorted(self.occupied_slots),
            "fresh": self.fresh,
            "last_action": self.last_action,
            "consecutive_failures": self.consecutive_failures,
        }


@dataclass
class AgentDecision:
    decision_type: DecisionType
    reason: str
    step: dict[str, Any] | None = None
    expected_effect: str = ""
    needs_observation: bool = False
    fallback_used: bool = False


@dataclass
class StepRecord:
    iteration: int
    decision_type: str
    reason: str
    observed_state: dict[str, Any]
    step: dict[str, Any] | None
    result: dict[str, Any] | None
    verification: dict[str, Any] | None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "decision_type": self.decision_type,
            "reason": self.reason,
            "observed_state": self.observed_state,
            "step": _step_copy(self.step),
            "result": self.result,
            "verification": self.verification,
            "timestamp": self.timestamp,
        }


@dataclass
class RuntimeOutcome:
    status: str
    reason: str = ""
    iterations: int = 0
    trace: list[dict[str, Any]] = field(default_factory=list)

    @property
    def final_success(self) -> bool:
        return self.status == "success"
