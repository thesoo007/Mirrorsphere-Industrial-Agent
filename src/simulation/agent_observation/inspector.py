"""Fast deterministic inspection and provider-neutral multimodal hook."""

from __future__ import annotations

import inspect
import math
from typing import Any, Awaitable, Callable

from .protocol import CompletedObservation


ModelInspector = Callable[
    [dict[str, Any], bytes],
    dict[str, Any] | Awaitable[dict[str, Any]],
]


class DeterministicInspector:
    def __init__(self, minimum_root_clearance_m: float = 0.0005) -> None:
        self.minimum_root_clearance_m = minimum_root_clearance_m

    def inspect(self, metadata: dict[str, Any]) -> dict[str, Any]:
        capture_id = metadata.get("capture_id")
        scene_revision = metadata.get("scene_revision")
        phase = metadata.get("phase")
        reason_codes: list[str] = []
        decision = "continue"

        if not isinstance(capture_id, str) or not capture_id:
            reason_codes.append("invalid_capture_id")
            decision = "abort"
        if not isinstance(scene_revision, int) or scene_revision < 1:
            reason_codes.append("invalid_scene_revision")
            decision = "abort"

        target = metadata.get("target") or {}
        pose = target.get("pose_unity_world") or {}
        if target.get("id") is not None and (
            not self._finite_vector(pose.get("position_m"), 3)
            or not self._finite_vector(pose.get("quaternion_xyzw"), 4)
        ):
            reason_codes.append("invalid_target_pose")
            decision = "abort"

        contacts = metadata.get("contacts") or {}
        root_clearance = contacts.get("gripper_root_clearance_m")
        if isinstance(root_clearance, (int, float)) and root_clearance < self.minimum_root_clearance_m:
            reason_codes.append("root_clearance_low")
            # 夹爪间隙过小是可重试问题，用 replan 而非 safe_retract，
            # 避免一次小间隙就中止整批任务
            if decision == "continue":
                decision = "replan"

        # 双指接触检查只发生在 GraspContactConfirmed 阶段
        # （GraspReady 是闭爪前的观测，间隙小属正常，不触发拦截）
        if phase == "GraspContactConfirmed" and not (
            contacts.get("left_finger") is True and contacts.get("right_finger") is True
        ):
            reason_codes.append("dual_finger_contact_missing")
            if decision == "continue":
                decision = "replan"

        return {
            "type": "inspection_decision",
            "capture_id": capture_id,
            "task_id": metadata.get("task_id"),
            "step_id": metadata.get("step_id"),
            "scene_revision": scene_revision,
            "phase": phase,
            "decision": decision,
            "confidence": 1.0,
            "reason_codes": reason_codes,
            "adjustments": {},
            "source": "deterministic",
        }

    @staticmethod
    def _finite_vector(value: Any, count: int) -> bool:
        return (
            isinstance(value, list)
            and len(value) == count
            and all(isinstance(item, (int, float)) and math.isfinite(float(item)) for item in value)
        )


class InspectionService:
    """Runs hard safety rules first, then an optional teammate model adapter."""

    def __init__(
        self,
        deterministic: DeterministicInspector | None = None,
        model_inspector: ModelInspector | None = None,
    ) -> None:
        self.deterministic = deterministic or DeterministicInspector()
        self.model_inspector = model_inspector

    async def inspect(
        self, observation: CompletedObservation, force_model: bool = False
    ) -> dict[str, Any]:
        decision = self.deterministic.inspect(observation.metadata)
        # 默认：仅当确定性检查放行且有模型回调时才调视觉模型；
        # force_model=True（如"错误发生 + 收到新关键帧"）时强制调用视觉模型配合判断
        if self.model_inspector is None:
            return decision
        if not force_model and decision["decision"] != "continue":
            return decision

        model_result = self.model_inspector(observation.metadata, observation.jpeg)
        if inspect.isawaitable(model_result):
            model_result = await model_result
        return self._normalise_model_decision(observation.metadata, model_result)

    @staticmethod
    def _normalise_model_decision(
        metadata: dict[str, Any], result: dict[str, Any]
    ) -> dict[str, Any]:
        allowed = {"continue", "replan", "safe_retract", "abort"}
        decision = result.get("decision")
        if decision not in allowed:
            raise ValueError("model decision must be continue, replan, safe_retract or abort")
        return {
            "type": "inspection_decision",
            "capture_id": metadata["capture_id"],
            "task_id": metadata.get("task_id"),
            "step_id": metadata.get("step_id"),
            "scene_revision": metadata["scene_revision"],
            "phase": metadata["phase"],
            "decision": decision,
            "confidence": float(result.get("confidence", 0.5)),
            "reason_codes": list(result.get("reason_codes", [])),
            "adjustments": dict(result.get("adjustments", {})),
            "reason": str(result.get("reason", "")),
            "arm_state": str(result.get("arm_state", "")),
            "source": "multimodal_model",
        }
