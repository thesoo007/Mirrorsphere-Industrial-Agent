"""Verify single-step results and update task progress."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.runtime.models import GoalSpec, WorldState


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    reason: str
    failure_type: str = ""
    progress: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "failure_type": self.failure_type,
            "progress": self.progress,
        }


class StepVerifier:
    """Use command results and Agent world state as separate evidence layers."""

    def verify(
        self,
        goal: GoalSpec,
        world: WorldState,
        step: dict[str, Any],
        result: dict[str, Any],
    ) -> VerificationResult:
        if not result.get("success"):
            return VerificationResult(
                ok=False,
                reason=str(result.get("message", "步骤执行失败")),
                failure_type=str(result.get("failure_type", "unknown")),
                progress=0.0,
            )

        action = str(step.get("action", ""))
        params = step.get("params", {}) or {}
        if action == "sort_object":
            object_id = str(
                params.get("object_id")
                or params.get("target_object")
                or step.get("target", "")
            )
            if object_id and object_id in world.completed_objects:
                return VerificationResult(
                    ok=True,
                    reason="命令成功，且目标物体已记录为完成",
                    progress=1.0,
                )
            return VerificationResult(
                ok=True,
                reason="Unity 命令成功；物理结果将在后续观察或验证步骤确认",
                progress=0.7,
            )
        if action in {"get_scene_snapshot", "get_scene_objects"}:
            observation_present = (
                isinstance(result.get("snapshot"), dict)
                if action == "get_scene_snapshot"
                else isinstance(result.get("objects"), list)
            )
            if observation_present and world.fresh:
                return VerificationResult(
                    ok=True,
                    reason="已获得新的场景世界状态",
                    progress=1.0,
                )
            return VerificationResult(
                ok=False,
                reason="命令成功，但未解析出新的场景状态",
                failure_type="observation_invalid",
            )
        return VerificationResult(
            ok=True,
            reason="执行工具返回成功",
            progress=0.8,
        )

    def goal_complete(
        self,
        goal: GoalSpec,
        world: WorldState,
        plan_finished: bool,
    ) -> VerificationResult:
        if not plan_finished:
            return VerificationResult(
                ok=False,
                reason="任务步骤尚未全部完成",
                progress=0.5,
            )
        return VerificationResult(
            ok=True,
            reason="任务计划已完成，目标满足当前可用证据",
            progress=1.0,
        )
