"""Agent-local multi-turn context and conservative reference resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.runtime.semantics.grounding import target_matches_object


_OBJECT_REFERENCES = ("这个", "那个", "刚才那个", "同一个物体")
_SLOT_REFERENCES = ("刚才的格子", "同一个格子", "原来的格子")


@dataclass
class ConversationState:
    turn: int = 0
    last_instruction: str = ""
    last_target_object: str = ""
    last_object_ids: list[str] = field(default_factory=list)
    last_slot: dict[str, int] | None = None
    last_intent: str = ""
    last_constraints: list[str] = field(default_factory=list)

    def resolve_intent(
        self,
        instruction: str,
        intent: dict[str, Any],
        scene_data: dict[str, Any],
    ) -> dict[str, Any]:
        """Fill only references that can be uniquely grounded in this scene."""
        resolved = dict(intent)
        objects = scene_data.get("objects", []) or []
        valid_ids = {
            str(obj.get("id"))
            for obj in objects
            if obj.get("id") is not None
        }
        target = str(resolved.get("target_object", "") or "")
        if (
            target in {"", "未知", "未知物体"}
            and any(marker in instruction for marker in _OBJECT_REFERENCES)
            and self.last_target_object
        ):
            previous_ids = set(self.last_object_ids) & valid_ids
            candidates = {
                str(obj.get("id"))
                for obj in objects
                if obj.get("id") is not None
                and target_matches_object(obj, self.last_target_object)
            }
            if len(previous_ids) == 1:
                previous_id = next(iter(previous_ids))
                previous_obj = next(
                    (
                        obj for obj in objects
                        if str(obj.get("id")) == previous_id
                    ),
                    {},
                )
                resolved["target_object"] = str(
                    previous_obj.get("class", self.last_target_object)
                )
                resolved["target_object_id"] = previous_id
                resolved["constraints"] = list(
                    dict.fromkeys(
                        list(resolved.get("constraints", []) or [])
                        + ["使用上一轮目标物体引用"]
                    )
                )
            elif candidates:
                resolved["target_object"] = self.last_target_object
                if len(previous_ids) != 1:
                    resolved["reference_ambiguous"] = True
                    resolved["reference_candidates"] = sorted(previous_ids)
                resolved["constraints"] = list(
                    dict.fromkeys(
                        list(resolved.get("constraints", []) or [])
                        + ["使用上一轮目标物体引用"]
                    )
                )
            elif any(marker in instruction for marker in _OBJECT_REFERENCES):
                resolved["reference_ambiguous"] = True
                resolved["reference_candidates"] = []

        if (
            any(marker in instruction for marker in _SLOT_REFERENCES)
            and self.last_slot
        ):
            slot = dict(self.last_slot)
            resolved["_referenced_slot"] = slot
            destination = resolved.get("destination")
            if not isinstance(destination, dict):
                destination = {}
            resolved["destination"] = {
                **destination,
                "row": slot.get("row"),
                "col": slot.get("col"),
                "description": (
                    f"上一轮格位第{slot.get('row')}排"
                    f"第{slot.get('col')}列"
                ),
            }
        return resolved

    def context_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "last_instruction": self.last_instruction,
            "last_target_object": self.last_target_object,
            "last_object_ids": list(self.last_object_ids),
            "last_slot": dict(self.last_slot) if self.last_slot else None,
            "last_intent": self.last_intent,
            "last_constraints": list(self.last_constraints),
        }

    def record(
        self,
        instruction: str,
        intent: dict[str, Any],
        semantic_goal: Any,
        execution_history: list[dict[str, Any]],
    ) -> None:
        self.turn += 1
        self.last_instruction = instruction
        self.last_target_object = str(
            getattr(semantic_goal, "target_object", "")
            or intent.get("target_object", "")
        )
        semantic_ids = list(
            getattr(semantic_goal, "target_object_ids", []) or []
        )
        executed_ids = []
        for record in execution_history:
            step = record.get("step", {}) or {}
            if step.get("action") == "sort_object":
                object_id = (step.get("params") or {}).get("object_id")
                if object_id is not None:
                    executed_ids.append(str(object_id))
        self.last_object_ids = (
            list(dict.fromkeys(executed_ids)) if executed_ids else semantic_ids
        )
        self.last_intent = str(intent.get("intent", ""))
        self.last_constraints = list(intent.get("constraints", []) or [])
        last_slot = None
        for record in reversed(execution_history):
            step = record.get("step", {}) or {}
            params = step.get("params", {}) or {}
            slot = params.get("target_slot")
            if (
                step.get("action") == "sort_object"
                and isinstance(slot, dict)
                and slot.get("row") is not None
                and slot.get("col") is not None
            ):
                last_slot = {
                    "row": int(slot["row"]),
                    "col": int(slot["col"]),
                }
                break
        self.last_slot = last_slot
