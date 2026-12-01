"""Module 3: map validated task steps to registered execution tools.

The executor owns request lifecycle concerns only: tool resolution, uniform
error mapping, execution history, and result reporting. Action-specific
parameter normalization lives in :mod:`src.action_handlers` and can be extended
through the handler registry without modifying this class.

Communication boundary: handlers receive the existing tool function from
``TOOL_REGISTRY`` and invoke it with the same arguments as before.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import re
from typing import Any

from memory.short_term import ShortTermMemory
from src.action_handlers import (
    BUILTIN_ACTION_HANDLERS,
    ActionHandler,
    ActionHandlerRegistry,
    ActionRequest,
    _resolve_object_id,
    handle_registered_tool,
)
from src.tools import TOOL_REGISTRY

__all__ = ["ActionExecutor", "_resolve_object_id"]


class ActionExecutor:
    """Execute planned steps through a configurable action-handler registry."""

    def __init__(
        self,
        memory: ShortTermMemory,
        tool_registry: Mapping[str, Callable[..., dict[str, Any]]] | None = None,
        handler_registry: ActionHandlerRegistry | None = None,
    ) -> None:
        self.memory = memory
        self.tool_registry = tool_registry if tool_registry is not None else TOOL_REGISTRY
        self.handlers = (
            handler_registry.clone()
            if handler_registry is not None
            else BUILTIN_ACTION_HANDLERS.clone()
        )
        self._dense_object_ids: set[str] = set()
        self._confirmed = False

    def register_action(self, action: str, handler: ActionHandler) -> None:
        """Add or replace action-specific handling without editing dispatch code."""
        self.handlers.register(action, handler)

    def reset_task(self) -> None:
        """Clear state that must not leak between tasks."""
        self._dense_object_ids = set()
        self._confirmed = False

    def execute_step(self, step: dict[str, Any]) -> dict[str, Any]:
        action = step.get("action", "")
        target = step.get("target", "未知")
        params = step.get("params", {})
        step_num = step.get("step", "?")

        print(f"\n  [模块3-执行] 步骤{step_num} {action}({target})")
        print(f"         参数: {params}")

        tool_func = self.tool_registry.get(action)
        if tool_func is None:
            result = {
                "success": False,
                "message": f"未找到动作 '{action}' 对应的工具，请使用已注册的动作",
                "action": action,
                "failure_type": "unknown_action",
            }
        else:
            handler = self.handlers.resolve(action) or handle_registered_tool
            request = ActionRequest(
                step=step,
                action=action,
                target=target,
                params=params,
                tool=tool_func,
            )
            try:
                result = handler(self, request)
            except TypeError as exc:
                result = {
                    "success": False,
                    "message": f"工具调用参数错误: {exc}",
                    "action": action,
                }
            except Exception as exc:
                message = str(exc)
                result = {
                    "success": False,
                    "message": message,
                    "action": action,
                }
                match = re.search(r'"failure_type"\s*:\s*"([^"]+)"', message)
                if match:
                    result["failure_type"] = match.group(1)

        status = "✓ 成功" if result.get("success") else "✗ 失败"
        print(f"         结果: {status}")
        print(f"         描述: {result.get('message', '')[:100]}")

        execution_status = "success" if result.get("success") else "failed"
        self.memory.record_step_execution(step, execution_status, result)
        return result

    def _pick_free_slot(self, rows, cols, occupied):
        """Return the first free bin slot, preserving prior behavior."""
        if not rows or not cols:
            return {"row": 1, "col": 1}
        for row in range(1, rows + 1):
            for col in range(1, cols + 1):
                if {"row": row, "col": col} not in occupied:
                    return {"row": row, "col": col}
        return None

    def _pack_dense_objects(self):
        """Pack only the dense subset through the existing Unity commands."""
        from src.tools.perception import get_scene_objects

        scene = get_scene_objects()
        layout = (scene.get("scene_info", {}) or {}).get("bin_layout") or {}
        rows, cols = layout.get("rows"), layout.get("columns")
        occupied = [
            {"row": item.get("row"), "col": item.get("col")}
            for item in layout.get("occupied_slots", [])
            if isinstance(item, dict)
        ]
        scene_ids = {obj.get("id") for obj in scene.get("objects", [])}
        sort_func = self.tool_registry["sort_object"]
        confirm_func = self.tool_registry.get("confirm_cluster_plan")
        object_ids = sorted(self._dense_object_ids)
        results = []
        parts = []
        ok = True
        plan = []
        slots = {}
        for object_id in object_ids:
            if object_id not in scene_ids:
                self._dense_object_ids.discard(object_id)
                parts.append(f"{object_id} 已完成(已不在待抓取区)")
                continue
            slot = self._pick_free_slot(rows, cols, occupied)
            if slot is None:
                ok = False
                parts.append(f"{object_id} 失败(bin_full)")
                continue
            occupied.append(slot)
            slots[object_id] = slot
            plan.append({
                "region_id": f"region-{len(plan) + 1}",
                "object_id": object_id,
                "target_slot": slot,
            })
        if confirm_func and plan:
            confirmation = confirm_func(
                region_count=len(plan),
                selected_object_count=len(plan),
                assignments=plan,
            )
            if not confirmation.get("success"):
                return {
                    "success": False,
                    "message": (
                        "聚类计划确认失败: "
                        + str(confirmation.get("message", ""))
                    ),
                    "action": "start_batch_sorting",
                    "results": results,
                }
        for object_id in object_ids:
            if object_id not in slots:
                continue
            result = sort_func(object_id=object_id, target_slot=slots[object_id])
            results.append(result)
            if result.get("success"):
                self._dense_object_ids.discard(object_id)
                parts.append(f"{object_id} 成功")
            elif result.get("failure_type") == "object_not_found":
                self._dense_object_ids.discard(object_id)
                parts.append(f"{object_id} 已完成(已不在待抓取区)")
            else:
                ok = False
                parts.append(
                    f"{object_id} 失败({result.get('failure_type', '未知')})"
                )
        return {
            "success": ok,
            "message": "只装较密集 n 个方块: " + ";".join(parts),
            "action": "start_batch_sorting",
            "results": results,
        }
