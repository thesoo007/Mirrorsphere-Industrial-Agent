"""Built-in action handlers used by :class:`ActionExecutor`.

The handlers contain only Agent-side parameter normalization and orchestration.
All Unity-facing calls still go through the unchanged tool registry and the
original execution wrappers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from src.task_planner import _parse_count
from src.tools.slot_parser import parse_slot_desc


ToolFunction = Callable[..., dict[str, Any]]
ActionHandler = Callable[["ActionExecutorLike", "ActionRequest"], dict[str, Any]]


class ActionExecutorLike:
    """Structural view of the state shared with action handlers."""

    memory: Any
    tool_registry: dict[str, ToolFunction]
    _dense_object_ids: set[str]
    _confirmed: bool

    def _pack_dense_objects(self) -> dict[str, Any]:
        raise NotImplementedError


@dataclass(frozen=True)
class ActionRequest:
    """Normalized context passed from the executor to an action handler."""

    step: dict[str, Any]
    action: str
    target: str
    params: dict[str, Any]
    tool: ToolFunction


@dataclass
class ActionHandlerRegistry:
    """Extensible action-name to handler mapping."""

    _handlers: dict[str, ActionHandler] = field(default_factory=dict)

    def register(self, action: str, handler: ActionHandler) -> None:
        if not action:
            raise ValueError("action name must not be empty")
        self._handlers[action] = handler

    def resolve(self, action: str) -> ActionHandler | None:
        return self._handlers.get(action)

    def clone(self) -> "ActionHandlerRegistry":
        return ActionHandlerRegistry(dict(self._handlers))


def _resolve_object_id(params: dict[str, Any]) -> str | None:
    """Resolve an object id without changing the existing fallback behavior."""
    oid = params.get("object_id") or params.get("target_object") or params.get("object")
    if oid:
        return oid
    try:
        from src.tools.perception import get_scene_objects
        objs = get_scene_objects().get("objects", [])
    except Exception:
        return None
    if len(objs) == 1:
        return objs[0]["id"]
    tgt = params.get("target_object")
    if tgt:
        matched = [o for o in objs if o.get("class") == tgt or o.get("id") == tgt]
        if len(matched) == 1:
            return matched[0]["id"]
    return None


def handle_generate_scene(
    executor: ActionExecutorLike, request: ActionRequest
) -> dict[str, Any]:
    params = request.params
    return request.tool(
        scene_mode=params.get("scene_mode", "virtual"),
        object_count=params.get("object_count", 4),
        seed=params.get("seed", 0),
    )


def handle_analyze_region_density(
    executor: ActionExecutorLike, request: ActionRequest
) -> dict[str, Any]:
    sort_order = request.params.get("sort_order", "")
    direction = "dense_first"
    if sort_order in ("density_asc", "sparse_first", "corner_first"):
        direction = "sparse_first"
    intent = (executor.memory.parsed_intent or {}) if executor.memory else {}
    count = _parse_count(intent.get("quantity", ""))
    result = request.tool(n=count, sort_direction=direction)

    intent = (executor.memory.parsed_intent or {}) if executor.memory else {}
    constraints = intent.get("constraints", []) or []
    priority_region = intent.get("priority_region", "") or ""
    dense_only = (
        any(("最密集" in str(c) or "密集区域" in str(c)) for c in constraints)
        or "最密集" in str(priority_region)
    )
    executor._dense_object_ids = (
        set(result.get("dense_object_ids", [])) if dense_only else set()
    )
    print(f"         密度分析({direction}): {result.get('message', '')}")
    if executor._dense_object_ids:
        print(f"         只装较密集区域方块: {sorted(executor._dense_object_ids)}")
    for batch in result.get("batches", []):
        print(
            f"          批次{batch['priority']}[{batch['label']}]: "
            f"{len(batch['object_ids'])}个方块 -> {batch['object_ids']}"
        )
    return result


def handle_plan_packing(
    executor: ActionExecutorLike, request: ActionRequest
) -> dict[str, Any]:
    if executor._dense_object_ids:
        result = {
            "success": True,
            "action": request.action,
            "message": (
                "只装较密集 n 个方块"
                f"（{sorted(executor._dense_object_ids)}），跳过批量 plan_packing"
            ),
        }
        print("         跳过批量 plan_packing（只装较密集方块，改用逐个 sort_object）")
        return result
    return request.tool()


def handle_start_batch_sorting(
    executor: ActionExecutorLike, request: ActionRequest
) -> dict[str, Any]:
    if executor._dense_object_ids:
        print(
            "         只装较密集方块，逐个 sort_object: "
            f"{sorted(executor._dense_object_ids)}"
        )
        return executor._pack_dense_objects()

    params = request.params
    return request.tool(
        expected_objects=params.get("expected_objects", 4),
        deadline_ms=params.get("deadline_ms", 120000),
        sort_order=params.get("sort_order", ""),
        priority_region=params.get("priority_region", ""),
    )


def handle_no_args(
    executor: ActionExecutorLike, request: ActionRequest
) -> dict[str, Any]:
    return request.tool()


def handle_verify(
    executor: ActionExecutorLike, request: ActionRequest
) -> dict[str, Any]:
    return request.tool(
        object_id=request.params.get("object_id"),
        check_position=request.params.get("check_position"),
    )


def handle_check_bin_full(
    executor: ActionExecutorLike, request: ActionRequest
) -> dict[str, Any]:
    return request.tool(bin_key=request.params.get("bin_key"))


def handle_sort_object(
    executor: ActionExecutorLike, request: ActionRequest
) -> dict[str, Any]:
    params = request.params
    object_id = (
        params.get("object_id")
        or params.get("target_object")
        or request.step.get("target")
        or params.get("object")
    )
    target_slot = params.get("target_slot")
    rows = cols = None
    occupied = []
    try:
        from src.tools.perception import get_scene_objects
        layout = (
            (get_scene_objects().get("scene_info", {}) or {}).get("bin_layout") or {}
        )
        rows = layout.get("rows")
        cols = layout.get("columns")
        occupied = layout.get("occupied_slots") or []
    except Exception:
        pass
    if not isinstance(target_slot, dict):
        position = (
            params.get("target_position")
            or params.get("position")
            or params.get("destination")
            or params.get("target")
        )
        if isinstance(target_slot, str):
            position = position or target_slot
        target_slot = parse_slot_desc(position, rows=rows or 3, cols=cols or 5)
    if isinstance(target_slot, dict):
        try:
            target_slot = {
                "row": int(target_slot.get("row")),
                "col": int(target_slot.get("col")),
            }
        except (TypeError, ValueError):
            target_slot = None
    if not object_id:
        object_id = _resolve_object_id(params)

    if executor._dense_object_ids and object_id and object_id not in executor._dense_object_ids:
        result = {
            "success": True,
            "message": f"跳过非较密集区物体 {object_id}",
            "action": request.action,
        }
        print(f"         跳过非较密集区物体 {object_id}（只装较密集区域）")
        return result

    row = (target_slot or {}).get("row")
    col = (target_slot or {}).get("col")
    if not isinstance(target_slot, dict) or not row or not col:
        return {
            "success": False,
            "failure_type": "invalid_params",
            "message": "无法确定目标格位（缺少 row/col），请澄清格子位置",
            "action": request.action,
        }
    if not object_id:
        return {
            "success": False,
            "failure_type": "invalid_params",
            "message": "无法确定目标方块 object_id，请澄清",
            "action": request.action,
        }
    if rows is not None and not (1 <= row <= rows and 1 <= col <= cols):
        return {
            "success": False,
            "failure_type": "target_slot_invalid",
            "message": f"目标格位 {row}:{col} 越界（当前 {rows} 行 × {cols} 列）",
            "action": request.action,
        }
    if {"row": row, "col": col} in occupied:
        return {
            "success": False,
            "failure_type": "slot_occupied",
            "message": f"目标格位 {row}:{col} 已被占用，请换格位",
            "action": request.action,
        }

    confirm = executor.tool_registry.get("confirm_cluster_plan")
    if confirm and not executor._confirmed:
        assignment = [{
            "region_id": "region-1",
            "object_id": object_id,
            "target_slot": target_slot,
        }]
        confirmation = confirm(
            region_count=1,
            selected_object_count=1,
            assignments=assignment,
        )
        if not confirmation.get("success"):
            return {
                "success": False,
                "failure_type": "plan_not_confirmed",
                "message": (
                    "聚类计划确认失败: "
                    + str(confirmation.get("message", ""))
                ),
                "action": request.action,
            }
        executor._confirmed = True
    return request.tool(object_id=object_id, target_slot=target_slot)


def handle_reorient_object(
    executor: ActionExecutorLike, request: ActionRequest
) -> dict[str, Any]:
    return request.tool(object_id=request.params.get("object_id", ""))


def handle_registered_tool(
    executor: ActionExecutorLike, request: ActionRequest
) -> dict[str, Any]:
    """Call a newly registered tool whose parameters need no normalization."""
    return request.tool(**request.params)


BUILTIN_ACTION_HANDLERS = ActionHandlerRegistry({
    "generate_scene": handle_generate_scene,
    "analyze_region_density": handle_analyze_region_density,
    "plan_packing": handle_plan_packing,
    "start_batch_sorting": handle_start_batch_sorting,
    "get_scene_snapshot": handle_no_args,
    "get_scene_objects": handle_no_args,
    "reset_scene": handle_no_args,
    "reset_robot": handle_no_args,
    "verify": handle_verify,
    "check_bin_full": handle_check_bin_full,
    "sort_object": handle_sort_object,
    "reorient_object": handle_reorient_object,
})
