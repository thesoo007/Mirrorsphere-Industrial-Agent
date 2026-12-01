"""
执行工具 — Unity 高层命令 + 细粒度命令，真实对接
"""

import json
from typing import Any

_bridge = None  # UnityBridge 实例，由 main.py 注入
_task_id = None  # 当前任务的 task_id，由 main.py 注入


def set_bridge(bridge):
    global _bridge
    _bridge = bridge


def set_task_id(task_id: str):
    """由 main.py 在每个任务开始时注入 task_id，避免 WebSocket 命令携带空 ID"""
    global _task_id
    _task_id = task_id


def _make_task_id() -> str:
    """生成或返回当前 task_id"""
    global _task_id
    if _task_id:
        return _task_id
    import time
    _task_id = f"task-{int(time.time() * 1000)}"
    return _task_id


def _get_bridge():
    """真实对接：无 Unity 连接时明确抛错。connection_lost 是断线保护。"""
    if _bridge is None:
        raise ConnectionError("[execution] Unity 未连接，无法真实执行")
    return _bridge


# ══════════ 高层命令（Unity 管道，真实对接） ══════════

def generate_scene(scene_mode: str = "virtual",
                   object_count: int = 4,
                   seed: int = 0) -> dict[str, Any]:
    """生成场景（真实下发 Unity）。
    Args:
        scene_mode: "virtual" / "real_cubes"；object_count: 方块数量；seed: 布局种子
    """
    return _get_bridge().command(
        _make_task_id(), 1, "generate_scene",
        {"scene_mode": scene_mode, "object_count": object_count, "seed": seed},
    )


def plan_packing() -> dict[str, Any]:
    """BPP 装箱规划（真实下发 Unity）"""
    return _get_bridge().command(_make_task_id(), 2, "plan_packing")


def start_batch_sorting(expected_objects: int = 4,
                        deadline_ms: int = 120000,
                        sort_order: str = "",
                        priority_region: str = "") -> dict[str, Any]:
    """执行分拣装箱（真实下发 Unity）。sort_order/priority_region 为装箱顺序/优先区域。"""
    b = _get_bridge()
    # 发命令前刷新 scene_revision：plan_packing 等会递增版本，避免 scene_revision_conflict
    b.request_snapshot(_make_task_id())
    params: dict[str, Any] = {"expected_objects": expected_objects,
                              "deadline_ms": deadline_ms}
    if sort_order:
        params["sort_order"] = sort_order
    if priority_region:
        params["priority_region"] = priority_region
    return b.command(_make_task_id(), 3, "start_batch_sorting", params)


def get_scene_snapshot() -> dict[str, Any]:
    """获取场景快照"""
    snapshot = _get_bridge().request_snapshot()
    if snapshot and isinstance(snapshot, dict):
        return {"success": True, "message": "已获取场景快照", "snapshot": snapshot}
    return {"success": False, "message": "获取场景快照失败", "failure_type": "connection_lost"}


def reset_robot() -> dict[str, Any]:
    """机械臂复位：取消当前任务、打开夹爪、返回 Home 位姿（Unity EmergencyResetRobot）"""
    return _get_bridge().command(_make_task_id(), 9, "reset_robot")


def reset_scene() -> dict[str, Any]:
    """重置场景（兼容旧工具；Unity 新版优先使用 reset_robot）"""
    return _get_bridge().command(_make_task_id(), 0, "reset_scene")


def check_bin_full(bin_key=None) -> dict[str, Any]:
    """判断料箱是否装满（真实下发 Unity，读取真实填充状态）"""
    return _get_bridge().command(
        _make_task_id(), 5, "check_bin_full", {"bin_key": bin_key})


# ══════════ 细粒度命令（真实对接 Unity，需 Unity 端实现对应分支） ══════════

def sort_object(object_id: str, target_slot: dict | None = None) -> dict[str, Any]:
    """将单个物体放入料箱指定格位（如 {row:2, col:3}）。"""
    b = _get_bridge()
    # 逐件装箱前刷新 scene_revision（前一件完成后版本会递增）
    b.request_snapshot(_make_task_id())
    _params = {"object_id": object_id, "target_slot": target_slot}
    _res = b.command(
        _make_task_id(), 3, "sort_object", _params)
    # 打印实际发送参数与原始响应，供核对
    print(f"[sort_object] 发送 params: {json.dumps(_params, ensure_ascii=False)}")
    print(f"[sort_object] 原始响应: {json.dumps(_res, ensure_ascii=False)}")
    return _res


def reorient_object(object_id: str) -> dict[str, Any]:
    """把倒放/倾斜的物体翻正到正常姿态。"""
    return _get_bridge().command(
        _make_task_id(), 4, "reorient_object", {"object_id": object_id})


def capture_keyframe(phase: str = "Manual") -> dict[str, Any]:
    """请求 Unity 采集一张关键帧（可指定阶段 phase）。"""
    return _get_bridge().command(
        _make_task_id(), 8, "capture_keyframe", {"phase": phase})


def confirm_cluster_plan(region_count: int = 1, selected_object_count: int = 0,
                         assignments: list | None = None) -> dict[str, Any]:
    """请求 Unity 确认聚类装箱计划（assignments），确认后按序 sort_object。"""
    assignments = assignments or []
    return _get_bridge().command(
        _make_task_id(), 6, "confirm_cluster_plan",
        {"region_count": region_count,
         "selected_object_count": selected_object_count,
         "assignments": assignments})


