"""
工具模块 — 工业智能体可调用的工具集
支持 Unity 高层命令 + 细粒度工具
"""

from src.tools.perception import (
    get_scene_objects,
    verify_object_state,
    set_bridge as perception_set_bridge,
)
from src.tools.execution import (
    generate_scene,
    plan_packing,
    start_batch_sorting,
    get_scene_snapshot,
    reset_scene,
    reset_robot,
    # 细粒度命令（真实对接 Unity）
    sort_object,
    reorient_object,
    capture_keyframe,
    confirm_cluster_plan,
    check_bin_full,
    set_bridge as execution_set_bridge,
)
from src.tools.density_analysis import analyze_region_density


def set_bridge(bridge):
    """同时注入 bridge 到 perception 和 execution 模块"""
    perception_set_bridge(bridge)
    execution_set_bridge(bridge)


# 工具注册表：action 名称 → 函数映射
TOOL_REGISTRY = {
    # Unity 高层命令
    "generate_scene": generate_scene,
    "plan_packing": plan_packing,
    "start_batch_sorting": start_batch_sorting,
    "get_scene_snapshot": get_scene_snapshot,
    "reset_scene": reset_scene,
    "reset_robot": reset_robot,
    # 区域密度分析（Agent 侧本地计算，生成"密集区优先"装箱批次计划）
    "analyze_region_density": analyze_region_density,
    # 细粒度命令（真实对接 Unity）
    "sort_object": sort_object,
    "reorient_object": reorient_object,
    "capture_keyframe": capture_keyframe,
    "confirm_cluster_plan": confirm_cluster_plan,
    "get_scene_objects": get_scene_objects,
    "verify": verify_object_state,
    "check_bin_full": check_bin_full,
}

__all__ = [
    "generate_scene", "plan_packing", "start_batch_sorting",
    "get_scene_snapshot", "reset_scene", "reset_robot",
    "get_scene_objects", "verify_object_state",
    "analyze_region_density",
    "check_bin_full", "sort_object", "reorient_object",
    "set_bridge", "TOOL_REGISTRY",
]
