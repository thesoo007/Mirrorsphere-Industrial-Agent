# -*- coding: utf-8 -*-
"""距离参考分析工具（Agent 侧本地计算，不依赖 Unity 按序执行能力）。

基于 (x, z) 坐标做**纯距离**分析：找出空间上最集中的 n 个方块，
输出距离/紧凑度信息作为参考，供 LLM 自主决策装箱（AI 为重）。

输入物体坐标使用水平面 (x, z)：Unity 方块场景中 y 为固定高度，
托盘摆放位置由 x / z 决定。
"""

import math

from typing import Any

from src.tools.perception import get_scene_objects


def _as_points(objects: list[dict[str, Any]]) -> list[tuple[str, float, float]]:
    """提取 (object_id, x, z)；兼容 position_3d / pose_unity 两种坐标格式。"""
    points: list[tuple[str, float, float]] = []
    for obj in objects or []:
        oid = obj.get("id") or f"obj_{obj.get('target_id', '?')}"
        pose = obj.get("position_3d") or obj.get("pose_unity") or {}
        x = pose.get("x")
        z = pose.get("z")
        if x is None or z is None:
            continue
        try:
            points.append((str(oid), float(x), float(z)))
        except (TypeError, ValueError):
            continue
    return points


def _dist2(a: tuple[str, float, float], b: tuple[str, float, float]) -> float:
    """两点平方距离（避免开方）。a/b: (id, x, z)。"""
    dx = a[1] - b[1]
    dz = a[2] - b[2]
    return dx * dx + dz * dz


def analyze_region_density(
    objects: list[dict[str, Any]] | None = None,
    n: int = 2,
    batch_size: int = 4,
    sort_direction: str = "dense_first",
) -> dict[str, Any]:
    """基于纯距离选出最集中的 n 个方块，输出参考信息供 LLM 决策。

    Args:
        objects: 物体列表（含 id 与坐标）。为 None 时从 get_scene_objects() 拉取。
        n: 要选出的"最集中"方块数，默认 2。
        batch_size / sort_direction: 保留兼容参数，不再影响计算。

    Returns:
        含 dense_object_ids / distance_info / batches / summary 的参考结果。
    """
    if objects is None:
        objects = get_scene_objects().get("objects", [])
    points = _as_points(objects)
    if not points:
        return {"success": False, "message": "场景中无可分析的方块坐标",
                "object_count": 0, "n": n, "dense_object_ids": [],
                "sparse_object_ids": [], "distance_info": [], "batches": []}

    total = len(points)
    k = max(1, min(int(n), total))

    # 对每个方块作为候选中心，取离它最近的 k-1 个邻居 + 自身，评估紧凑度
    best_ids: list[str] | None = None
    best_score: float | None = None
    groups: list[dict[str, Any]] = []
    for i in range(total):
        dists = [(j, _dist2(points[i], points[j])) for j in range(total) if j != i]
        dists.sort(key=lambda x: x[1])
        members = [i] + [j for j, _ in dists[: k - 1]]
        cx = sum(points[j][1] for j in members) / len(members)
        cz = sum(points[j][2] for j in members) / len(members)
        # 紧凑度：组内各点到组中心的距离之和（越小越集中）
        score = sum(math.hypot(points[j][1] - cx, points[j][2] - cz) for j in members)
        ids = [points[j][0] for j in members]
        groups.append({"candidate": ids, "compactness": round(score, 4)})
        if best_score is None or score < best_score:
            best_score = score
            best_ids = ids

    dense_object_ids = list(best_ids or [])
    sparse_object_ids = [p[0] for p in points if p[0] not in dense_object_ids]

    summary = (
        f"距离参考分析完成：共 {total} 个方块。按纯距离选最集中的 {k} 个为 {dense_object_ids}"
        f"（紧凑度 {round(best_score, 4)}）；其余 {len(sparse_object_ids)} 个为 {sparse_object_ids}。"
    )

    batches = [
        {"priority": 1, "label": "最密集优先区", "object_ids": list(dense_object_ids)},
        {"priority": 2, "label": "其他区", "object_ids": sparse_object_ids},
    ]

    xs = [p[1] for p in points]
    zs = [p[2] for p in points]
    return {
        "success": True,
        "message": summary,
        "object_count": total,
        "n": k,
        "region_bounds": {"x_min": round(min(xs), 4), "x_max": round(max(xs), 4),
                          "z_min": round(min(zs), 4), "z_max": round(max(zs), 4)},
        "dense_object_ids": dense_object_ids,
        "sparse_object_ids": sparse_object_ids,
        "distance_info": groups,
        "batches": batches,
    }