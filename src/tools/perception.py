"""
感知工具（读取 Unity 实时场景数据）
"""

from typing import Any

# 场景样例数据（保留兼容旧接口）
_bridge = None  # UnityBridge 实例，由 main.py 注入


def set_bridge(bridge):
    """由 main.py 注入 UnityBridge 实例"""
    global _bridge
    _bridge = bridge


def _classify_orientation(pose: dict) -> str:
    """从欧拉角/四元数推算姿态分类 normal / upside_down / tilted。

    优先取 obj 自带 orientation 字段；否则按 roll/pitch（可由四元数推算）判断：
    |角|>135° → upside_down（倒放）；>45° → tilted（倾斜）；否则 normal。
    yaw（绕垂直轴）不影响倒放判断。
    """
    roll = pose.get("roll") if pose.get("roll") is not None else pose.get("roll_deg")
    pitch = pose.get("pitch") if pose.get("pitch") is not None else pose.get("pitch_deg")
    if roll is None or pitch is None:
        quat = pose.get("quaternion_xyzw") or pose.get("quaternion")
        if quat and len(quat) >= 4:
            try:
                import math
                qx, qy, qz, qw = (float(v) for v in quat[:4])
                roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)) * 180 / math.pi
                pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx)))) * 180 / math.pi
            except (TypeError, ValueError):
                roll = pitch = None
    if roll is None and pitch is None:
        return "normal"
    m = max(abs(float(roll or 0)), abs(float(pitch or 0)))
    if m > 135:
        return "upside_down"
    if m > 45:
        return "tilted"
    return "normal"


def _from_unity_snapshot(snapshot: dict) -> dict:
    """将 Unity scene_snapshot → 内部标准格式（保持向后兼容）"""
    objects = []
    for obj in snapshot.get("objects", []):
        pose = obj.get("pose_unity") or obj.get("pose_unity_world") or {}
        tid = obj.get("target_id")
        # 保留 Unity 原始 id（协议对齐：sort_object/reorient 等命令用 Unity 的 object_id 才能找到物体），
        # 仅在 Unity 未提供 id 时兜底用 target_id / class 生成。
        raw_id = obj.get("id")
        if raw_id:
            oid = raw_id
        elif isinstance(tid, int):
            oid = f"obj_{tid:03d}"
        else:
            oid = f"obj_{obj.get('class') or '?'}"
        # 兼容 position_m: [x,y,z] 与 x/y/z 两种坐标格式（方案 §4）
        pm = pose.get("position_m")
        pos_x = pose.get("x") if "x" in pose else (pm[0] if isinstance(pm, list) and len(pm) > 0 else 0.0)
        pos_y = pose.get("y") if "y" in pose else (pm[1] if isinstance(pm, list) and len(pm) > 1 else 0.0)
        pos_z = pose.get("z") if "z" in pose else (pm[2] if isinstance(pm, list) and len(pm) > 2 else 0.0)
        # 姿态：优先用 Unity 直接给的 orientation；否则从姿态（四元数/欧拉角）推算倒放/倾斜
        orientation = obj.get("orientation") or _classify_orientation(pose) or "normal"
        objects.append({
            "id": oid,
            "target_id": tid,
            "class": obj.get("class", "未知"),
            "class_id": obj.get("class_id"),
            "state": obj.get("state"),
            "active": obj.get("active", True),
            "position_3d": {"x": pos_x, "y": pos_y, "z": pos_z},
            "orientation": orientation,
            "confidence": 1.0,
            "region": "",
            "grasp_pose": {
                "x": pos_x + 0.05, "y": pos_y,
                "z": pos_z, "roll": 0, "pitch": 0, "yaw": pose.get("yaw_deg", 0),
            },
            "grasp_profile_id": obj.get("grasp_profile_id", ""),
        })

    placements = []
    for p in snapshot.get("placements", []):
        placements.append({
            "placement_id": p.get("placement_id"),
            "state": p.get("state"),
            "class_constraint": p.get("class_constraint", ""),
        })

    return {
        "objects": objects,
        "scene_info": {
            "robot": snapshot.get("robot", {}),
            "placements": placements,
            "scene_revision": snapshot.get("scene_revision", 1),
            "bin_layout": snapshot.get("bin_layout") or {},
        },
        "object_count": len(objects),
    }


# ══════════ 公共感知函数 ══════════

def get_scene_objects() -> dict[str, Any]:
    """获取场景中所有物体（真实对接 Unity）"""
    if not _bridge:
        raise ConnectionError("[perception] Unity 未连接，无法获取真实场景")
    snapshot = _bridge.get_snapshot()
    if not snapshot:
        raise ConnectionError("[perception] 场景快照为空（Unity 未推送 scene_snapshot）")
    result = _from_unity_snapshot(snapshot)
    result["success"] = True
    result["message"] = "已从 Unity 获取场景物体"
    return result


def verify_object_state(object_id: str = None,
                        check_position: dict = None) -> dict[str, Any]:
    """验证物体的当前状态"""
    scene = get_scene_objects()
    if object_id:
        for obj in scene.get("objects", []):
            if obj["id"] == object_id or str(obj.get("target_id")) == object_id:
                return {
                    "success": True, "object": obj,
                    "state": obj.get("state", "unknown"),
                    "position": obj["position_3d"],
                }
        return {"success": False, "message": f"未找到物体: {object_id}"}

    return {
        "success": True,
        "scene_objects": scene.get("objects", []),
        "placements": scene.get("scene_info", {}).get("placements", []),
    }
