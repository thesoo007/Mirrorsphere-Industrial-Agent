"""Binary image framing and keyframe metadata correlation."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


MAGIC = b"ITKF"
HEADER_BYTES = 6


@dataclass(frozen=True)
class CompletedObservation:
    capture_id: str
    metadata: dict[str, Any]
    jpeg: bytes


def encode_binary_frame(capture_id: str, jpeg: bytes) -> bytes:
    capture_bytes = capture_id.encode("utf-8")
    if not capture_bytes or len(capture_bytes) > 65535:
        raise ValueError("capture_id must contain 1..65535 UTF-8 bytes")
    if not jpeg:
        raise ValueError("jpeg payload is empty")
    return MAGIC + len(capture_bytes).to_bytes(2, "big") + capture_bytes + jpeg


def decode_binary_frame(frame: bytes) -> tuple[str, bytes]:
    if len(frame) <= HEADER_BYTES or frame[:4] != MAGIC:
        raise ValueError("invalid keyframe binary magic")
    capture_length = int.from_bytes(frame[4:6], "big")
    payload_offset = HEADER_BYTES + capture_length
    if capture_length == 0 or payload_offset >= len(frame):
        raise ValueError("invalid keyframe binary length")
    capture_id = frame[HEADER_BYTES:payload_offset].decode("utf-8")
    return capture_id, frame[payload_offset:]


# 必填位姿字段：位置必须为 [x, y, z]，四元数必须为 [qx, qy, qz, qw]
_REQUIRED_POSE_FIELDS = (
    "target.pose_unity_world",
    "target.pose_ros_base",
    "robot.tcp_pose_unity_world",
    "robot.tcp_pose_ros_base",
    "camera.pose_unity_world",
    "objects[*].pose_unity_world",
)


def _check_vector(value: Any, count: int) -> bool:
    """值必须是长度为 count 的数值列表"""
    return (
        isinstance(value, list)
        and len(value) == count
        and all(isinstance(item, (int, float)) for item in value)
    )


def missing_pose_fields(metadata: dict[str, Any]) -> list[str]:
    """校验关键帧元数据中的必填位姿字段。

    返回缺失/非法字段路径列表；空列表表示全部必填位姿字段都合法。

    判定规则：
    - position_m 必须是 3 个数 [x, y, z]
    - quaternion_xyzw 必须是 4 个数 [qx, qy, qz, qw]
    - objects[*].pose_unity_world.position_m 必须存在且为 3 个数
    """
    missing: list[str] = []

    def _check_pose(path: str, pose: Any) -> None:
        if not isinstance(pose, dict):
            missing.append(path)
            return
        pos = pose.get("position_m")
        if not _check_vector(pos, 3):
            missing.append(f"{path}.position_m")
        # 四元数字段名可能是 quaternion_xyzw 或 quaternion
        quat = pose.get("quaternion_xyzw", pose.get("quaternion"))
        if not _check_vector(quat, 4):
            missing.append(f"{path}.quaternion_xyzw")

    # target / robot / camera 顶层位姿
    target = metadata.get("target") or {}
    _check_pose("target.pose_unity_world", target.get("pose_unity_world"))
    _check_pose("target.pose_ros_base", target.get("pose_ros_base"))

    robot = metadata.get("robot") or {}
    _check_pose("robot.tcp_pose_unity_world", robot.get("tcp_pose_unity_world"))
    _check_pose("robot.tcp_pose_ros_base", robot.get("tcp_pose_ros_base"))

    camera = metadata.get("camera") or {}
    _check_pose("camera.pose_unity_world", camera.get("pose_unity_world"))

    # objects 列表中每个物体的位姿
    objects = metadata.get("objects")
    if not isinstance(objects, list):
        missing.append("objects")
    else:
        for idx, obj in enumerate(objects):
            if isinstance(obj, dict):
                _check_pose(f"objects[{idx}].pose_unity_world", obj.get("pose_unity_world"))
            else:
                missing.append(f"objects[{idx}]")

    return missing


class ObservationAssembler:
    """Pairs JSON metadata and JPEG frames without relying on arrival timing."""

    def __init__(self, maximum_pending: int = 20) -> None:
        if maximum_pending < 1:
            raise ValueError("maximum_pending must be positive")
        self.maximum_pending = maximum_pending
        self._metadata: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._images: OrderedDict[str, bytes] = OrderedDict()

    def accept_metadata(
        self, metadata: dict[str, Any]
    ) -> CompletedObservation | None:
        capture_id = metadata.get("capture_id")
        if metadata.get("type") != "keyframe_observation" or not isinstance(capture_id, str):
            raise ValueError("invalid keyframe metadata")
        self._metadata[capture_id] = metadata
        self._metadata.move_to_end(capture_id)
        self._trim(self._metadata)
        return self._take_if_complete(capture_id)

    def accept_binary(self, frame: bytes) -> CompletedObservation | None:
        capture_id, jpeg = decode_binary_frame(frame)
        self._images[capture_id] = jpeg
        self._images.move_to_end(capture_id)
        self._trim(self._images)
        return self._take_if_complete(capture_id)

    def accept_binary_jpeg(
        self, jpeg: bytes, capture_id: str | None = None
    ) -> CompletedObservation | None:
        """兼容纯 JPEG(无 ITKF 帧头): 若无 capture_id, 用最近一条未配对元数据的 capture_id 配对。"""
        if capture_id is None and self._metadata:
            capture_id = next(reversed(self._metadata))
        if capture_id is None:
            return None
        self._images[capture_id] = jpeg
        self._images.move_to_end(capture_id)
        self._trim(self._images)
        return self._take_if_complete(capture_id)

    def _take_if_complete(self, capture_id: str) -> CompletedObservation | None:
        metadata = self._metadata.get(capture_id)
        jpeg = self._images.get(capture_id)
        if metadata is None or jpeg is None:
            return None
        del self._metadata[capture_id]
        del self._images[capture_id]
        return CompletedObservation(capture_id, metadata, jpeg)

    def _trim(self, pending: OrderedDict) -> None:
        while len(pending) > self.maximum_pending:
            pending.popitem(last=False)
