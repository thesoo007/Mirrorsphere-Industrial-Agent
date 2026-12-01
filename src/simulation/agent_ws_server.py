"""Agent-side WebSocket coordinator for the Unity industrial sorting twin.

The service only sends high-level commands to Unity.  Unity keeps ownership of
scene truth and ROS MoveIt execution.  Results are correlated by task_id and
step_id, never through a shared latest-result variable.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Any

import websockets
from websockets.server import ServerConnection

# 兼容补丁：确保项目根目录在 sys.path 中（无论从何处启动都能找到 src 包）
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.simulation.agent_observation import (
    InspectionService,
    ObservationAssembler,
    missing_pose_fields,
)


# 协议版本：与 Unity 端对齐
PROTOCOL_VERSION = "q8.1"
DEFAULT_TOKEN = ""


def _map_arm_state(phase: str) -> str:
    """映射 Unity 阶段到机械臂状态阶段: 抓取/移动/放置/空闲。"""
    p = (phase or "").strip()
    if p in ("PreGrasp", "Grasp", "GraspContactConfirmed"):
        return "抓取"
    if p in ("PickUp", "PostPlaceRetreat", "Transport"):
        return "移动"
    if p in ("PrePlace", "Place", "PlacementSettled"):
        return "放置"
    return "空闲"


def load_model_inspector(spec: str | None):
    """加载多模态模型回调（module:function 格式）"""
    if not spec:
        return None
    module_name, separator, function_name = spec.partition(":")
    if not separator or not module_name or not function_name:
        raise ValueError("--model-adapter must use module:function format")
    callback = getattr(importlib.import_module(module_name), function_name)
    if not callable(callback):
        raise TypeError(f"model adapter is not callable: {spec}")
    return callback


@dataclass(frozen=True)
class CommandKey:
    task_id: str
    step_id: int


class AgentCoordinator:
    def __init__(
        self,
        token: str,
        command_timeout_s: float = 150.0,
        inspection_service: InspectionService | None = None,
        capture_dir: str | Path | None = None,
    ) -> None:
        self.token = token
        self.command_timeout_s = command_timeout_s
        self.unity: ServerConnection | None = None
        self.unity_ready = asyncio.Event()
        self.snapshot_ready = asyncio.Event()
        self.snapshot: dict[str, Any] | None = None
        self.pending: dict[CommandKey, asyncio.Future[dict[str, Any]]] = {}
        self._message_index = 0
        self._last_command_revision = None
        self._server: websockets.Server | None = None
        # 关键帧事件记录：最近10条事件
        self.recent_events: list[dict[str, Any]] = []
        # 关键帧观测相关
        self.observations = ObservationAssembler(maximum_pending=20)
        self.inspection_service = inspection_service or InspectionService()
        self.capture_dir = Path(capture_dir) if capture_dir else None
        self._manual_kf_pending = False  # 手动采集关键帧标记(回发时避免触发 Unity 干预)
        self._arm_state = "空闲"  # 机械臂当前状态阶段(由阶段事件跟踪)

    def envelope(self, message_type: str) -> dict[str, Any]:
        self._message_index += 1
        return {
            "type": message_type,
            "protocol_version": PROTOCOL_VERSION,
            "session_id": "agent-industrial-001",
            "message_id": f"agent-{self._message_index:06d}",
            "timestamp_ms": int(time.time() * 1000),
        }

    async def start(self, host: str, port: int) -> int:
        self._server = await websockets.serve(self._handle_connection, host, port)
        return self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle_connection(self, websocket: ServerConnection) -> None:
        if self.unity is not None:
            await websocket.close(code=1013, reason="one Unity session is supported")
            return

        self.unity = websocket
        try:
            async for raw in websocket:
                if isinstance(raw, bytes):
                    # 二进制关键帧图片
                    try:
                        completed = self.observations.accept_binary(raw)
                    except ValueError:
                        # 纯 JPEG(无 ITKF 帧头): 用最近一条 keyframe_observation 元数据的 capture_id 配对
                        completed = self.observations.accept_binary_jpeg(raw)
                    if completed is not None:
                        await self._inspect_observation(completed)
                else:
                    message = json.loads(raw)
                    if message.get("type") == "keyframe_observation":
                        completed = self.observations.accept_metadata(message)
                        if completed is not None:
                            await self._inspect_observation(completed)
                    else:
                        await self._handle_message(message)
        except websockets.ConnectionClosed:
            pass
        finally:
            if self.unity is websocket:
                self.unity = None
                self.unity_ready.clear()
                self.snapshot_ready.clear()
                self._fail_pending("connection_lost", "Unity WebSocket disconnected")

    async def _inspect_observation(self, observation) -> None:
        """对收到的关键帧观测执行安全检查 + 可选视觉模型判断。

        流程：
        1. 配对 JSON + JPEG（已在 _handle_connection 完成）
        2. 校验必填位姿字段
        3. 返回 keyframe_receive_ack（区分图片/位姿/完整状态）
        4. 完整且校验通过才执行安全检查/视觉模型
        """
        capture_id = observation.capture_id

        # 1. 本地保存（JPG + JSON 同名）
        if self.capture_dir is not None:
            safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", capture_id)
            await asyncio.to_thread(self._save_observation, safe_id, observation)

        # 2. 校验位姿字段
        missing = missing_pose_fields(observation.metadata)
        image_received = bool(observation.jpeg)
        pose_received = len(missing) == 0
        accepted = image_received and pose_received

        # 3. 返回 keyframe_receive_ack
        ack = {
            "type": "keyframe_receive_ack",
            "protocol_version": PROTOCOL_VERSION,
            "session_id": "agent-industrial-001",
            "capture_id": capture_id,
            "complete": accepted,
            "accepted": accepted,
            "image_received": image_received,
            "pose_received": pose_received,
            "missing": missing,
            "timestamp_ms": int(time.time() * 1000),
        }
        await self._send(ack)
        print(json.dumps({"keyframe_ack": ack}, ensure_ascii=False))

        # 4. 数据完整才执行安全检查/推理
        if not accepted:
            return
        # 错误发生 + 收到新关键帧时，强制调用视觉模型配合判断
        error_context = self._has_recent_error()
        decision = await self.inspection_service.inspect(observation, force_model=error_context)
        # 关键帧 JSON 的 process_state 字段(code 英文 + name_zh 中文), 以该字段为主
        _ps = observation.metadata.get("process_state") or {}
        _arm_state = str(_ps.get("name_zh", "")) or decision.get("arm_state") or self._arm_state
        # 将 inspection 决策也记入 recent_events，供智能体反思模块感知
        self.recent_events.append({
            "type": "inspection_decision",
            "phase": decision.get("phase", observation.metadata.get("phase", "inspection")),
            "decision": decision.get("decision", "continue"),
            "source": decision.get("source", "deterministic"),
            "reason_codes": decision.get("reason_codes", []),
            "capture_id": decision.get("capture_id"),
            "reason": decision.get("reason", ""),
            "arm_state": _arm_state,
        })
        if len(self.recent_events) > 50:
            self.recent_events = self.recent_events[-50:]
        # 手动采集关键帧: 检查结果只本地记录/显示, 回发 Unity 用 continue 避免触发干预
        if self._manual_kf_pending:
            self._manual_kf_pending = False
            _sent = dict(decision)
            _sent["decision"] = "continue"
            _sent["reason_codes"] = list(decision.get("reason_codes", [])) + ["manual_capture"]
            await self._send(_sent)
        else:
            await self._send(decision)
        _d = str(decision.get("decision", "?"))
        _r = str(decision.get("reason", ""))
        _ph = decision.get("phase", observation.metadata.get("phase", "inspection"))
        _src = decision.get("source", "deterministic")
        print("\n========== [关键帧判断] ==========")
        print("  " + str(_d) + " - " + (_r or "(无)"))
        print("  阶段 : " + str(_ph) + " | 来源 : " + str(_src))
        print("=================================")
        print(json.dumps({"inspection": decision}, ensure_ascii=False))

    def _has_recent_error(self, window: int = 8) -> bool:
        """检测 recent_events 中最近是否有错误/失败事件。

        用于"错误发生 + 收到新关键帧"时强制调用视觉模型配合判断。
        """
        fail_phases = {"failed", "grasp_failed", "placement_failed",
                       "collision", "planning_failed"}
        for evt in reversed(self.recent_events[-window:]):
            if evt.get("phase") in fail_phases:
                return True
            if (evt.get("type") == "inspection_decision"
                    and evt.get("decision") in ("replan", "safe_retract", "abort")):
                return True
        return False

    def _save_observation(self, safe_id: str, observation) -> None:
        """保存关键帧图片和 JSON 到磁盘（用于调试/回放）"""
        assert self.capture_dir is not None
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        (self.capture_dir / f"{safe_id}.jpg").write_bytes(observation.jpeg)
        (self.capture_dir / f"{safe_id}.json").write_text(
            json.dumps(observation.metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    async def _handle_message(self, message: dict[str, Any]) -> None:
        message_type = message.get("type")
        if message_type == "hello":
            accepted = (
                message.get("protocol_version") == PROTOCOL_VERSION
                and message.get("token") == self.token
            )
            reply = self.envelope("ack")
            reply.update(
                {
                    "reply_to": message.get("message_id"),
                    "accepted": accepted,
                    "message": "Agent WebSocket handshake accepted" if accepted else "authentication failed",
                }
            )
            await self._send(reply)
            if accepted:
                self.unity_ready.set()
            else:
                await self.unity.close(code=1008, reason="authentication failed")
            return

        if message_type == "scene_snapshot":
            self.snapshot = message
            self.snapshot_ready.set()
            return

        if message_type in {"result", "error"}:
            task_id, step_id = message.get("task_id"), message.get("step_id")
            if isinstance(task_id, str) and isinstance(step_id, int):
                future = self.pending.pop(CommandKey(task_id, step_id), None)
                if future is not None and not future.done():
                    future.set_result(message)
            return

        if message_type == "event":
            phase = message.get("phase", "unknown")
            # 跟踪机械臂状态阶段: 按 stage 更新(抓取/移动/放置/空闲)
            _stage = str(message.get("stage", "") or "")
            if not _stage:
                _m = re.search(r"stage=(\w+)", str(message.get("message", "")))
                if _m:
                    _stage = _m.group(1)
            if _stage in ("PreGrasp", "Grasp"):
                self._arm_state = "抓取"
            elif _stage in ("PickUp", "PostPlaceRetreat"):
                self._arm_state = "移动"
            elif _stage in ("PrePlace", "Place"):
                self._arm_state = "放置"
            elif phase == "completed":
                self._arm_state = "空闲"
            # 注意：这是 Unity 的 event 阶段事件（不含图片），
            # 真正的关键帧（JSON+JPEG）会走 _inspect_observation 打印 keyframe_ack
            print(f"[AgentWS] 阶段事件: {phase} — {message.get('message', '')[:80]}")
            self.recent_events.append(message)
            if len(self.recent_events) > 50:
                self.recent_events = self.recent_events[-50:]

    async def _send(self, message: dict[str, Any]) -> None:
        if self.unity is None:
            raise ConnectionError("Unity is not connected")
        await self.unity.send(json.dumps(message, ensure_ascii=False, separators=(",", ":")))

    def _fail_pending(self, code: str, message: str) -> None:
        """断线时将未完成的命令标记为 paused，不伪造成功或失败（计划 §3.1）"""
        for future in self.pending.values():
            if not future.done():
                future.set_result({
                    "type": "error",
                    "code": code,
                    "message": message,
                    "recoverable": True,
                    "status": "paused",
                })
        self.pending.clear()

    async def request_snapshot(self, task_id: str) -> dict[str, Any]:
        await self.unity_ready.wait()
        self.snapshot_ready.clear()
        command = self.envelope("command")
        command.update(
            {
                "task_id": task_id,
                "step_id": 0,
                "scene_revision": self.scene_revision,
                "action": "get_scene_snapshot",
                "params": {},
            }
        )
        await self._send(command)
        await asyncio.wait_for(self.snapshot_ready.wait(), timeout=self.command_timeout_s)
        assert self.snapshot is not None
        return self.snapshot

    @property
    def scene_revision(self) -> int:
        return int(self.snapshot.get("scene_revision", 1)) if self.snapshot else 1

    async def command(
        self, task_id: str, step_id: int, action: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        await self.unity_ready.wait()
        # 手动采集关键帧: 标记, 回发关键帧检查结果时不触发 Unity 干预
        if action == "capture_keyframe":
            self._manual_kf_pending = True
        key = CommandKey(task_id, step_id)
        if key in self.pending:
            raise RuntimeError(f"duplicate task step: {key}")
        result: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self.pending[key] = result
        command = self.envelope("command")
        command.update(
            {
                "task_id": task_id,
                "step_id": step_id,
                "scene_revision": self.scene_revision,
                "action": action,
                "params": params or {},
            }
        )
        # 协议：scene_mode 必须放在 JSON 顶层，Unity 只读顶层 scene_mode
        # （仅放在 params 中会被 Unity 忽略，回退为 virtual）
        if params and "scene_mode" in params:
            command["scene_mode"] = params["scene_mode"]
        await self._send(command)
        try:
            response = await asyncio.wait_for(result, timeout=self.command_timeout_s)
        except asyncio.TimeoutError:
            # 超时后清理 pending，避免后续相同 task_id+step_id 报 duplicate task step 死循环
            self.pending.pop(key, None)
            raise
        # 返回完整原始响应（含 sort_diagnostics 的顶层 result 字段），让 Agent 能读取 result.failure_reason
        # （不再 raise，避免丢失结构化失败诊断）
        return response

    async def run_industrial_batch(
        self,
        task_id: str | None = None,
        scene_mode: str = "virtual",
        object_count: int = 4,
        seed: int = 0,
    ) -> dict[str, Any]:
        """一键跑通：快照 → 生成场景(scene_mode, object_count, seed) → 规划 → 分拣

                - object_count: 现实方块数量（1..15，默认 4）
        - seed: 固定随机布局（0 = Unity 自行选择）
        - expected_objects 使用 object_count，避免生成数与等待数不一致
        """
        if not 1 <= object_count <= 15:
            raise ValueError("object_count must be between 1 and 15")
        if not isinstance(seed, int):
            raise ValueError("seed must be an integer")

        task_id = task_id or f"industrial-{uuid.uuid4().hex[:12]}"
        await self.request_snapshot(task_id)
        await self.command(task_id, 1, "generate_scene", {
            "scene_mode": scene_mode,
            "object_count": object_count,
            "seed": seed,
        })
        await self.request_snapshot(task_id)
        await self.command(task_id, 2, "plan_packing")
        await self.request_snapshot(task_id)
        result = await self.command(
            task_id,
            3,
            "start_batch_sorting",
            {
                "expected_objects": object_count,
                "deadline_ms": int(self.command_timeout_s * 1000),
            },
        )
        await self.request_snapshot(task_id)
        return result


async def run_self_test() -> None:
    token = "self-test-token"
    coordinator = AgentCoordinator(token, command_timeout_s=3)
    port = await coordinator.start("127.0.0.1", 0)

    async def fake_unity() -> None:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as socket:
            await socket.send(json.dumps({
                "type": "hello", "protocol_version": PROTOCOL_VERSION,
                "message_id": "unity-hello", "token": token,
            }))
            assert json.loads(await socket.recv())["accepted"] is True
            revision = 1
            while True:
                command = json.loads(await socket.recv())
                if command["action"] == "get_scene_snapshot":
                    await socket.send(json.dumps({
                        "type": "scene_snapshot", "scene_revision": revision,
                        "objects": [], "placements": [],
                    }))
                    continue
                if command["action"] == "generate_scene":
                    revision += 1
                if command["action"] == "plan_packing":
                    revision += 1
                if command["action"] == "start_batch_sorting":
                    await socket.send(json.dumps({
                        "type": "event", "task_id": command["task_id"], "step_id": command["step_id"],
                        "phase": "planning",
                    }))
                    revision += 1
                await socket.send(json.dumps({
                    "type": "result", "task_id": command["task_id"], "step_id": command["step_id"],
                    "action": command["action"], "success": True, "scene_revision": revision,
                }))

    unity_task = asyncio.create_task(fake_unity())
    try:
        result = await coordinator.run_industrial_batch("self-test-task")
        assert result["success"] is True
        assert coordinator.snapshot is not None and coordinator.scene_revision == 4
        print("SELF_TEST_PASS task_id=self-test-task scene_revision=4")
    finally:
        unity_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await unity_task
        await coordinator.stop()


async def main_async(args: argparse.Namespace) -> None:
    if args.self_test:
        await run_self_test()
        return

    token = os.environ.get("AGENT_TOKEN", DEFAULT_TOKEN)
    if not token:
        raise RuntimeError("AGENT_TOKEN is required")
    inspection_service = InspectionService(
        model_inspector=load_model_inspector(args.model_adapter)
    )
    coordinator = AgentCoordinator(
        token,
        args.timeout,
        inspection_service=inspection_service,
        capture_dir=args.capture_dir,
    )
    port = await coordinator.start(args.host, args.port)
    print(f"Agent WebSocket server listening on {args.host}:{port}")
    try:
        await asyncio.wait_for(coordinator.unity_ready.wait(), timeout=args.wait_for_unity)
        print("Unity handshake accepted")
        if args.snapshot_only:
            task_id = args.task_id or f"snapshot-{uuid.uuid4().hex[:12]}"
            snapshot = await coordinator.request_snapshot(task_id)
            print(json.dumps(snapshot, ensure_ascii=False, indent=2))
            await asyncio.Future()
        elif args.run_batch:
            result = await coordinator.run_industrial_batch(
                task_id=args.task_id,
                scene_mode=args.scene_mode,
                object_count=args.object_count,
                seed=args.seed,
            )
            print(json.dumps(result, ensure_ascii=False))
        else:
            await asyncio.Future()
    finally:
        await coordinator.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unity industrial sorting Agent WebSocket coordinator")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--timeout", type=float, default=150.0)
    parser.add_argument("--wait-for-unity", type=float, default=300.0)
    parser.add_argument("--run-batch", action="store_true")
    parser.add_argument(
        "--scene-mode",
        default="virtual",
        help="Scene generation mode: virtual or real_cubes (default: virtual)",
    )
    parser.add_argument(
        "--object-count",
        type=int,
        default=4,
        help="Number of real cubes to generate; valid range is 1..15 (default: 4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic layout seed; 0 lets Unity choose its configured/random seed",
    )
    parser.add_argument("--snapshot-only", action="store_true", help="Request and print one Unity scene snapshot after handshake")
    parser.add_argument("--task-id")
    parser.add_argument(
        "--capture-dir",
        default="captures",
        help="Directory used to persist correlated keyframe JPG and JSON files",
    )
    parser.add_argument(
        "--model-adapter",
        help="Optional provider-neutral multimodal callback in module:function format",
    )
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
