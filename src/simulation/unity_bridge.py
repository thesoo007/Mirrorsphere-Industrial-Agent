"""
Unity 通信桥接适配器
封装 AgentCoordinator，为 perception.py / execution.py 提供同步接口

用法：
    bridge = UnityBridge()
    bridge.start()
    bridge.wait_handshake()
    snapshot = bridge.request_snapshot()
    result = bridge.command("task-001", step_id, "start_batch_sorting", params)
"""

import asyncio
import os
import threading
import time
import uuid


class UnityBridge:
    """后台线程运行 AgentCoordinator，主线程通过同步方法调用"""

    def __init__(self, token: str | None = None,
                 host: str = "0.0.0.0", port: int = 8765,
                 inspection_service=None, capture_dir=None):
        self._token = token or os.environ.get("AGENT_TOKEN", "")
        self._host = host
        self._port = port
        self._inspection_service = inspection_service
        self._capture_dir = capture_dir
        self._coordinator = None
        self._loop = None
        self._thread = None
        self.connected = False

    # ══════ 生命周期 ══════

    def start(self):
        """后台线程启动 AgentCoordinator WebSocket 服务"""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        time.sleep(0.5)

    def _run(self):
        from src.simulation.agent_ws_server import AgentCoordinator

        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        async def serve():
            self._coordinator = AgentCoordinator(
                self._token,
                inspection_service=self._inspection_service,
                capture_dir=self._capture_dir,
            )
            port = await self._coordinator.start(self._host, self._port)
            print(f"[Bridge] AgentCoordinator 监听 {self._host}:{port}")
            # 等待 Unity 握手
            try:
                await asyncio.wait_for(
                    self._coordinator.unity_ready.wait(), timeout=600)
                self.connected = True
                print("[Bridge] Unity 握手成功")
            except asyncio.TimeoutError:
                print("[Bridge] 等待 Unity 握手超时")

            await asyncio.Future()  # 永久运行

        self._loop.run_until_complete(serve())

    def wait_handshake(self, timeout: float = 300.0) -> bool:
        """阻塞等待 Unity 握手完成"""
        start = time.time()
        while not self.connected:
            if time.time() - start > timeout:
                return False
            time.sleep(0.2)
        return True

    # ══════ 同步接口（主线程调用） ══════

    def request_snapshot(self, task_id: str = None) -> dict | None:
        """同步获取场景快照"""
        if not self._coordinator or not self._loop:
            return None

        if not task_id:
            task_id = f"snap-{uuid.uuid4().hex[:12]}"

        async def _do():
            return await self._coordinator.request_snapshot(task_id)

        return self._run_sync(_do)

    def command(self, task_id: str, step_id: int, action: str,
                params: dict = None) -> dict:
        """同步发送命令并等待结果"""
        if not self._coordinator or not self._loop:
            return {"success": False, "failure_type": "connection_lost",
                    "message": "Unity 未连接"}

        async def _do():
            return await self._coordinator.command(
                task_id, step_id, action, params)

        return self._run_sync(_do)

    def run_batch(self, task_id: str = None) -> dict:
        """一键跑通 generate_scene → plan_packing → start_batch_sorting"""
        if not self._coordinator or not self._loop:
            return {"success": False, "failure_type": "connection_lost"}

        if not task_id:
            task_id = f"batch-{uuid.uuid4().hex[:12]}"

        async def _do():
            return await self._coordinator.run_industrial_batch(task_id)

        return self._run_sync(_do)

    def get_snapshot(self) -> dict | None:
        """获取已缓存的最新场景快照（非阻塞）"""
        if self._coordinator:
            return self._coordinator.snapshot
        return None

    def get_scene_revision(self) -> int:
        """获取当前场景版本号"""
        if self._coordinator:
            return self._coordinator.scene_revision
        return 1

    def get_recent_events(self) -> list[dict]:
        """获取最近的关键帧事件列表"""
        if self._coordinator:
            return list(self._coordinator.recent_events)
        return []

    def get_latest_critical_event(self) -> dict | None:
        """获取最近一条关键帧事件中第一个失败的，用于提前触发反思
        覆盖：Unity 失败事件 + 视觉模型（含确定性规则）的非 continue 决策"""
        for evt in reversed(self.get_recent_events()):
            # 1. Unity 关键帧失败阶段
            phase = evt.get("phase", "")
            if phase in ("failed", "grasp_failed", "placement_failed", "collision", "planning_failed"):
                return evt
            # 2. 视觉/规则 inspection 决策：非 continue 表示发现问题
            if evt.get("type") == "inspection_decision":
                decision = evt.get("decision", "continue")
                if decision in ("replan", "safe_retract", "abort"):
                    return evt
        return None

    # ══════ 内部辅助 ══════

    def _run_sync(self, coro_func, timeout: float = 180.0):
        """将异步协程投递到后台线程执行，主线程同步等待结果"""
        future = asyncio.run_coroutine_threadsafe(coro_func(), self._loop)
        try:
            return future.result(timeout=timeout)
        except asyncio.TimeoutError:
            return {"success": False, "failure_type": "ros_timeout",
                    "message": f"命令执行超时 ({timeout}s)"}
        except RuntimeError as e:
            return {"success": False, "failure_type": "connection_lost",
                    "message": str(e)}
