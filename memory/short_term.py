"""
短期记忆模块
存储当前任务的上下文信息，包括：
- 任务ID和原始指令
- 已解析的意图
- 任务步骤序列
- 当前执行进度
- 已完成步骤的记录
- 每次执行和反思的完整历史
"""

import time
from typing import Any


class ShortTermMemory:
    """短期记忆：单次任务的上下文管理"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """重置所有短期记忆"""
        self.task_id: str = ""
        self.instruction: str = ""
        self.parsed_intent: dict[str, Any] = {}
        self.task_sequence: list[dict[str, Any]] = []
        self.current_step_index: int = 0
        self.completed_steps: list[dict[str, Any]] = []
        self.failed_steps: list[dict[str, Any]] = []
        self.scene_objects: list[dict[str, Any]] = []
        self.execution_history: list[dict[str, Any]] = []
        self.start_time: float = 0.0

    def start_task(self, instruction: str, task_id: str | None = None) -> None:
        """开始一个新任务"""
        self.reset()
        self.task_id = task_id or f"task_{int(time.time())}"
        self.instruction = instruction
        self.start_time = time.time()

    def store_parsed_intent(self, intent: dict[str, Any]) -> None:
        """存储解析后的意图"""
        self.parsed_intent = intent

    def store_task_sequence(self, sequence: list[dict[str, Any]]) -> None:
        """存储任务步骤序列"""
        self.task_sequence = sequence
        self.current_step_index = 0

    def store_scene_objects(self, objects: list[dict[str, Any]]) -> None:
        """存储当前场景物体信息"""
        self.scene_objects = objects

    def record_step_execution(
        self,
        step: dict[str, Any],
        status: str,
        result: dict[str, Any],
    ) -> None:
        """记录步骤执行结果"""
        record = {
            "step": step,
            "status": status,
            "result": result,
            "timestamp": time.time() - self.start_time,
        }
        self.execution_history.append(record)

        if status == "success":
            self.completed_steps.append(record)
        else:
            self.failed_steps.append(record)

    def get_current_step(self) -> dict[str, Any] | None:
        """获取当前待执行的步骤"""
        if self.current_step_index < len(self.task_sequence):
            return self.task_sequence[self.current_step_index]
        return None

    def advance_step(self) -> None:
        """移动到下一个步骤"""
        self.current_step_index += 1

    def insert_correction_steps(
        self, correction_steps: list[dict[str, Any]]
    ) -> None:
        """在当前位置插入修正步骤"""
        insert_idx = self.current_step_index
        # 修正步骤使用负数编号或 "C" 前缀
        for cs in correction_steps:
            self.task_sequence.insert(insert_idx, cs)
            insert_idx += 1

    def is_complete(self) -> bool:
        """检查所有原始步骤是否已完成"""
        return self.current_step_index >= len(self.task_sequence)

    def get_summary(self) -> dict[str, Any]:
        """获取当前任务执行摘要"""
        total_steps = len(self.completed_steps) + len(self.failed_steps)
        return {
            "task_id": self.task_id,
            "instruction": self.instruction,
            "total_steps_executed": total_steps,
            "successes": len(self.completed_steps),
            "failures": len(self.failed_steps),
            "remaining_steps": len(self.task_sequence) - self.current_step_index,
            "elapsed_time": time.time() - self.start_time,
        }

    def get_history_summary(self) -> str:
        """获取历史步骤的简要描述（用于Prompt）"""
        if not self.execution_history:
            return "（尚无历史记录）"

        lines = []
        for record in self.execution_history:
            step_info = record["step"]
            status = record["status"]
            step_num = step_info.get("step", "?")
            action = step_info.get("action", "?")
            target = step_info.get("target", "?")
            result_msg = record.get("result", {}).get("message", "")
            symbol = "✓" if status == "success" else "✗"
            lines.append(f"  Step {step_num} [{action}] {target} → {symbol} {result_msg}")
        return "\n".join(lines)