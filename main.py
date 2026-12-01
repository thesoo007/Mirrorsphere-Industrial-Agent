"""
工业智能体 - 主入口
串联NLU指令解析 → 任务分解 → 执行决策 → 状态感知与反思 的全流程
"""

import os
import sys
import time
from typing import Any

from src.nlu_parser import NLUParser
from src.task_planner import TaskPlanner
from src.action_executor import ActionExecutor
from src.state_reflector import StateReflector
from src.runtime import AgentRuntime, GoalSpec, RuntimeOutcome
from src.runtime.conversation import ConversationState
from src.runtime.policy import PolicyEngine
from src.runtime.semantics.compiler import GoalCompiler
from src.runtime.semantics.grounding import GroundingValidator
from src.runtime.semantics.plan_compiler import SemanticPlanCompiler
from src.tools.perception import get_scene_objects
from src.llm_client import load_config
from memory.short_term import ShortTermMemory
from memory.long_term import LongTermMemory
from memory.episodic import build_episode


class IndustrialAgent:
    """工业智能体主类，负责协调各模块的全流程执行"""

    def __init__(self, use_llm: bool = False, connect_unity: bool = False) -> None:
        self.use_llm = use_llm
        self.bridge = None

        self.config = load_config()
        memory_config = self.config.get("memory", {})

        self.memory = ShortTermMemory()
        self.long_term = LongTermMemory(
            retrieval_enabled=memory_config.get("retrieval_enabled", True),
            retrieval_limit=memory_config.get("retrieval_limit", 3),
            minimum_score=memory_config.get("minimum_score", 0.18),
            max_episodes=memory_config.get("max_episodes", 200),
        )
        self.nlu = NLUParser(use_llm=use_llm)
        self.planner = TaskPlanner(
            use_llm=use_llm,
            long_term_memory=self.long_term,
        )
        self.executor = ActionExecutor(memory=self.memory)
        self.reflector = StateReflector(
            memory=self.memory,
            long_term_memory=self.long_term,
            use_llm=use_llm,
        )
        runtime_config = self.config.get("agent_runtime", {})
        semantics_config = self.config.get("agent_semantics", {})
        self.runtime_config = runtime_config
        self.semantics_config = semantics_config
        self.conversation = ConversationState()
        self.goal_compiler = GoalCompiler(
            use_llm=use_llm and semantics_config.get("use_llm", True),
            config=self.config,
        )
        self.grounding_validator = GroundingValidator()
        self.semantic_plan_compiler = SemanticPlanCompiler()
        self.core_runtime = AgentRuntime(
            memory=self.memory,
            executor=self.executor,
            reflector=self.reflector,
            policy=PolicyEngine(
                allowed_actions=set(self.executor.tool_registry),
                max_consecutive_failures=runtime_config.get(
                    "max_consecutive_failures", 3
                ),
                max_no_progress_rounds=runtime_config.get(
                    "max_no_progress_rounds", 2
                ),
            ),
            max_iterations=runtime_config.get("max_iterations", 30),
            refresh_after_mutation=runtime_config.get(
                "refresh_after_mutation", False
            ),
        )
        self.runtime = self.core_runtime
        langgraph_config = runtime_config.get("langgraph", {}) or {}
        if langgraph_config.get("enabled", False):
            try:
                from src.runtime.control_graph import AgentControlGraphRuntime

                self.runtime = AgentControlGraphRuntime(
                    self.core_runtime,
                    use_checkpointer=langgraph_config.get(
                        "checkpointer", True
                    ),
                )
                print("[Runtime] LangGraph step graph enabled")
            except Exception as exc:
                self.runtime = self.core_runtime
                print(f"[Runtime] LangGraph 初始化失败，使用直接 Runtime: {exc}")
        self._last_scene_data: dict[str, Any] = {}

        # Unity 模式
        if connect_unity:
            from src.simulation.unity_bridge import UnityBridge
            from src.tools import set_bridge
            from src.simulation.agent_observation import InspectionService
            from src.simulation.vision_adapter import inspect_keyframe

            unity_cfg = self.config.get("unity", {})
            # 挂载智谱视觉模型：关键帧图片先做确定性安全检查，再调用 GLM-4V 看图判断
            inspection_service = InspectionService(
                model_inspector=inspect_keyframe,
            )
            unity_token = (
                unity_cfg.get("token")
                or os.environ.get("AGENT_TOKEN", "")
            )
            if not unity_token:
                raise RuntimeError("AGENT_TOKEN or unity.token is required")
            self.bridge = UnityBridge(
                token=unity_token,
                host=unity_cfg.get("host", "0.0.0.0"),
                port=unity_cfg.get("port", 8765),
                inspection_service=inspection_service,
                capture_dir=unity_cfg.get(
                    "capture_dir",
                    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "captures"),
                ),
            )
            self.bridge.start()
            timeout = unity_cfg.get("connection_timeout", 300)
            if not self.bridge.wait_handshake(timeout=timeout):
                print("[Agent] 等待 Unity 握手超时（未连接 Unity，感知/执行将报错，请连接 Unity）")
            else:
                set_bridge(self.bridge)
                print("[Agent] Unity 桥接已就绪")

        # 初始化数据库
        from src.database.client import init_db
        init_db()

    def run(self, instruction: str) -> dict[str, Any]:
        print("\n" + "=" * 60)
        print("  工业智能体 - 任务开始")
        print(f"  指令: \"{instruction}\"")
        print(f"  模式: {'LLM增强' if self.use_llm else '规则匹配（离线）'}")
        print("=" * 60)
        outcome_reason = ""

        self.memory.start_task(instruction)
        # 清空上个任务残留的执行状态（如"只装较密集"白名单），避免跨任务误判
        self.executor.reset_task()

        # 注入 task_id 到执行工具，避免 WebSocket 命令携带空 ID
        from src.tools import execution as execution_module
        execution_module.set_task_id(self.memory.task_id)

        # === Step 1: NLU指令解析 ===
        intent = self.nlu.parse(instruction)
        self.memory.store_parsed_intent(intent)

        # 数据库：创建任务记录
        from src.database.client import create_task_run as db_create_task_run
        db_create_task_run(
            run_id=self.memory.task_id,
            instruction_text=instruction,
            intent=intent.get("intent", ""),
        )

        # === Step 2: 感知场景 ===
        print("\n[感知] 正在获取场景物体信息...")
        if self.bridge:
            task_id = self.memory.task_id or f"task-{int(time.time())}"
            snapshot = self.bridge.request_snapshot(task_id)
            if snapshot:
                print("  [Bridge] 已从 Unity 获取实时场景数据")
        scene_data = get_scene_objects()
        self._last_scene_data = scene_data
        self.memory.store_scene_objects(scene_data["objects"])
        print(f"  场景中有 {scene_data['object_count']} 个物体:")
        for obj in scene_data["objects"]:
            pos = obj["position_3d"]
            print(f"    - {obj['class']}({obj['id']}) @ ({pos['x']},{pos['y']},{pos['z']}) [{obj['orientation']}]")
        print("  ✓ 场景感知完成")

        intent = self.conversation.resolve_intent(
            instruction,
            intent,
            scene_data,
        )
        semantic_goal = self.goal_compiler.compile(
            instruction,
            intent,
            scene_data,
            self.conversation.context_dict(),
        )
        grounding = self.grounding_validator.validate(
            semantic_goal,
            scene_data,
        )
        semantic_goal = grounding.goal
        for warning in grounding.warnings:
            print(f"  [语义] 警告: {warning}")
        if grounding.errors:
            for error in grounding.errors:
                print(f"  [语义] 接地校验失败: {error}")
            semantic_goal.unknowns = list(dict.fromkeys(
                semantic_goal.unknowns + grounding.errors
            ))
        intent.update(semantic_goal.to_intent_overrides())
        self.memory.store_parsed_intent(intent)

        # === Step 3: 任务分解（支持智能澄清通道 4.2） ===
        from src.clarification import ClarificationRequest
        task_sequence = []
        clarification_answer = ""
        max_clarify = 2
        clarify_count = 0
        blocking_grounding_errors = (
            grounding.errors
            and semantic_goal.intent in {"sort", "pick", "transport"}
        )
        if blocking_grounding_errors:
            outcome_reason = (
                "语义接地校验失败，未发送任何动作: "
                + "; ".join(grounding.errors)
            )
            print(f"\n  [安全停止] {outcome_reason}")
        else:
            while True:
                try:
                    task_sequence = self.planner.plan(
                        intent,
                        scene_data,
                        clarification_answer=clarification_answer,
                    )
                    break
                except ClarificationRequest as ce:
                    clarify_count += 1
                    print(f"\n  [澄清] 智能体需要向您确认：{ce.message}")
                    if clarify_count > max_clarify:
                        print(f"    （澄清次数已达上限 {max_clarify}，为避免无限重试，本次任务取消，请重新下指令）")
                        task_sequence = []
                        break
                    try:
                        answer = input("  请输入补充信息（输入 skip 跳过）: ").strip()
                    except (EOFError, OSError):
                        print("    （无交互输入，无法澄清，本次任务取消）")
                        task_sequence = []
                        break
                    if not answer or answer.lower() in ("skip", "跳过"):
                        clarification_answer = "（用户未补充，请按现有信息规划；若仍不确定请澄清）"
                    else:
                        # 累积多次澄清回答，避免后一次覆盖前一次（如先答"蓝色方块"再答"第二排第三格"）
                        clarification_answer = (clarification_answer + "；" if clarification_answer else "") + answer
        if task_sequence:
            task_sequence = self.semantic_plan_compiler.compile(
                task_sequence,
                semantic_goal,
                scene_data,
            )
        self.memory.store_task_sequence(task_sequence)
        if not task_sequence and not blocking_grounding_errors:
            outcome_reason = "任务未生成可执行步骤"

        goal = GoalSpec.from_semantic(
            self.memory.task_id,
            instruction,
            semantic_goal,
            intent,
        )
        if blocking_grounding_errors:
            runtime_outcome = RuntimeOutcome(
                status="stopped",
                reason=outcome_reason,
            )
        else:
            try:
                runtime_outcome = self.runtime.run(goal, scene_data)
            except Exception as exc:
                print(f"\n  [Runtime] 内部异常，任务安全停止: {exc}")
                runtime_outcome = RuntimeOutcome(
                    status="stopped",
                    reason=f"Runtime 内部异常: {exc}",
                )
        summary = self._finalize(
            runtime_outcome.status,
            runtime_outcome.reason,
        )
        summary["runtime"] = {
            "iterations": runtime_outcome.iterations,
            "trace": runtime_outcome.trace,
            "engine": getattr(
                self.runtime,
                "engine_name",
                "custom-runtime",
            ),
            "workflow": getattr(
                self.runtime,
                "last_graph_metadata",
                {},
            ),
        }
        self.conversation.record(
            instruction,
            intent,
            semantic_goal,
            self.memory.execution_history,
        )
        return summary


    def request_stop(self, reason: str = "用户请求停止") -> None:
        """Request a Runtime stop without sending any Unity command."""
        self.runtime.request_stop(reason)

    def _finalize(
        self,
        outcome_status: str = "success",
        outcome_reason: str = "",
    ) -> dict[str, Any]:
        summary = self.memory.get_summary()
        completed = bool(self.memory.task_sequence) and summary["remaining_steps"] == 0
        final_success = outcome_status == "success" and completed
        outcome = {
            "status": outcome_status if not final_success else "success",
            "completed": completed,
            "final_success": final_success,
            "reason": outcome_reason,
        }
        summary["outcome"] = outcome

        print(f"\n{'=' * 60}")
        print("  任务执行完成")
        print(f"  任务ID: {summary['task_id']}")
        print(f"  总执行步骤: {summary['total_steps_executed']}")
        print(f"  成功: {summary['successes']} | 失败: {summary['failures']}")
        print(f"  剩余步骤: {summary['remaining_steps']}")
        print(f"  耗时: {summary['elapsed_time']:.2f}秒")
        print("=" * 60)

        print("\n  执行历史:")
        print(self.memory.get_history_summary())

        episode = build_episode(
            summary=summary,
            intent=self.memory.parsed_intent,
            scene_data=self._last_scene_data,
            task_sequence=self.memory.task_sequence,
            execution_history=self.memory.execution_history,
            outcome=outcome,
        )
        self.long_term.record_episode(episode)

        # 数据库：更新任务摘要
        from src.database.client import update_task_run as db_update_run
        db_update_run(
            self.memory.task_id,
            status=(
                "done" if final_success
                else "stopped" if outcome_status in {"stopped", "cancelled"}
                else "completed_with_errors"
            ),
            failures=summary.get("failures", 0),
        )

        return summary


def main() -> None:
    connect_unity = "--unity" in sys.argv

    print("=" * 60)
    print("  工业环境下物体感知识别与指令交互型智能体")
    if connect_unity:
        print("  模式: Unity 虚拟环境联调")
    else:
        print("  v1.0 - 纯文本运行模式")
    print("=" * 60)

    use_llm = False
    if len(sys.argv) > 1 and sys.argv[1] == "--llm":
        config = load_config()
        api_key = config.get("llm", {}).get("api_key", "your-api-key-here")
        if api_key and api_key != "your-api-key-here":
            use_llm = True
            print(f"  模式: LLM增强 (模型: {config['llm']['model']})")
        else:
            print("  未配置API Key，使用规则匹配模式")
            print("  提示: 编辑 config.yaml 填入API Key后使用 --llm 参数启动")
    else:
        print("  模式: 规则匹配（离线模式）")
        print("  提示: 使用 python main.py --llm 启动LLM增强模式")

    print("  输入 'quit' 或 'exit' 退出")
    print("  输入 'stats' 查看长期记忆统计")
    print("  输入 'clear' 清空长期记忆")
    print()

    agent = IndustrialAgent(use_llm=use_llm, connect_unity=connect_unity)

    demo_instructions = [
        "帮我把左侧的扳手放到料箱第三个格子中",
        "帮我把滚柱放到料箱的第二个格子中",
        "帮我搬运一下料箱盒",
    ]

    if not connect_unity:
        print("  可用测试指令:")
        for i, instr in enumerate(demo_instructions, 1):
            print(f"    {i}. {instr}")
        print()
    else:
        print("  请输入分类/分拣/查询等自然语言指令")
        print()

    while True:
        try:
            user_input = input(">> 请输入指令: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "q"):
                print("再见！")
                break
            if user_input.lower() == "stats":
                stats = agent.long_term.get_stats()
                print("\n  长期记忆统计:")
                print(f"    总任务数: {stats['total_tasks']}")
                print(f"    成功率: {stats['success_rate']:.1%}")
                print(f"    成功/部分成功/失败: "
                      f"{stats.get('successful_tasks', 0)}/"
                      f"{stats.get('partial_tasks', 0)}/"
                      f"{stats.get('failed_tasks', 0)}")
                print(f"    完整任务经验: {stats.get('episodes_count', 0)}")
                print(f"    经验检索: {'开启' if stats.get('retrieval_enabled') else '关闭'}")
                print(f"    失败案例: {stats['failure_cases_count']}")
                print(f"    常见失败类型: {stats.get('common_failures', {})}")
                continue
            if user_input.lower() == "clear":
                agent.long_term.clear()
                print("  长期记忆已清空")
                continue
            if user_input.isdigit():
                idx = int(user_input) - 1
                if 0 <= idx < len(demo_instructions):
                    user_input = demo_instructions[idx]
                    print(f"  选择: {user_input}")
                else:
                    print(f"  无效选择，请输入1-{len(demo_instructions)}")
                    continue

            start_time = time.time()
            agent.run(user_input)
            total_time = time.time() - start_time
            print(f"\n  总耗时: {total_time:.2f}秒")
            print()
        except KeyboardInterrupt:
            print("\n\n  用户中断，再见！")
            break
        except Exception as e:
            print(f"\n  [错误] {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
