"""
模块4：状态感知与反思模块（计划 §4.3 + §5）
分析执行结果，判断成功/失败，输出结构化决策
失败码细粒度9种，每种对应不同恢复策略
"""

import json
from typing import Any

from src.llm_client import chat_completion, parse_json_response, load_config
from prompts.reflection_prompt import (
    REFLECTION_SYSTEM_PROMPT,
    REFLECTION_USER_PROMPT_TEMPLATE,
)
from memory.short_term import ShortTermMemory
from memory.long_term import LongTermMemory
from memory.retrieval import format_reflection_context
from src.database.client import create_reflection_record as db_create_reflection

# Unity 管道支持的高层命令（反思修正步骤只能用这些）
UNITY_ACTIONS = {
    "generate_scene", "plan_packing", "start_batch_sorting",
    "get_scene_snapshot", "reset_scene", "verify", "get_scene_objects",
}

# 反思修正步骤允许的动作白名单：高层命令 + 真实细粒度命令（第一版能力）。
CORRECTION_ACTIONS = UNITY_ACTIONS | {
    "sort_object", "reorient_object", "check_bin_full",
}

# ─── 基于计划 §4.3 的结构化决策类型 ───
DECISION_TYPES = {
    "success": "任务成功，继续下一步",
    "retry_with_same_grasp": "保持当前抓取方案，微调参数后重试",
    "retry_with_new_grasp": "更换抓取姿态或目标放置位后重试",
    "reobserve": "重新获取场景数据后再决策",
    "safe_stop": "无法恢复，安全停止",
    "human_intervention": "需要人工介入",
}

# ─── 9种失败码及其恢复策略 ───
FAILURE_RECOVERY = {
    # ROS/规划层
    "planning_failed": {"decision": "reobserve", "max_retry": 1,
                        "reason_code": "R1", "action": "规划失败：获取快照→重新规划→最多重试一次"},
    "planning_timeout": {"decision": "reobserve", "max_retry": 2,
                        "reason_code": "R2", "action": "降低候选数量或请求安全停止"},
    # 执行/抓取层
    "grasp_failed": {"decision": "retry_with_same_grasp", "max_retry": 3,
                    "reason_code": "G1", "action": "调整夹爪行程、抓取高度或目标姿态"},
    "object_dropped": {"decision": "retry_with_new_grasp", "max_retry": 2,
                      "reason_code": "D1", "action": "重新感知掉落位置，不复用旧坐标"},
    "object_lost": {"decision": "reobserve", "max_retry": 2,
                   "reason_code": "L1", "action": "请求重新识别，低置信度时停止"},
    "grasp_not_confirmed": {"decision": "retry_with_same_grasp", "max_retry": 2,
                           "reason_code": "G2", "action": "重新确认夹爪状态"},
    # 放置层
    "placement_failed": {"decision": "retry_with_new_grasp", "max_retry": 3,
                        "reason_code": "P1", "action": "更换放置位或调整放置姿态"},
    "transport_failed": {"decision": "retry_with_new_grasp", "max_retry": 2,
                        "reason_code": "T1", "action": "先抬升并确认工件是否仍被夹持"},
    # ── 固定失败重规划规则──
    "place_tilted": {"decision": "retry_with_new_grasp", "max_retry": 3,
                   "reason_code": "P2", "action": "放置倾倒：翻正后重新放入（reorient_object→sort_object）"},
    "slot_occupied": {"decision": "reobserve", "max_retry": 2,
                    "reason_code": "P3", "action": "格位占用：获取快照→选择新格位→sort_object"},
    "bin_full": {"decision": "reobserve", "max_retry": 1,
                "reason_code": "P4", "action": "料箱已满：暂停并报告箱体资源不足（第一版无搬运/换箱能力）"},
    "reorient_failed": {"decision": "reobserve", "max_retry": 1,
                       "reason_code": "RO1", "action": "翻正失败：获取快照→最多重试一次→abort"},
    # ── Unity 统一失败类型（补充未覆盖项，见方案 §2.2）──
    "object_not_found": {"decision": "reobserve", "max_retry": 2,
                       "reason_code": "O1", "action": "目标物体不存在：重新感知场景"},
    "target_slot_invalid": {"decision": "retry_with_new_grasp", "max_retry": 2,
                          "reason_code": "TS1", "action": "格位非法：选择合法格位后 sort_object"},
    "target_or_placement_invalid": {"decision": "safe_stop", "max_retry": 0,
                                    "reason_code": "TP1", "action": "目标物块或格位无效(诊断全通过): Unity 端执行问题，安全停止，不无限重试"},
    "invalid_params": {"decision": "reobserve", "max_retry": 2,
                     "reason_code": "IP1", "action": "参数非法：检查命令参数后重试"},
    "execution_failed": {"decision": "retry_with_new_grasp", "max_retry": 2,
                       "reason_code": "EX1", "action": "执行失败：获取快照后重试当前步骤"},
    # 安全/通信层
    "collision": {"decision": "safe_stop", "max_retry": 0,
                 "reason_code": "C1", "action": "禁止执行，修改约束后重新规划"},
    "collision_risk": {"decision": "safe_stop", "max_retry": 0,
                      "reason_code": "C2", "action": "禁止执行，修改约束后重新规划"},
    "scene_revision_conflict": {"decision": "reobserve", "max_retry": 2,
                               "reason_code": "S1", "action": "场景版本冲突，重新请求快照"},
    "busy": {"decision": "reobserve", "max_retry": 3,
            "reason_code": "B1", "action": "机械臂忙碌，等待后重新检查"},
    "planner_busy": {"decision": "reobserve", "max_retry": 2,
                     "reason_code": "B2", "action": "规划器忙碌: 等待后重试"},
    "object_not_ready": {"decision": "reobserve", "max_retry": 2,
                         "reason_code": "O2", "action": "目标物块未就绪: 获取快照确认状态"},
    "ros_timeout": {"decision": "retry_with_new_grasp", "max_retry": 2,
                   "reason_code": "R3", "action": "ROS规划超时，降低期望后重试"},
    "communication_timeout": {"decision": "reobserve", "max_retry": 3,
                             "reason_code": "CM1", "action": "保持安全状态，等待重连"},
    "connection_lost": {"decision": "human_intervention", "max_retry": 0,
                       "reason_code": "CM2", "action": "连接丢失，等待人工接管"},
    # 未知/不支持的
    "unknown_action": {"decision": "reobserve", "max_retry": 1,
                      "reason_code": "U1", "action": "未知动作，重新感知场景后重新规划"},
    "invalid_command": {"decision": "reobserve", "max_retry": 2,
                       "reason_code": "IC1", "action": "命令缺少必填字段，重新检查参数后重试"},
}


def rule_based_reflection(
    step: dict[str, Any],
    result: dict[str, Any],
    memory: ShortTermMemory,
) -> dict[str, Any]:
    """基于规则的反思（输出结构化决策 + correction_steps 兼容旧流程）"""
    is_success = result.get("success", False)
    if is_success:
        return {
            "step_status": "success",
            "decision": "success",
            "reason_code": None,
            "confidence": 1.0,
            "next_action": "continue",
            "max_retry": 0,
            "failure_reason": None,
            "correction_steps": [],
        }

    failure_type = result.get("failure_type", "unknown")
    failure_msg = result.get("message", "")
    recovery = FAILURE_RECOVERY.get(
        failure_type,
        {"decision": "reobserve", "max_retry": 2, "reason_code": "UNKNOWN", "action": "重新感知场景"},
    )

    decision = recovery["decision"]
    max_retry = recovery["max_retry"]
    reason_code = recovery["reason_code"]

    # 转换为兼容旧系统的 correction_steps
    correction_steps = _decision_to_steps(decision, failure_type, step)

    return {
        "step_status": "failed",
        "decision": decision,
        "reason_code": reason_code,
        "confidence": 0.85,
        "next_action": recovery["action"],
        "max_retry": max_retry,
        "failure_reason": failure_msg,
        "correction_steps": correction_steps,
    }


def _decision_to_steps(decision: str, failure_type: str, step: dict) -> list[dict]:
    """将结构化决策转换为修正步骤（兼容旧执行循环）"""
    action = step.get("action", "")
    params = step.get("params", {})
    object_id = params.get("object_id") or params.get("target_part_id")
    bin_id = params.get("bin_id") or params.get("bin_key")

    # ── 固定失败重规划（仅重规划当前步骤，不整批重做）──
    if failure_type == "place_tilted":
        steps = []
        if object_id:
            steps.append({"step": "C1", "action": "reorient_object",
                          "params": {"object_id": object_id},
                          "reason": "放置倾倒，先翻正物体"})
        steps.append({"step": "C2", "action": "sort_object",
                      "params": {"object_id": object_id,
                                 "target_slot": params.get("target_slot")},
                      "reason": "重新放入正确格位"})
        return steps
    if failure_type == "slot_occupied":
        return [
            {"step": "C1", "action": "get_scene_snapshot", "params": {},
             "reason": "格位占用：获取最新快照"},
            {"step": "C2", "action": "sort_object",
             "params": {"object_id": object_id, "target_slot": params.get("target_slot")},
             "reason": "选择新空余格位后放入"},
        ]
    if failure_type == "reorient_failed":
        return [
            {"step": "C1", "action": "get_scene_snapshot", "params": {},
             "reason": "翻正失败：重新获取快照"},
            {"step": "C2", "action": "reorient_object",
             "params": {"object_id": object_id}, "reason": "最多重试一次翻正"},
        ]
    if failure_type == "bin_full":
        return [
            {"step": "C1", "action": "check_bin_full", "params": {"bin_key": bin_id},
             "reason": "料箱已满：复核填充状态"},
            {"step": "C2", "action": "verify", "params": {"check": "箱体资源不足，暂停并报告"},
             "reason": "第一版无搬运/换箱能力，报告资源不足"},
        ]

    if decision in ("retry_with_same_grasp", "retry_with_new_grasp"):
        return [
            {"step": "C1", "action": "plan_packing",
             "params": {}, "reason": "重新规划装箱方案与抓取策略"},
            {"step": "C2", "action": "start_batch_sorting",
             "params": {"expected_objects": 4, "deadline_ms": 120000},
             "reason": "基于新规划重新执行分拣"},
        ]
    elif decision == "reobserve":
        return [
            {"step": "C1", "action": "get_scene_snapshot",
             "params": {}, "reason": "重新获取场景完整状态"},
            {"step": "C2", "action": "plan_packing",
             "params": {}, "reason": "基于新数据重新规划"},
            {"step": "C3", "action": "start_batch_sorting",
             "params": {"expected_objects": 4, "deadline_ms": 120000},
             "reason": "重新执行分拣"},
        ]
    elif decision in ("safe_stop", "human_intervention"):
        return [
            {"step": "C1", "action": "verify",
             "params": {"check": "安全状态"},
             "reason": f"触发安全停止: {failure_type}"},
        ]
    else:
        return [
            {"step": "C1", "action": "verify",
             "params": {"check": "当前场景状态"},
             "reason": "重新感知"},
            {"step": "C2", "action": action,
             "params": params,
             "reason": f"重新执行 {action}"},
        ]


def _extract_failure_reason(result: dict) -> str:
    """从 Unity 响应的顶层 result 字段读取 failure_reason（sort_diagnostics.v1）。

    优先读结构化 result["result"]["failure_reason"]；否则从 message 字符串解析 Unity JSON 兜底。
    """
    _r = result.get("result")
    if isinstance(_r, dict) and _r.get("failure_reason"):
        return str(_r["failure_reason"])
    msg = str(result.get("message", ""))
    try:
        _i = msg.find("{")
        if _i >= 0:
            _data = json.loads(msg[_i:])
            _rr = _data.get("result")
            if isinstance(_rr, dict) and _rr.get("failure_reason"):
                return str(_rr["failure_reason"])
    except Exception:
        pass
    return ""


def _extract_sort_diagnostics(result: dict) -> dict:
    """从 Unity sort_object 失败响应解析 sort_diagnostics / sort_execution 诊断。

    依据 result.schema_version 区分失败阶段:
    - sort_diagnostics.v1: 同步前置校验失败(尚未进入 ROS/物理执行)
    - sort_execution.v1: 已进入规划或物理执行(planning_*/grasp_failed 等才归因 ROS)
    """
    _r = result.get("result")
    if not isinstance(_r, dict):
        msg = str(result.get("message", ""))
        try:
            _i = msg.find("{")
            if _i >= 0:
                _data = json.loads(msg[_i:])
                _r = _data.get("result") if isinstance(_data, dict) else None
        except Exception:
            _r = None
    if not isinstance(_r, dict):
        return {}
    _planner = _r.get("planner") or {}
    _sv = str(_r.get("schema_version", ""))
    # 仅识别这两个诊断版本，其他结构不算 sort 失败诊断
    if _sv not in {"sort_diagnostics.v1", "sort_execution.v1"}:
        return {}
    return {
        "schema_version": _sv,
        "failure_reason": str(_r.get("failure_reason", "")),
        "failure_stage": str(_r.get("failure_stage", "")),
        "execution_started": _r.get("execution_started"),
        "ros_request_started": _planner.get("ros_request_started"),
        "object_valid": (_r.get("object") or {}).get("valid"),
        "placement_valid": (_r.get("placement") or {}).get("valid"),
        "marker_found": (_r.get("placement") or {}).get("marker_found"),
        "revision_match": (_r.get("scene") or {}).get("revision_match"),
    }


def _build_reflection_scene_context() -> tuple[str, str]:
    """构建反思用场景上下文：当前物体列表 + 料箱格位。

    反思 LLM 需要真实 object_id 与合法格位才能生成有效修正，否则会瞎猜
    （如 object_id='unknown'、target_slot={row:0,col:0}）。失败时返回兜底文本。
    """
    current_scene_desc = "（无法获取场景）"
    bin_layout_desc = "（无料箱格位信息）"
    try:
        from src.tools.perception import get_scene_objects
        _scene = get_scene_objects()
        _objs = _scene.get("objects", [])
        if _objs:
            current_scene_desc = "\n".join(
                f"  - {o.get('class', '?')}({o.get('id', '?')}) 姿态:{o.get('orientation', '?')}"
                for o in _objs[:20])
        _bl = (_scene.get("scene_info") or {}).get("bin_layout") or {}
        _r, _c = _bl.get("rows"), _bl.get("columns")
        if _r and _c:
            _occ = _bl.get("occupied_slots") or []
            _od = "、".join(f"{o.get('row')}排{o.get('col')}列"
                            for o in _occ if isinstance(o, dict))
            bin_layout_desc = f"料箱{_r}行×{_c}列（行列从1开始）"
            bin_layout_desc += f"，已占用格位：{_od}" if _od else "，当前无占用格位"
    except Exception:
        pass
    return current_scene_desc, bin_layout_desc


class StateReflector:
    """状态感知与反思模块"""

    def __init__(self, memory: ShortTermMemory,
                 long_term_memory: LongTermMemory | None = None,
                 use_llm: bool = True) -> None:
        self.memory = memory
        self.long_term = long_term_memory
        self.use_llm = use_llm
        self.config = load_config()

    def reflect(self, step: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        step_num = step.get("step", "?")
        action = step.get("action", "?")
        target = step.get("target", "?")
        expected = step.get("expected_outcome", "?")
        actual_status = "成功" if result.get("success") else "失败"
        actual_msg = result.get("message", "")
        failure_type = result.get("failure_type", "unknown")
        task_id = self.memory.task_id
        memory_failures: list[dict[str, Any]] = []
        memory_context = format_reflection_context([])

        print(f"\n  [模块4-反思] 步骤{step_num} [{action}] {target}")
        print(f"         预期: {expected}")
        print(f"         实际: {actual_status} - {actual_msg[:80]}")

        # 视觉模型配合：失败 + 关键帧视觉判断时，把视觉决策附加到反思上下文
        visual = result.get("visual_decision")
        if visual:
            _v_decision = visual.get("decision", "?")
            _v_reason = visual.get("reason", "") or ", ".join(visual.get("reason_codes", []))
            print(f"         视觉模型: {visual.get('source', 'multimodal_model')} → {_v_decision} | {_v_reason}")
            _v_note = f"[视觉模型判断: {_v_decision} - {_v_reason}]" if _v_reason else f"[视觉模型判断: {_v_decision}]"
            actual_msg = (actual_msg + " " + _v_note) if actual_msg else _v_note

        if not result.get("success") and self.long_term is not None:
            try:
                memory_failures = self.long_term.retrieve_failures(
                    action=action,
                    failure_type=failure_type,
                    instruction=self.memory.instruction,
                )
                if memory_failures:
                    print(
                        f"         记忆: 已检索到 "
                        f"{len(memory_failures)} 条相似失败经验"
                    )
                memory_context = format_reflection_context(memory_failures)
            except Exception as exc:
                print(f"         记忆: 失败经验检索异常，继续无记忆反思: {exc}")

        if result.get("success"):
            print("         判断: ✓ 成功，继续下一步")
            reflection = {"step_status": "success", "decision": "success",
                          "reason_code": None, "confidence": 1.0,
                          "next_action": "continue", "max_retry": 0,
                          "failure_reason": None, "correction_steps": []}
        else:
            # 特殊失败码：target_or_placement_invalid（Unity sort_diagnostics 显示参数全 valid 仍失败 -> Unity 端执行问题）
            # 不得用相同参数无限重试（联调(1).md line 364），直接 safe_stop 并附诊断原因
            if failure_type == "target_or_placement_invalid":
                _diag = _extract_sort_diagnostics(result)
                _reason = _diag.get("failure_reason", "") or _extract_failure_reason(result)
                _schema = _diag.get("schema_version", "")
                _started = _diag.get("execution_started")
                # 依据 schema_version 判断失败阶段（diagnostics.v1 未进入 ROS，execution.v1 才进入）
                _stage = ("已进入规划/物理执行(ROS)" if "sort_execution" in _schema
                          else "同步前置校验(未进入 ROS)")
                print(f"         诊断: {_schema or 'sort_diagnostics.v1'} failure_reason={_reason or '未知'} "
                      f"execution_started={_started} ({_stage}), 安全停止(不归因ROS轨迹规划, 需核对Unity前置校验)")
                reflection = {
                    "step_status": "failed",
                    "decision": "safe_stop",
                    "reason_code": "TP1",
                    "confidence": 0.9,
                    "next_action": "stop",
                    "max_retry": 0,
                    "failure_reason": _reason,
                    "schema_version": _schema,
                    "execution_started": _started,
                    "correction_steps": [],
                }
            elif failure_type == "ros_timeout":
                # Unity 已进入 planning 但 180s 超时未返回，属执行链路问题；不无限重试（对齐 target_or_placement_invalid 策略）
                print("         诊断: ROS 执行超时(Unity 已进入 planning 但未在时限内返回), 安全停止(避免长时重试)")
                reflection = {
                    "step_status": "failed",
                    "decision": "safe_stop",
                    "reason_code": "R3",
                    "confidence": 0.9,
                    "next_action": "stop",
                    "max_retry": 0,
                    "failure_reason": actual_msg,
                    "correction_steps": [],
                }
            elif failure_type == "planning_failed":
                # ROS 轨迹校验失败（如 stage_count），属 Unity/ROS 端规划问题，重试无意义；安全停止
                print("         诊断: ROS 轨迹校验失败(Unity/ROS 端规划问题), 安全停止(不无限重试)")
                reflection = {
                    "step_status": "failed",
                    "decision": "safe_stop",
                    "reason_code": "R1",
                    "confidence": 0.9,
                    "next_action": "stop",
                    "max_retry": 0,
                    "failure_reason": actual_msg,
                    "correction_steps": [],
                }
            elif self.use_llm:
                try:
                    # 反思时注入真实场景上下文 + 料箱格位，避免 LLM 瞎猜 object_id / 格位（对应 4.1 延伸）
                    _scene_desc, _bin_desc = _build_reflection_scene_context()
                    user_prompt = REFLECTION_USER_PROMPT_TEMPLATE.format(
                        task_goal=self.memory.instruction,
                        step_num=step_num, action=action, target=target,
                        expected_outcome=expected,
                        actual_status=actual_status,
                        actual_result=actual_msg,
                        current_scene=_scene_desc,
                        bin_layout=_bin_desc,
                        memory_experiences=memory_context,
                        history_summary=self.memory.get_history_summary(),
                    )
                    response = chat_completion(
                        system_prompt=REFLECTION_SYSTEM_PROMPT,
                        user_prompt=user_prompt,
                        config=self.config, temperature=0.3,
                    )
                    parsed = parse_json_response(response)
                    # 装箱完成 / 料箱已满: LLM 判定任务已完成 -> 安全停止(成功结束, 非失败)
                    _dec = str(parsed.get("decision", "")).lower()
                    if _dec in ("safe_stop", "stop", "complete", "done", "bin_full_done"):
                        print("         判断: 装箱任务完成(装满即止), 安全停止")
                        reflection = {
                            "step_status": "success",
                            "decision": "safe_stop",
                            "reason_code": parsed.get("reason_code", "BIN_FULL_DONE"),
                            "confidence": parsed.get("confidence", 0.9),
                            "next_action": "stop",
                            "max_retry": 0,
                            "failure_reason": None,
                            "correction_steps": [],
                        }
                        return reflection
                    # 智能澄清通道(4.2): 反思时 LLM 无法确定修正方向 -> 返回澄清标记, 交执行循环询问用户
                    elif parsed.get("clarification"):
                        reflection = {
                            "step_status": "failed",
                            "decision": "clarification_request",
                            "reason_code": "CLARIFY",
                            "confidence": 0.7,
                            "next_action": "clarify",
                            "max_retry": 0,
                            "failure_reason": actual_msg,
                            "clarification": str(parsed["clarification"]),
                            "correction_steps": [],
                        }
                    elif "error" in parsed:
                        reflection = rule_based_reflection(step, result, self.memory)
                    else:
                        cs_list = parsed.get("correction_steps", [])
                        # 仅保留当前 Correction Action 白名单中的动作
                        filtered = [cs for cs in cs_list
                                    if cs.get("action", "") in CORRECTION_ACTIONS]
                        if not filtered:
                            # LLM 生成的修正全是非法动作，降级为规则模板
                            reflection = rule_based_reflection(step, result, self.memory)
                        else:
                            reflection = {
                                "step_status": "failed",
                                "decision": parsed.get("decision", "reobserve"),
                                "reason_code": parsed.get("reason_code", "LLM"),
                                "confidence": parsed.get("confidence", 0.7),
                                "next_action": parsed.get("next_action", "reobserve"),
                                "max_retry": parsed.get("max_retry", 2),
                                "failure_reason": actual_msg,
                                "correction_steps": filtered[:3],
                            }
                except Exception as e:
                    print(f"          LLM调用异常，降级: {e}")
                    reflection = rule_based_reflection(step, result, self.memory)
            else:
                reflection = rule_based_reflection(step, result, self.memory)

        correction_steps = reflection.get("correction_steps", [])
        decision = reflection.get("decision", "reobserve")
        reason_code = reflection.get("reason_code", "?")

        if correction_steps:
            print("         判断: ✗ 失败")
            print(f"         决策: {DECISION_TYPES.get(decision, decision)} (reason={reason_code}, confidence={reflection.get('confidence', '?')})")
            print(f"         修正方案 ({len(correction_steps)}步):")
            for cs in correction_steps:
                print(f"           → [{cs.get('action','?')}] {cs.get('reason','')[:60]}")
        elif decision in ("safe_stop", "human_intervention"):
            print(f"         判断: ✗ 失败（{decision}）")
            print(f"         决策: {DECISION_TYPES.get(decision, decision)} (reason={reason_code}, confidence={reflection.get('confidence', '?')})")
            print("         无修正方案，安全停止")
        else:
            print("         判断: ✓ 成功")

        # 数据库：写入反思记录
        if not result.get("success"):
            db_create_reflection(
                step_id=f"step-{task_id}-{step_num}-1",
                trigger_reason=failure_type,
                llm_input={"step": step, "result": result},
                corrected_plan=correction_steps,
                accepted=True,
            )

        # 长期记忆
        if self.long_term and not result.get("success"):
            self.long_term.record_failure(
                action=action,
                failure_type=failure_type,
                failure_message=actual_msg,
                correction=correction_steps,
                context={"step": step, "result": result, "decision": decision},
            )

        if memory_failures:
            reflection["memory_evidence"] = [
                item.get("task_id", "") for item in memory_failures
            ]

        return reflection
