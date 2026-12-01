"""
模块2：任务分解器
结合解析后的意图和场景感知结果，生成任务步骤序列
"""

import re
from typing import Any

from memory.long_term import LongTermMemory
from memory.retrieval import format_planning_context
from src.llm_client import chat_completion, parse_json_response, load_config
from prompts.planner_prompt import PLANNER_SYSTEM_PROMPT, PLANNER_USER_PROMPT_TEMPLATE
from src.clarification import ClarificationRequest


def _parse_count(quantity) -> int:
    """从 NLU 的 quantity/约束里解析方块数量 n；无法确定时默认 2。"""
    if not quantity:
        return 2
    s = str(quantity)
    m = re.search(r"(\d+)", s)
    if m:
        return max(1, int(m.group(1)))
    _digit = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9}
    for ch in s:
        if ch in _digit:
            return _digit[ch]
    return 2


def _get_sort_order(intent_result: dict) -> str | None:
    """从指令/约束解析装箱方向。返回 sort_order 或 None（非顺序装箱）。"""
    instr = str(intent_result.get("instruction", ""))
    cons = intent_result.get("constraints", []) or []
    joined = " ".join([instr] + [str(c) for c in cons])
    if any(k in joined for k in ("从右往左", "从右到左", "从右至左")):
        return "right_to_left"
    if any(k in joined for k in ("从左往右", "从左到右", "从左至右")):
        return "left_to_right"
    if any(k in joined for k in ("从上到下", "从上往下", "由上到下", "自上而下")):
        return "top_to_bottom"
    if any(k in joined for k in ("从下到上", "从下往上", "自下而上")):
        return "bottom_to_top"
    if any(k in joined for k in ("蛇形", "zigzag", "回字形", "s形")):
        return "zigzag"
    return None


def _deterministic_sort(
    sequence: list[dict[str, Any]],
    scene_data: dict[str, Any],
    intent_result: dict[str, Any],
) -> list[dict[str, Any]]:
    """顺序装箱指令 -> 用场景坐标确定性排序 sort_object 步骤并重分配格位。

    只重排 sequence 中 sort_object 步骤的相对顺序（其他步骤位置不变），
    按 x 为左右、z 为上下排序。避免 LLM 对接近坐标判断方向错误。
    """
    order = _get_sort_order(intent_result)
    if not order:
        return sequence
    objs = scene_data.get("objects", [])
    pos: dict[str, tuple[float, float]] = {}
    for o in objs:
        pp = o.get("position_3d") or {}
        try:
            pos[o.get("id")] = (float(pp.get("x", 0.0)), float(pp.get("z", 0.0)))
        except (TypeError, ValueError):
            pos[o.get("id")] = (0.0, 0.0)
    idxs = [i for i, st in enumerate(sequence) if st.get("action") == "sort_object"]
    if not idxs:
        return sequence

    def _oid(st: dict) -> str:
        return str((st.get("params") or {}).get("object_id") or st.get("target") or "")

    keyed = [(_oid(sequence[i]), sequence[i]) for i in idxs]
    if order == "left_to_right":
        keyed.sort(key=lambda t: pos.get(t[0], (0.0, 0.0))[0])
    elif order == "right_to_left":
        keyed.sort(key=lambda t: -pos.get(t[0], (0.0, 0.0))[0])
    elif order == "top_to_bottom":
        keyed.sort(key=lambda t: -pos.get(t[0], (0.0, 0.0))[1])
    elif order == "bottom_to_top":
        keyed.sort(key=lambda t: pos.get(t[0], (0.0, 0.0))[1])
    else:  # zigzag 简化按 x 升序
        keyed.sort(key=lambda t: pos.get(t[0], (0.0, 0.0))[0])
    seq = list(sequence)
    new_steps = []
    for i, (oid, st) in enumerate(keyed):
        col = i + 1
        ns = dict(st)
        ns["target"] = oid
        ns["params"] = dict(st.get("params") or {})
        ns["params"]["target_slot"] = {"row": 1, "col": col}
        ns["expected_outcome"] = f"将{oid}放入第1行第{col}列"
        new_steps.append(ns)
    for i, ns in zip(idxs, new_steps):
        seq[i] = ns
    print(f"  [确定性排序] 检测到装箱方向 {order}，按场景坐标重排 {len(new_steps)} 个 sort_object：")
    for i, ns in zip(idxs, new_steps):
        slot = ns["params"]["target_slot"]
        print(f"    步骤{i+1}: {ns["target"]} -> ({slot["row"]},{slot["col"]})")
    return seq


# 无LLM时使用的规则模板：根据意图类型生成任务序列
def rule_based_plan(
    intent_result: dict[str, Any],
    scene_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    基于规则模板的任务分解（LLM不可用时的兜底方案）
    
    Args:
        intent_result: NLU解析后的意图
        scene_data: 场景感知数据
    
    Returns:
        任务步骤序列
    """
    target_object = intent_result.get("target_object", "未知物体")
    intent_type = intent_result.get("intent", "pick_and_place")
    
    # 从场景数据中获取目标物体的信息
    objects = scene_data.get("objects", [])
    matching_objects = [obj for obj in objects if obj.get("class") == target_object]

    # 系统操作（复位/生成场景）不应受"目标物体不存在"检查影响
    system_intents = {"reset_robot", "reset_scene", "generate_scene", "query", "capture_keyframe"}
    # 如果场景中没有匹配的物体，返回查询场景的步骤
    if not matching_objects and intent_type not in system_intents:
        class_names = sorted(set(obj["class"] for obj in objects))
        return [
            {"step": 1, "action": "get_scene_objects", "target": "场景",
             "params": {}, "expected_outcome": "获取场景中所有物体信息"},
            {"step": 2, "action": "verify", "target": "场景状态",
             "params": {"check": f"场景中无{target_object}，可用物体：{', '.join(class_names)}"},
             "expected_outcome": f"确认场景中无{target_object}"},
        ]
    
    # 判断场景是否已有真实物体（Unity 已提供真值，则跳过 generate_scene 避免重置场景）
    scene_has_objects = bool(objects)

    if intent_type in ("reset_scene", "reset_robot"):
        # 机械臂复位（Unity 当前支持 reset_robot → EmergencyResetRobot）
        return [
            {"step": 1, "action": "reset_robot", "target": "机械臂",
             "params": {}, "expected_outcome": "取消当前任务、打开夹爪、机械臂返回 Home 位姿"},
            {"step": 2, "action": "get_scene_snapshot", "target": "验证",
             "params": {}, "expected_outcome": "复位后重新获取场景快照，避免使用旧 scene_revision"},
        ]
    elif intent_type == "generate_scene":
        # 生成新场景（带 scene_mode，Unity 根据顶层 scene_mode 决定 virtual/real_cubes）
        scene_mode = intent_result.get("scene_mode", "virtual")
        object_count = intent_result.get("object_count", 4)
        seed = intent_result.get("seed", 0)
        return [
            {"step": 1, "action": "generate_scene", "target": "场景",
             "params": {"scene_mode": scene_mode, "object_count": object_count, "seed": seed},
             "expected_outcome": f"生成场景（scene_mode={scene_mode}, object_count={object_count}, seed={seed}）"},
            {"step": 2, "action": "get_scene_snapshot", "target": "验证",
             "params": {}, "expected_outcome": "确认新场景已生成"},
        ]
    elif intent_type == "query":
        # 查询任务：直接返回，不需要抓取/放置步骤
        return [
            {"step": 1, "action": "get_scene_objects", "target": "场景",
             "params": {}, "expected_outcome": "获取场景中所有物体的列表和位置"},
            {"step": 2, "action": "verify", "target": "查询结果",
             "params": {"check": "确认已列出所有物体"},
             "expected_outcome": "已列出场景中所有物体"},
        ]
    elif intent_type == "capture_keyframe":
        # 关键帧：请求 Unity 采集指定阶段关键帧（系统操作走规则）
        phase = intent_result.get("phase", "Manual")
        return [
            {"step": 1, "action": "capture_keyframe", "target": f"关键帧({phase})",
             "params": {"phase": phase},
             "expected_outcome": f"请求 Unity 采集 {phase} 阶段关键帧"},
        ]
    elif intent_type == "transport":
        # 搬运任务 — Unity 管道，提前返回
        return [
            {"step": 1, "action": "get_scene_snapshot", "target": "料箱状态",
             "params": {}, "expected_outcome": "获取料箱当前状态"},
            {"step": 2, "action": "plan_packing", "target": "搬运方案",
             "params": {}, "expected_outcome": "规划搬运方案"},
            {"step": 3, "action": "start_batch_sorting", "target": "搬运执行",
             "params": {"expected_objects": 4, "deadline_ms": 120000},
             "expected_outcome": "完成搬运作业"},
            {"step": 4, "action": "get_scene_snapshot", "target": "验证",
             "params": {}, "expected_outcome": "确认搬运结果"},
        ]
    elif intent_type == "sort":
        # 分拣装箱任务 — Unity 管道，提前返回
        if scene_has_objects:
            # 场景已有物体（Unity 真值），跳过 generate_scene，直接用当前场景
            return [
                {"step": 1, "action": "get_scene_snapshot", "target": "当前场景",
                 "params": {}, "expected_outcome": "确认当前场景已有物体，无需重新生成"},
                {"step": 2, "action": "analyze_region_density", "target": "托盘区域",
                 "params": {}, "expected_outcome": "分析各区域方块密度，生成'密集区优先、边角区殿后'的装箱批次"},
                {"step": 3, "action": "plan_packing", "target": "装箱方案",
                 "params": {}, "expected_outcome": "BPP算法规划装箱放置位"},
                {"step": 4, "action": "start_batch_sorting", "target": "分拣执行",
                 "params": {"expected_objects": len(objects), "deadline_ms": 120000},
                 "expected_outcome": f"机械臂完成{len(objects)}个方块分拣装箱（密集区优先）"},
                {"step": 5, "action": "get_scene_snapshot", "target": "验证",
                 "params": {}, "expected_outcome": "获取最终场景状态确认结果"},
            ]
        return [
            {"step": 1, "action": "generate_scene", "target": "场景",
             "params": {}, "expected_outcome": "随机生成4个工业零件"},
            {"step": 2, "action": "plan_packing", "target": "装箱方案",
             "params": {}, "expected_outcome": "BPP算法规划装箱放置位"},
            {"step": 3, "action": "start_batch_sorting", "target": "分拣执行",
             "params": {"expected_objects": 4, "deadline_ms": 120000},
             "expected_outcome": "机械臂完成四物件分拣装箱"},
            {"step": 4, "action": "get_scene_snapshot", "target": "验证",
             "params": {}, "expected_outcome": "获取最终场景状态确认结果"},
        ]
    else:
        # 取放任务 (pick_and_place) — Unity 管道，提前返回
        if scene_has_objects:
            return [
                {"step": 1, "action": "get_scene_snapshot", "target": "当前场景",
                 "params": {}, "expected_outcome": "确认当前场景已有物体，无需重新生成"},
                {"step": 2, "action": "plan_packing", "target": "装箱方案",
                 "params": {}, "expected_outcome": "规划目标物体的放置方案"},
                {"step": 3, "action": "start_batch_sorting", "target": "取放执行",
                 "params": {"expected_objects": 4, "deadline_ms": 120000},
                 "expected_outcome": f"完成{target_object}的取放作业"},
                {"step": 4, "action": "get_scene_snapshot", "target": "验证",
                 "params": {}, "expected_outcome": "确认取放结果"},
            ]
        return [
            {"step": 1, "action": "generate_scene", "target": "场景",
             "params": {}, "expected_outcome": "生成或确认当前场景"},
            {"step": 2, "action": "plan_packing", "target": "装箱方案",
             "params": {}, "expected_outcome": "规划目标物体的放置方案"},
            {"step": 3, "action": "start_batch_sorting", "target": "取放执行",
             "params": {"expected_objects": 4, "deadline_ms": 120000},
             "expected_outcome": f"完成{target_object}的取放作业"},
            {"step": 4, "action": "get_scene_snapshot", "target": "验证",
             "params": {}, "expected_outcome": "确认取放结果"},
        ]
    
    # 插入姿态调整步骤（如果有倒放/姿态异常约束）


class TaskPlanner:
    """任务分解器"""

    def __init__(
        self,
        use_llm: bool = True,
        long_term_memory: LongTermMemory | None = None,
    ) -> None:
        """
        初始化任务分解器。
        
        Args:
            use_llm: 是否使用LLM（False时使用规则模板兜底）
        """
        self.use_llm = use_llm
        self.config = load_config()
        self.long_term_memory = long_term_memory

    def plan(
        self,
        intent_result: dict[str, Any],
        scene_data: dict[str, Any],
        clarification_answer: str = "",
    ) -> list[dict[str, Any]]:
        """
        根据意图和场景生成任务步骤序列。
        
        Args:
            intent_result: NLU解析后的意图
            scene_data: 场景感知数据
        
        Returns:
            任务步骤序列列表
        """
        print("\n[模块2-任务分解] 正在生成任务序列...")

        # 系统操作优先：reset_robot / generate_scene 等直接走规则模板，不交给 LLM
        # （LLM 不认识 reset_robot 等系统动作，会擅自生成 reset_scene 导致 Unity unsupported_action）
        if intent_result.get("intent") in ("reset_robot", "reset_scene", "generate_scene", "capture_keyframe"):
            print("  (系统操作指令 → 使用规则模板)")
            sequence = rule_based_plan(intent_result, scene_data)
        elif not self.use_llm:
            print("  (使用规则模板模式)")
            sequence = rule_based_plan(intent_result, scene_data)
        else:
            try:
                # 构建场景描述文本
                objects = scene_data.get("objects", [])
                scene_desc_lines = []
                for obj in objects:
                    pos = obj.get("position_3d", {})
                    scene_desc_lines.append(
                        f"  - {obj['class']}(id={obj['id']}, "
                        f"坐标({pos.get('x','?')},{pos.get('y','?')},{pos.get('z','?')}), "
                        f"姿态:{obj.get('orientation','?')})"
                    )
                scene_desc = "\n".join(scene_desc_lines) if scene_desc_lines else "（空场景）"

                # 区域件数统计：让 LLM 能判断"哪个区域零件最多"。
                # analyze_region_density 是 Agent 侧本地工具（LLM 不执行），故提前算好注入
                region_info = ""
                try:
                    # 距离参考分析：按纯距离选最集中的 n 个方块，结果作为参考喂给 LLM 自主决策
                    from src.tools.density_analysis import analyze_region_density
                    _n = _parse_count(intent_result.get("quantity", ""))
                    _rd = analyze_region_density(objects=objects, n=_n)
                    if _rd.get("success"):
                        region_info = _rd.get("message", "")
                except Exception:
                    region_info = ""

                # 料箱格位描述：让 LLM 知道格位布局与占用情况，精确放置才能选对 sort_object。
                # 数据来自最新 scene_snapshot 的 bin_layout（Unity 已公开，见 Unity 格位控制修改说明）
                bin_layout_desc = "（无料箱格位信息）"
                try:
                    _bl = (scene_data.get("scene_info") or {}).get("bin_layout") or {}
                    _rows = _bl.get("rows")
                    _cols = _bl.get("columns")
                    if _rows and _cols:
                        _occ = _bl.get("occupied_slots") or []
                        _occ_desc = "、".join(
                            f"{o.get('row')}排{o.get('col')}列"
                            for o in _occ if isinstance(o, dict)
                        )
                        bin_layout_desc = f"料箱{_rows}行×{_cols}列（行列均从1开始）"
                        bin_layout_desc += f"，已占用格位：{_occ_desc}" if _occ_desc else "，当前无占用格位"
                except Exception:
                    bin_layout_desc = "（无料箱格位信息）"

                dest = intent_result.get("destination", {})
                dest_str = dest.get("description", "无") if dest else "无"
                memory_experiences = self._build_memory_context(
                    intent_result, scene_data
                )

                user_prompt = PLANNER_USER_PROMPT_TEMPLATE.format(
                    intent=intent_result.get("intent", "pick_and_place"),
                    target_object=intent_result.get("target_object", "未知"),
                    action=intent_result.get("action", "未知"),
                    source_location=intent_result.get("source_location", "无"),
                    destination=dest_str,
                    constraints=", ".join(intent_result.get("constraints", [])) or "无",
                    quantity=intent_result.get("quantity", "一个"),
                    sort_order=intent_result.get("sort_order", "无"),
                    priority_region=intent_result.get("priority_region", "无"),
                    available_actions=self._build_available_actions(),
                    region_info=region_info,
                    bin_layout=bin_layout_desc,
                    user_instruction=intent_result.get("instruction", ""),
                    clarification_answer=clarification_answer,
                    memory_experiences=memory_experiences,
                    scene_objects=scene_desc,
                )
                
                response = chat_completion(
                    system_prompt=PLANNER_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    config=self.config,
                )
                result = parse_json_response(response)
                
                # 智能澄清通道（4.2）：LLM 无法确定目标物体/格位时输出 clarification → 抛给上层询问用户
                if result.get("clarification"):
                    raise ClarificationRequest(str(result["clarification"]))
                
                if "error" in result or "task_sequence" not in result:
                    print("  LLM规划失败，降级为规则模板")
                    sequence = rule_based_plan(intent_result, scene_data)
                else:
                    sequence = result["task_sequence"]
                    # 后处理1：强制给 generate_scene 步骤补上 scene_mode
                    # （LLM 常忽略该参数，缺了就退回 virtual 生成虚拟场景）
                    intent_scene_mode = intent_result.get("scene_mode", "virtual")
                    for s in sequence:
                        if s.get("action") == "generate_scene":
                            s.setdefault("params", {})["scene_mode"] = intent_scene_mode
                    # 后处理2：场景已有物体时，LLM 若生成 generate_scene 则替换为快照
                    # （避免 generate_scene 重置场景导致 scene_revision_conflict）
                    if objects and any(
                        s.get("action") == "generate_scene" for s in sequence
                    ):
                        print("  [修正] 场景已有物体，LLM 生成的 generate_scene 替换为 get_scene_snapshot")
                        for s in sequence:
                            if s.get("action") == "generate_scene":
                                s["action"] = "get_scene_snapshot"
                                s["target"] = "当前场景"
                                s["expected_outcome"] = "确认当前场景已有物体，无需重新生成"
                    # （注：不再强制注入密度分析步骤。装箱顺序/是否需要密度分析
                    #   完全由 LLM 依据用户指令自主决定，prompt 已引导其输出 sort_order）
                    # 后处理3：顺序装箱指令 -> 场景坐标确定性排序（避免 LLM 对接近坐标判断方向错误）
                    sequence = _deterministic_sort(sequence, scene_data, intent_result)
            except ClarificationRequest:
                raise
            except Exception as e:
                print(f"  LLM调用异常，降级为规则模板: {e}")
                sequence = rule_based_plan(intent_result, scene_data)
        
        self._print_sequence(sequence)
        return sequence

    def _build_memory_context(
        self,
        intent_result: dict[str, Any],
        scene_data: dict[str, Any],
    ) -> str:
        """Retrieve prior experience for the existing planner prompt only."""
        if self.long_term_memory is None:
            return format_planning_context([])
        try:
            experiences = self.long_term_memory.retrieve_experiences(
                instruction=str(intent_result.get("instruction", "")),
                intent=intent_result,
                scene_data=scene_data,
            )
        except Exception as exc:
            print(f"  [记忆] 经验检索失败，继续无记忆规划: {exc}")
            return format_planning_context([])
        if experiences:
            print(f"  [记忆] 已检索到 {len(experiences)} 条相关历史经验")
        else:
            print("  [记忆] 未找到相关历史经验")
        return format_planning_context(experiences)

    def _build_available_actions(self) -> str:
        """从 Unity 能力清单生成可用动作描述（LLM 只能在这些动作内规划）。

        清单来自 config.yaml 的 unity.actions；细粒度命令若 Unity 未实现，
        从配置移除后 LLM 便不会选用，避免 unsupported_action。
        """
        ua = ((self.config or {}).get("unity") or {}).get("actions") or {}
        # 配置缺省时给默认核心动作集兜底，保证 LLM 始终能规划装箱/搬运
        hl = ua.get("high_level") or [
            "generate_scene", "plan_packing", "start_batch_sorting",
            "get_scene_snapshot", "reset_robot"]
        fg = ua.get("fine_grained") or [
            "sort_object", "reorient_object", "check_bin_full"]
        return "\n".join([
            "高层动作（批量一次处理）：", "、".join(hl),
            "细粒度动作（逐件/姿态/格位/料箱）：", "、".join(fg),
            "分析工具：analyze_region_density（区域件数/密度分析，Agent 侧本地计算）",
        ])

    def _print_sequence(self, sequence: list[dict[str, Any]]) -> None:
        """打印任务序列"""
        print(f"  生成 {len(sequence)} 个步骤:")
        for step in sequence:
            action = step.get("action", "?")
            target = step.get("target", "?")
            outcome = step.get("expected_outcome", "?")
            print(f"    步骤{step.get('step','?')}: [{action}] {target}")
            print(f"           预期: {outcome}")
        print("  ✓ 任务分解完成")
