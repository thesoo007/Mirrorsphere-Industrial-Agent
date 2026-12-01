"""
模块1：NLU指令解析器
将自然语言指令解析为结构化意图JSON
"""

import re
from typing import Any

from src.llm_client import chat_completion, parse_json_response, load_config
from prompts.nlu_prompt import NLU_SYSTEM_PROMPT, NLU_USER_PROMPT_TEMPLATE


# 无LLM时可用的规则兜底解析（简单关键词匹配）
RULE_BASED_OBJECTS = ["扳手", "螺丝刀", "螺母", "滚柱", "螺丝", "零件", "料箱", "料箱盒"]
RULE_BASED_ACTIONS = {
    "放": "pick_and_place",
    "拿": "pick",
    "取": "pick",
    "给": "pick_and_place",
    "搬": "transport",
    "装箱": "sort",
    "分拣": "sort",
    "放满": "sort",
}
RULE_BASED_REGIONS = ["左侧", "右侧", "左中", "右中", "中间", "上面", "桌面"]
RULE_BASED_SYSTEM_OPS = {
    # 机械臂复位（Unity 端支持 reset_robot，对应 EmergencyResetRobot）
    "复位": "reset_robot",
    "重置": "reset_robot",
    "归位": "reset_robot",
    # 场景生成（现实/虚拟/重新/生成）—— 仅"生成/布置"等明确系统动作才触发，
    # 不再用泛化"方块"裸词，避免"把方块装箱""判断密集区装箱"等作业指令被劫持
    "重新生成场景": "generate_scene",
    "生成新场景": "generate_scene",
    "重新布置": "generate_scene",
    "现实场景生成": "generate_scene",
    "生成现实场景": "generate_scene",
    "场景生成": "generate_scene",
    "建新场景": "generate_scene",
    "现实方块": "generate_scene",
    "现实场景": "generate_scene",
    # 兜底：出现"生成"即按生成场景处理（放最后，优先匹配更specific的词语）
    "生成": "generate_scene",
    # 关键帧（Agent 主动请求 Unity 采集关键帧）
    "抓取前关键帧": "capture_keyframe",
    "抓取完成关键帧": "capture_keyframe",
    "放置前截图": "capture_keyframe",
    "放置完成截图": "capture_keyframe",
    "发送失败关键帧": "capture_keyframe",
    "发送碰撞关键帧": "capture_keyframe",
    "关键帧": "capture_keyframe",
    "截图": "capture_keyframe",
    "拍照": "capture_keyframe",
}


def _match_system_op(instruction: str) -> tuple[str | None, str | None]:
    """匹配系统操作（机械臂复位 / 场景生成）。

    仅当指令命中明确的系统动作词（复位/重置/生成/布置等）才返回，
    避免"方块""装箱"等泛化词把作业意图劫持成场景生成。
    返回 (op_action, op_word)；未命中返回 (None, None)。
    """
    for op_word, op_action in RULE_BASED_SYSTEM_OPS.items():
        if op_word in instruction:
            return op_action, op_word
    return None, None


def _extract_keyframe_phase(instruction: str) -> str:
    """从自然语言指令提取关键帧阶段。"""
    if "抓取前" in instruction:
        return "PreGrasp"
    if "抓取完成" in instruction or "抓取成功" in instruction:
        return "GraspReady"
    if "放置前" in instruction:
        return "PrePlace"
    if "放置完成" in instruction or "放置成功" in instruction:
        return "PlacementSettled"
    if "失败" in instruction:
        return "Failure"
    if "碰撞" in instruction:
        return "Collision"
    return "Manual"

# 查询类关键词
QUERY_KEYWORDS = ["看看", "有哪些", "有什么", "在哪", "查找", "列出", "显示"]


def rule_based_parse(instruction: str) -> dict[str, Any]:
    """
    基于规则的指令解析（LLM不可用时的兜底方案）
    使用简单的关键词匹配进行解析

    Args:
        instruction: 自然语言指令

    Returns:
        解析后的意图字典
    """
    result = {
        "intent": "pick_and_place",
        "target_object": "未知物体",
        "action": "抓取并放置",
        "source_location": None,
        "destination": {
            "description": "默认位置",
            "type": "bin",
            "row": None,
            "col": None,
        },
        "constraints": [],
        "quantity": "一个",
    }

    # 匹配物体
    for obj in RULE_BASED_OBJECTS:
        if obj in instruction:
            result["target_object"] = obj
            break

    # 系统操作优先（机械臂复位/场景生成）—— 仅明确系统动作，避免劫持作业指令
    op_action, op_word = _match_system_op(instruction)
    if op_action:
        result["intent"] = op_action
        result["action"] = op_word
        result["target_object"] = "系统"
        result["destination"] = None
        result["source_location"] = None
        # 现实/真实/方块 → scene_mode=real_cubes（生成场景时）
        result["scene_mode"] = "real_cubes" if (
            op_action == "generate_scene" and any(
                kw in instruction for kw in ["现实", "真实", "方块"]
            )
        ) else "virtual"
        # 生成场景时解析数量与种子
        if op_action == "generate_scene":
            result["object_count"] = _extract_count(instruction)
            result["seed"] = _extract_seed(instruction)
        # 关键帧：提取阶段 phase
        if op_action == "capture_keyframe":
            result["phase"] = _extract_keyframe_phase(instruction)
        return result

    # 查询类意图优先匹配（如"看看有哪些""在哪"等）
    if any(kw in instruction for kw in QUERY_KEYWORDS):
        result["intent"] = "query"
        result["action"] = "查询"
    # 搬运相关
    elif "搬运" in instruction:
        result["intent"] = "transport"
        result["action"] = "搬运"
    # 分拣/装箱
    elif "装箱" in instruction or "分拣" in instruction:
        result["intent"] = "sort"
        result["action"] = "分拣装箱"
    # 其他取放动作
    else:
        for action_word, intent in RULE_BASED_ACTIONS.items():
            if action_word in instruction:
                result["intent"] = intent
                break

    # 匹配源位置
    for region in RULE_BASED_REGIONS:
        if region in instruction:
            result["source_location"] = region
            break

    # 匹配目标位置（料箱格子）
    if "料箱" in instruction:
        row_col_match = re.search(
            r"第([一二三四五六七八九\d]+)排第([一二三四五六七八九\d]+)[个格]", instruction
        )
        if row_col_match:
            row_str, col_str = row_col_match.group(1), row_col_match.group(2)
            result["destination"]["row"] = _chinese_to_int(row_str)
            result["destination"]["col"] = _chinese_to_int(col_str)
            result["destination"]["description"] = f"料箱第{row_str}排第{col_str}格"
        else:
            single_match = re.search(r"第([一二三四五六七八九\d]+)[个格]", instruction)
            if single_match:
                num_str = single_match.group(1)
                num = _chinese_to_int(num_str)
                result["destination"]["row"] = 1
                result["destination"]["col"] = num
                result["destination"]["description"] = f"料箱第{num}格"

    # 约束条件
    if "倒放" in instruction or "正常" in instruction:
        result["constraints"].append("以正常姿态放置")
    if "放满" in instruction:
        result["constraints"].append("放满为止")
        result["quantity"] = "直到放满"

    return result


def _extract_count(instruction: str) -> int:
    """从指令中提取方块数量，如"生成 6 个现实方块" → 6；未指定返回 4。

    支持任意阿拉伯数字（"6个"、"10个"、"100个"）和中文数字
    （"六个"、"十个"、"二十个"、"十五个"）。
    """
    m = re.search(r"([0-9一二三四五六七八九十百]+)\s*[个块只]", instruction)
    if m:
        num_str = m.group(1)
        return int(num_str) if num_str.isdigit() else _chinese_to_int(num_str)
    return 4  # 默认 4（与 Unity 现状一致）


def _extract_seed(instruction: str) -> int:
    """从指令中提取固定布局种子，如"使用固定布局 1234" → 1234；未指定返回 0。

    §8 要求：未指定种子时使用 0。
    """
    m = re.search(r"(?:固定布局|布局|seed|种子)\s*[:：]?\s*(\d+)", instruction)
    if m:
        return int(m.group(1))
    return 0  # 默认 0（Unity 自行选择）


def _chinese_to_int(text: str) -> int:
    """将中文数字（支持十/百等复合）或阿拉伯数字转为 int。"""
    digit_map = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
                 "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if text.isdigit():
        return int(text)
    if text in digit_map:
        return digit_map[text]
    total = 0
    section = 0
    for ch in text:
        if ch in digit_map:
            section = digit_map[ch]
        elif ch == "十":
            total += (section if section else 1) * 10
            section = 0
        elif ch == "百":
            total += (section if section else 1) * 100
            section = 0
    total += section
    return total if total > 0 else 1


class NLUParser:
    """NLU指令解析器"""

    def __init__(self, use_llm: bool = True) -> None:
        """
        初始化NLU解析器。

        Args:
            use_llm: 是否使用LLM（False时使用规则兜底）
        """
        self.use_llm = use_llm
        self.config = load_config()

    def parse(self, instruction: str) -> dict[str, Any]:
        """
        解析自然语言指令。

        Args:
            instruction: 自然语言指令

        Returns:
            结构化的意图字典
        """
        print(f"\n{'='*50}")
        print(f"[模块1-指令解析] 正在解析: \"{instruction}\"")

        # 系统操作（复位/生成场景）走规则兜底；
        # 作业意图（装箱/搬运/取放/查询，含顺序/区域等任意描述）一律交给 LLM 理解，
        # 规则仅在 LLM 不可用/失败时兜底，避免"判断最密集区装箱"等被关键词劫持
        op_action, _ = _match_system_op(instruction)
        if op_action:
            print("  (系统操作指令 → 直接走规则匹配)")
            result = rule_based_parse(instruction)
        elif not self.use_llm:
            print("  (使用规则匹配模式)")
            result = rule_based_parse(instruction)
        else:
            try:
                user_prompt = NLU_USER_PROMPT_TEMPLATE.format(instruction=instruction)
                response = chat_completion(
                    system_prompt=NLU_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    config=self.config,
                )
                result = parse_json_response(response)

                if "error" in result:
                    print(f"  LLM解析失败，降级为规则匹配: {result['error']}")
                    result = rule_based_parse(instruction)
                elif "intent" not in result:
                    print("  LLM未返回有效的 intent 字段，降级为规则匹配")
                    result = rule_based_parse(instruction)
            except Exception as e:
                print(f"  LLM调用异常，降级为规则匹配: {e}")
                result = rule_based_parse(instruction)

        # 注入原始指令原文，供后续模块使用（如规划时把"用户原话"喂给 LLM，增强自主感知）
        result["instruction"] = instruction

        self._print_result(result)
        return result

    def _print_result(self, result: dict[str, Any]) -> None:
        """打印解析结果"""
        print(f"  意图: {result.get('intent', 'N/A')}")
        print(f"  目标: {result.get('target_object', 'N/A')}")
        print(f"  动作: {result.get('action', 'N/A')}")
        print(f"  来源: {result.get('source_location', '无')}")
        if result.get("scene_mode"):
            print(f"  场景模式: {result.get('scene_mode')}")

        dest = result.get('destination')
        if dest:
            print(f"  目标位: {dest.get('description', '无')} (类型:{dest.get('type', 'N/A')})")

        constraints = result.get('constraints', [])
        if constraints:
            print(f"  约束: {', '.join(constraints)}")

        print(f"  数量: {result.get('quantity', '一个')}")
        print("  ✓ 解析完成")