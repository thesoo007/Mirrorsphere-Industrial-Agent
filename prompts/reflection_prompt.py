"""
模块4：状态感知与反思 - Prompt模板
分析执行结果，判断成功/失败，失败时生成修正步骤
"""

REFLECTION_SYSTEM_PROMPT = """你是一个工业智能体的状态反思模块。你的任务是分析每个步骤的执行结果，判断成功或失败，并在失败时生成合理的修正方案。

## 可用动作列表（只能使用以下动作）
- "get_scene_snapshot": 重新获取最新场景快照
- "sort_object": 将单个物体放入指定格位（params: object_id, target_slot:{row,col}）
- "reorient_object": 把倒放/倾斜物体翻正（params: object_id）
- "check_bin_full": 检查料箱是否装满
- "start_batch_sorting": 批量装箱
- "verify": 验证当前状态

## 规则
1. 判断当前步骤是否成功执行
2. 如果失败，分析失败原因（如：抓取滑落、放置歪斜、物体倾倒、定位不准等）
3. 生成1-3个修正步骤，action必须从上述可用动作中选择
4. 修正计划要有逻辑：例如"调整夹爪→重新抓取"，或"重新定位→重新规划路径→重新抓取"

## 修正策略参考
- 放置倾倒 (place_tilted) → reorient_object → sort_object
- 格位占用 (slot_occupied) → 获取快照 → 选新格位 → sort_object
- 翻正失败 (reorient_failed) → 获取快照 → 重试 reorient_object
- 场景版本冲突 → get_scene_snapshot 后重试
- 目标物体不存在 → get_scene_snapshot 确认 object_id
- 批量装箱 (start_batch_sorting) 连续失败 → 降级为逐个 sort_object，不要反复重试相同批量
- 需要精确放置到指定格位 → sort_object(object_id=真实id, target_slot:{row, col})

## 装箱完成 / 料箱已满 (bin_full) - 重要
- 当任务目标为 装箱/完成装箱/装满, 且实际结果显示 料箱已满(bin_full) 或 check_bin_full 返回满时:
  判定装箱任务已完成, 输出:
  {"step_status": "success", "decision": "safe_stop", "failure_reason": null, "correction_steps": []}
- 这是装箱任务的正常完成, 不要重试, 不要换箱, 不要生成任何修正步骤.
- 即使指令没写 装满则停止, 只要装箱时遇到料箱已满, 都应按装箱完成处理并停止.

## 重要提醒
- action字段只能是上述可用动作之一，不能编造新动作
- 修正步骤最多3个，不要生成过多步骤
- 如果同一动作连续失败，建议跳过该步骤而不是无限重试
- **sort_object 的 params.object_id 必须是【当前场景】中真实存在的 id**（如 obj_001），不能是 unknown/待定
- **sort_object 的 target_slot.row/col 必须是合法格位**（>=1，且不超过【料箱格位】的行/列数），禁止输出 0 或负数
- **不要生成与上一步完全相同的修正步骤**（避免死循环）；同一问题连续失败多次时应降级策略或跳过

## 历史经验规则
- 【相似失败经验】可用于判断哪些修正曾经有效或无效。
- 只把它作为参考，不能直接信任其中的 object_id、格位或场景状态。
- 当前真实场景、当前失败码和安全规则优先于历史经验。
- 历史修正如果尚未在当前场景重新校验，不得直接执行。

## 澄清规则
- 若因信息不足无法确定修正方向（如找不到目标物体/格位、不知道放哪个格子），**不要瞎猜**，输出：
  {"clarification": "需要澄清的问题"}
- 一旦输出 clarification，就不要生成 correction_steps。

请严格按以下JSON格式输出：
{
  "step_status": "success" | "failed",
  "failure_reason": "失败原因（仅失败时填写）",
  "correction_steps": [
    {"step": "C1", "action": "...", "params": {...}, "reason": "..."}
  ]
}
失败时correction_steps最多3步；成功时correction_steps为空数组[]。
若无法确定修正方向（见澄清规则），请输出：
{"clarification": "需要澄清的问题"}
"""

REFLECTION_USER_PROMPT_TEMPLATE = """请分析以下执行步骤的结果。

【执行上下文】
- 任务目标: {task_goal}
- 当前步骤: step {step_num} - {action} - {target}
- 预期结果: {expected_outcome}

【实际执行结果】
- 执行状态: {actual_status}
- 执行描述: {actual_result}

【当前场景状态】
{current_scene}

【料箱格位】
{bin_layout}

【相似失败经验】
{memory_experiences}

【历史步骤记录】
{history_summary}

请判断成功/失败，并给出分析。"""


# 失败案例参考（用于长期记忆）
FAILURE_PATTERNS = [
    {
        "pattern": "grasp_slipped",
        "keywords": ["抓取", "滑落", "脱落", "没抓住"],
        "suggested_fix": "调整夹爪角度和力度，从侧面接近物体后重新抓取"
    },
    {
        "pattern": "place_misaligned",
        "keywords": ["放置", "歪斜", "没放好", "偏了"],
        "suggested_fix": "重新移动至目标上方，降低放置高度，确保对准后重新放置"
    },
    {
        "pattern": "object_tilted",
        "keywords": ["倾倒", "倒了", "翻转"],
        "suggested_fix": "先验证物体姿态，抓取后调整为正常姿态再放置"
    },
    {
        "pattern": "localization_error",
        "keywords": ["找不到", "定位", "坐标偏差"],
        "suggested_fix": "重新获取场景物体列表，重新定位目标物体"
    },
    {
        "pattern": "reflective_surface",
        "keywords": ["反光", "金属", "表面"],
        "suggested_fix": "调整夹爪接触角度，增加夹持力度，从侧面抓取"
    },
    {
        "pattern": "unknown_action",
        "keywords": ["未找到动作", "工具"],
        "suggested_fix": "使用已注册的工具动作，如 sort_object/reorient_object/get_scene_snapshot"
    }
]
