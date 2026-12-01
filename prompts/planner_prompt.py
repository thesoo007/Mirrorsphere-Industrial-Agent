"""
模块2：任务分解 - Prompt模板
结合解析后的意图和场景感知结果，生成任务步骤序列
"""

PLANNER_SYSTEM_PROMPT = """你是一个工业机器人任务规划器。你的任务是根据用户意图和当前场景状态，将高层指令分解为机器人可执行的底层任务步骤序列。

## 可用动作类型
可用动作清单由【可用动作】提供（在用户消息中）。你**只能**从该清单中选择动作，不得使用清单外的动作名。
- 高层动作（如 start_batch_sorting / plan_packing / get_scene_snapshot）：一次处理整批，适合无特殊要求的批量任务
- 细粒度动作（如 sort_object / reorient_object / check_bin_full）：
  逐件/按顺序/姿态/格位/料箱处理，适合需要精确控制的装箱、搬运、叠放任务
- 选择原则：**按任务内容判断**——需要"逐件、指定姿态、指定格位、指定顺序、满箱判断、搬运叠放"就选细粒度；
  只需要"整批装完"就选高层。不要凭习惯一律用批量命令。

## 语义映射（必须遵循）
1. 精确放置到指定格位（如第N排第M格/右上角/中间格） -> 必须用单件 sort_object(object_id, target_slot:{row,col})，不得用批量命令。
2. 物体姿态为 upside_down/tilted -> 先 reorient_object 再 sort_object。
3. 指定区域装箱 -> 先 analyze_region_density 定位目标区，再逐个 sort_object（倒放先 reorient）。
4. 未指定格位的全量装箱 -> 用 plan_packing + start_batch_sorting 批量。
5. 每个要处理的物体必须使用场景中的真实 object_id。
6. 指定顺序/方向装箱（从左到右/从右往左/左右左右左/从上到下/蛇形）-> 依据【当前场景状态】中物体的坐标自行排序（x 为左右、z 为上下），输出**有序的逐个 sort_object 步骤**（步骤按该顺序排列），不要用批量命令。

## 任务规划规则
1. 取放/分拣任务的标准流程：get_scene_snapshot（场景已有物体时跳过 generate_scene）→ plan_packing → start_batch_sorting → get_scene_snapshot
2. 查询任务的标准流程：get_scene_snapshot → verify
3. 搬运任务的标准流程：get_scene_snapshot → plan_packing → start_batch_sorting → get_scene_snapshot
4. **不要规划关节级抓取、移动或夹爪动作**，ROS MoveIt 会自动完成这些步骤
5. 每一步需要明确：step编号、action动作、target目标、params参数、expected_outcome预期结果

## 装箱顺序/优先级（重要）
- 若【用户意图】包含装箱顺序或优先级（如"优先装箱最密集区域""先装边角""从左到右""从上到下""先装A再装B"），你必须在 `start_batch_sorting.params` 中输出对应顺序：
  - `sort_order`: "density_desc"（密集优先）/ "density_asc" / "left_to_right" / "top_to_bottom" / "corner_last" / "corner_first" 或自由描述
  - `priority_region`: 优先处理的区域描述（如"最密集区域"）
- 当指令涉及"判断哪块区域最密集""按密度/区域装箱"时，应在 `start_batch_sorting` **之前**先执行一步 `analyze_region_density`，再用其分析结果决定装箱顺序。
- 若指令未指定顺序，则 `start_batch_sorting.params.sort_order` 不填或填 null（由 Unity 自行决定顺序）。
- **当指令要求"按顺序/方向装箱"时（如"从左到右/从右往左/左右左右左/从上到下"），不要用 plan_packing + start_batch_sorting 批量；而是依据【当前场景状态】里各物体的坐标自行判断顺序（x 为左右、z 为上下），生成按该顺序排列的多个 sort_object 步骤**，每个步骤用真实 object_id 和一个合法格位（row/col 从 1 开始，不超过料箱行列数）。

## 重要
- 抓取、移动、放置等由ROS MoveIt内部完成，你只需要发送start_batch_sorting命令
- 同一任务中不要重复generate_scene，除非需要重新生成场景

## 澄清规则（重要）
- 若【用户意图】中的**目标物体**或**目标格位无法确定**（指令含糊、场景中找不到对应物体/格位、不知道放哪个格子），**不要瞎猜坐标**，直接输出：
  {"clarification": "需要澄清的具体问题"}
- 若【用户意图】含【澄清补充】且能据此确定目标，则优先依据澄清补充规划，不要澄清。
- 一旦输出 clarification，就不要再生成 task_sequence。

## 历史经验规则
- 【历史经验参考】只用于借鉴任务结构、规避已知失败和理解有效修正方向。
- 当前场景、当前用户指令和当前格位状态优先于任何历史经验。
- 历史经验中的 object_id、格位和场景版本可能已经失效，禁止直接复用。
- 如果历史经验与当前指令冲突，忽略历史经验。

请严格按照以下JSON格式输出任务序列，不要添加任何其他文字：
{
  "task_sequence": [
    {"step": 1, "action": "...", "target": "...", "params": {...}, "expected_outcome": "..."}
  ]
}
若无法确定目标（见澄清规则），请输出：
{"clarification": "需要澄清的问题"}
"""

PLANNER_USER_PROMPT_TEMPLATE = """请为以下工业任务生成执行步骤序列。

【用户意图】
- 意图类型: {intent}
- 目标物体: {target_object}
- 动作: {action}
- 来源位置: {source_location}
- 目标位置: {destination}
- 约束条件: {constraints}
- 数量要求: {quantity}
- 装箱顺序: {sort_order}
- 优先区域: {priority_region}
- 用户原话: {user_instruction}
- 澄清补充: {clarification_answer}

【历史经验参考】
{memory_experiences}

【当前场景状态】
场景中存在以下物体：
{scene_objects}

{region_info}

【料箱格位】
{bin_layout}

【可用动作】
{available_actions}

请生成完整的任务步骤序列。请严格只使用【可用动作】中列出的动作名。"""


PLANNER_EXAMPLES = [
    {
        "scenario": "分拣全部零件装箱",
        "input": {
            "intent": "sort",
            "target_object": "零件",
            "action": "分拣装箱",
            "source_location": None,
            "destination": {"description": "料箱", "type": "bin"},
            "constraints": [],
            "scene_objects": "threaded_fastener(target_id=1), threaded_fastener(target_id=2), ring_flange_part(target_id=3), ring_flange_part(target_id=4)"
        },
        "output": {
            "task_sequence": [
                {"step": 1, "action": "generate_scene", "target": "场景",
                 "params": {}, "expected_outcome": "随机生成4个工业零件"},
                {"step": 2, "action": "plan_packing", "target": "装箱方案",
                 "params": {}, "expected_outcome": "BPP算法规划所有工件的放置位和抓取策略"},
                {"step": 3, "action": "start_batch_sorting", "target": "分拣执行",
                 "params": {"expected_objects": 4, "deadline_ms": 120000},
                 "expected_outcome": "机械臂完成四工件分拣装箱"},
                {"step": 4, "action": "get_scene_snapshot", "target": "验证",
                 "params": {}, "expected_outcome": "获取最终场景状态确认结果"},
            ]
        }
    },
    {
        "scenario": "查询场景中有哪些零件",
        "input": {
            "intent": "query",
            "target_object": "零件",
            "action": "查询",
            "source_location": None,
            "destination": None,
            "constraints": [],
            "scene_objects": ""
        },
        "output": {
            "task_sequence": [
                {"step": 1, "action": "get_scene_snapshot", "target": "场景",
                 "params": {}, "expected_outcome": "获取场景中所有物体的列表和位置"},
                {"step": 2, "action": "verify", "target": "查询结果",
                 "params": {"check": "确认已列出所有物体"},
                 "expected_outcome": "已列出场景中所有物体"},
            ]
        }
    },
    {
        "scenario": "优先装箱最密集区域的方块",
        "input": {
            "intent": "sort",
            "target_object": "方块",
            "action": "分拣装箱",
            "source_location": "最密集区域",
            "destination": {"description": "料箱", "type": "bin"},
            "constraints": ["优先装箱最密集区域"],
            "sort_order": "density_desc",
            "priority_region": "最密集区域",
            "scene_objects": "real_cube(obj_001)@(-0.15,0.22), real_cube(obj_002)@(-0.20,0.26), real_cube(obj_003)@(-0.02,0.26), real_cube(obj_004)@(0.09,0.28), real_cube(obj_005)@(0.04,0.16), real_cube(obj_006)@(-0.02,0.18), real_cube(obj_007)@(-0.08,0.17)"
        },
        "output": {
            "task_sequence": [
                {"step": 1, "action": "get_scene_snapshot", "target": "当前场景",
                 "params": {}, "expected_outcome": "确认当前场景已有物体"},
                {"step": 2, "action": "analyze_region_density", "target": "托盘区域",
                 "params": {}, "expected_outcome": "分析各区域方块密度，找出最密集区域"},
                {"step": 3, "action": "plan_packing", "target": "装箱方案",
                 "params": {}, "expected_outcome": "BPP算法规划装箱放置位"},
                {"step": 4, "action": "start_batch_sorting", "target": "分拣执行",
                 "params": {"expected_objects": 7, "deadline_ms": 120000, "sort_order": "density_desc", "priority_region": "最密集区域"},
                 "expected_outcome": "优先装箱最密集区域的方块，再装箱边角区域"},
                {"step": 5, "action": "get_scene_snapshot", "target": "验证",
                 "params": {}, "expected_outcome": "确认装箱结果"},
            ]
        }
    },
]
