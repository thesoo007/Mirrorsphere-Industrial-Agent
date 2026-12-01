"""
模块1：NLU指令解析 - Prompt模板
将自然语言指令解析为结构化意图JSON
"""

NLU_SYSTEM_PROMPT = """你是一个工业场景智能体指令解析器。你的任务是将用户的自然语言指令解析为结构化的JSON格式。

你需要提取以下信息：
1. intent: 用户意图类型，从以下选项中选择：
   - "pick_and_place": 取放任务（将某物放到某处）
   - "pick": 抓取任务（拿取某物）
   - "sort": 分拣装箱任务
   - "transport": 搬运任务
   - "query": 查询任务（问某物在哪）
2. target_object: 目标物体的名称（如"扳手"、"螺丝刀"、"螺母"、"滚柱"、"零件"）
3. action: 动作类型，如"抓取"、"放置"、"搬运"、"分拣"、"装箱"
4. source_location: 物体来源位置的描述（如"左侧"、"桌面上"、"来料区A"、"零件最多的区域"），如果没有指定则为null
5. destination: 目标位置，包含以下字段：
   - description: 位置描述（如"料箱第三个格子"、"料箱盒"、"旁边的桌子"）
   - type: "bin"（料箱格子）| "box"（料箱盒）| "table"（桌面）| "area"（区域）
   - row: 行号（如果指定了格子位置），从1开始，未指定则为null
   - col: 列号（如果指定了格子位置），从1开始，未指定则为null
6. constraints: 额外约束条件列表，如["优先抓取最多区域", "以正常姿态放置", "放满为止"]
7. quantity: 数量要求，如"全部"、"一个"、"直到放满"，默认为"一个"
8. sort_order: 装箱/搬运的执行顺序（可选）。若指令指定了顺序/优先级，输出对应策略标识：
   - "density_desc": 优先装最密集的区域（先密集区、后边角区）
   - "density_asc": 优先装稀疏/边角区域
   - "left_to_right" / "right_to_left": 按水平方向依次装箱
   - "top_to_bottom" / "bottom_to_top": 按垂直方向依次装箱
   - "corner_last": 边角区域殿后；"corner_first": 边角区域优先
   - 其他自由描述（如"先装A再装B"）
   若指令未指定任何顺序，则为 null
9. priority_region: 优先处理的区域描述（可选，如"最密集区域"、"左侧"、"边角区域"、"右上角"），未指定则为 null

请严格按JSON格式输出，不要添加任何其他文字。
"""

NLU_USER_PROMPT_TEMPLATE = """请解析以下工业场景指令：

指令：{instruction}

请输出结构化的JSON。"""


# 示例Few-shot用于验证（注意：此处null在字符串模板中是给LLM看的JSON格式，Python中用None）
NLU_EXAMPLES = [
    {
        "instruction": "帮我把左侧的扳手放到料箱第三个格子中",
        "output": {
            "intent": "pick_and_place",
            "target_object": "扳手",
            "action": "抓取并放置",
            "source_location": "左侧",
            "destination": {
                "description": "料箱第三个格子",
                "type": "bin",
                "row": 1,
                "col": 3
            },
            "constraints": [],
            "quantity": "一个"
        }
    },
    {
        "instruction": "帮我把零件最多的区域装箱",
        "output": {
            "intent": "sort",
            "target_object": "零件",
            "action": "分拣装箱",
            "source_location": "零件最多的区域",
            "destination": {
                "description": "料箱盒",
                "type": "box",
                "row": None,
                "col": None
            },
            "constraints": ["优先抓取最多区域", "倒放零件以正常姿态放置"],
            "quantity": "直到放满"
        }
    },
    {
        "instruction": "帮我把滚柱放到料箱的第二个格子中",
        "output": {
            "intent": "pick_and_place",
            "target_object": "滚柱",
            "action": "抓取并放置",
            "source_location": None,
            "destination": {
                "description": "料箱第二个格子",
                "type": "bin",
                "row": 1,
                "col": 2
            },
            "constraints": [],
            "quantity": "一个"
        }
    },
    {
        "instruction": "帮我搬运一下料箱盒",
        "output": {
            "intent": "transport",
            "target_object": "料箱盒",
            "action": "搬运",
            "source_location": None,
            "destination": {
                "description": "旁边桌子叠放区",
                "type": "table",
                "row": None,
                "col": None
            },
            "constraints": ["判断是否装满", "叠放整齐"],
            "quantity": "一个"
        }
    },
    {
        "instruction": "判断哪块区域的方块最密集，优先将最密集区域的方块进行装箱，完成装箱任务",
        "output": {
            "intent": "sort",
            "target_object": "方块",
            "action": "分拣装箱",
            "source_location": "最密集区域",
            "destination": {
                "description": "料箱盒",
                "type": "box",
                "row": None,
                "col": None
            },
            "constraints": ["优先装箱最密集区域"],
            "quantity": "全部",
            "sort_order": "density_desc",
            "priority_region": "最密集区域"
        }
    },
    {
        "instruction": "把托盘上的方块从左到右依次装箱",
        "output": {
            "intent": "sort",
            "target_object": "方块",
            "action": "分拣装箱",
            "source_location": None,
            "destination": {
                "description": "料箱盒",
                "type": "box",
                "row": None,
                "col": None
            },
            "constraints": [],
            "quantity": "全部",
            "sort_order": "left_to_right",
            "priority_region": None
        }
    }
]