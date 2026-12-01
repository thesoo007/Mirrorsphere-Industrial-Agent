"""智能澄清通道（交接文档 4.2）。

规划/反思时 LLM 无法确定目标物体或格位，输出 {"clarification": "..."}，
Agent 识别后抛出 ClarificationRequest 或返回澄清标记，由上层询问用户，
避免瞎猜坐标或无限重试。
"""


class ClarificationRequest(Exception):
    """规划阶段需要向用户澄清时抛出。

    Args:
        message: 待澄清的问题（LLM 生成，如"无法确定目标方块，请问要放哪个？"）
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message
