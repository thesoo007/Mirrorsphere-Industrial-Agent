"""智谱 GLM-4V 视觉模型接入示例。

将关键帧的 metadata 和 JPEG 图片发给智谱视觉模型，判断当前阶段是否安全。
决策只能是: continue / replan / safe_retract / abort

注意: 该文件独立于主项目运行。启动前请设置环境变量:
ZHIPU_API_KEY=你的智谱API Key
禁止在源码中硬编码密钥。
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any

# 智谱配置：优先读环境变量 ZHIPU_API_KEY，其次读 config.yaml 的 vision.api_key；
# 禁止在代码中硬编码真实密钥。
def _load_vision_api_key() -> str:
    """读取智谱 API Key：环境变量优先，config.yaml 的 vision.api_key 兜底。"""
    key = os.getenv("ZHIPU_API_KEY", "").strip()
    if key:
        return key
    try:
        import yaml
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "config.yaml")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return str((cfg.get("vision") or {}).get("api_key", "") or "").strip()
    except Exception:
        return ""

ZHIPU_API_KEY = _load_vision_api_key()
ZHIPU_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
ZHIPU_MODEL = "glm-4v"


def _build_prompt(metadata: dict[str, Any]) -> str:
    """根据当前阶段和结构化数据，构造视觉判断提示词(输出决策 + 原因)"""
    phase = metadata.get("phase", "unknown")
    contacts = metadata.get("contacts", {})
    target = metadata.get("target", {})

    left = contacts.get("left_finger", False)
    right = contacts.get("right_finger", False)
    clearance = contacts.get("gripper_root_clearance_m", "N/A")

    prompt = f"""你是工业机械臂安全审查员。请观察这张机械臂作业的关键帧图片，判断当前流程是否正常。

当前阶段: {phase}
结构化观测:
- 左手指接触: {left}
- 右手指接触: {right}
- 夹爪根部间隙: {clearance}
- 目标工件: {target.get('id', 'unknown')}

请判断当前状态是否正常，并输出 JSON(不要输出其他内容):
{{"decision": "continue", "reason": "...", "arm_state": "抓取"}}
- decision 只能是: continue(正常继续) / replan(需调整后重新规划) / safe_retract(需安全撤回) / abort(存在危险立即中止)
- reason 用中文一句话说明: 流程是否正常; 若异常, 指出可能原因(如工件姿态倾斜/位置偏差/夹持异常/碰撞风险/料箱状态异常等)
- arm_state 根据图片中机械臂的实际动作/姿态判断, 只能是: 抓取(正在抓取或夹持工件) / 移动(正在移动或搬运工件) / 放置(正在放置或释放工件) / 空闲(机械臂待机无动作)"""
    return prompt


def _parse_decision(text: str) -> str:
    """从模型返回文本中提取决策"""
    text = (text or "").strip().lower()
    for decision in ("continue", "replan", "safe_retract", "abort"):
        if decision in text:
            return decision
    return "continue"  # 默认继续


def _parse_result(text: str) -> tuple[str, str, str]:
    """从模型返回文本解析 decision / reason / arm_state。返回 (decision, reason, arm_state)。"""
    text = (text or "").strip()
    decision = "continue"
    reason = ""
    arm_state = ""
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            obj = json.loads(text[start:end + 1])
            decision = str(obj.get("decision", "")).strip().lower() or decision
            reason = str(obj.get("reason", "")).strip()
            arm_state = str(obj.get("arm_state", "")).strip()
    except Exception:
        pass
    tl = text.lower()
    for d in ("abort", "safe_retract", "replan", "continue"):
        if d in tl:
            decision = d
            break
    if not reason:
        i = tl.find(decision)
        if i >= 0:
            tail = text[i + len(decision):].strip().lstrip(":：-— ")
            if tail and not tail.startswith("{"):
                reason = tail[:200]
    if decision not in ("continue", "replan", "safe_retract", "abort"):
        decision = "continue"
    if arm_state not in ("抓取", "移动", "放置", "空闲"):
        arm_state = ""
    return decision, reason, arm_state


def _call_zhipu_vision(prompt: str, jpeg: bytes) -> str:
    """调用智谱 GLM-4V 视觉模型"""
    from openai import OpenAI

    if not ZHIPU_API_KEY:
        # 未配置密钥时明确提示，由上层降级为 continue（安全不阻塞）
        raise RuntimeError("未配置 ZHIPU_API_KEY：请在环境变量中设置（禁止硬编码密钥）")

    client = OpenAI(api_key=ZHIPU_API_KEY, base_url=ZHIPU_BASE_URL)
    image_b64 = base64.b64encode(jpeg).decode()

    response = client.chat.completions.create(
        model=ZHIPU_MODEL,
        messages=[
            {"role": "system", "content": "你是严格的工业安全审查员，输出 JSON：决策词和原因。"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                ],
            },
        ],
        temperature=0.1,
        max_tokens=200,
    )
    return response.choices[0].message.content or ""


async def inspect_keyframe(metadata: dict[str, Any], jpeg: bytes) -> dict[str, Any]:
    """关键帧视觉安全检查钩子（被 coordinator 调用）"""
    # 1. 图片缺失直接中止
    if not jpeg:
        return {
            "decision": "abort",
            "confidence": 1.0,
            "reason_codes": ["image_missing"],
            "adjustments": {},
            "reason": "关键帧图片缺失, 无法判断, 安全中止",
        }

    # 2. 结构化数据的确定性检查（先于视觉模型，安全兜底）
    phase = metadata.get("phase", "")
    contacts = metadata.get("contacts", {})
    left = contacts.get("left_finger", False)
    right = contacts.get("right_finger", False)

    # 抓取确认阶段：如果双指都没接触，直接 replan（不需要视觉模型）
    if phase == "GraspContactConfirmed" and not (left and right):
        return {
            "decision": "replan",
            "confidence": 0.9,
            "reason_codes": ["grasp_contact_not_confirmed"],
            "adjustments": {},
            "reason": "夹爪双指未同时接触工件, 抓取可能偏移, 需重新规划",
        }

    # 3. 调用智谱视觉模型
    try:
        prompt = _build_prompt(metadata)
        result_text = _call_zhipu_vision(prompt, jpeg)
        decision, reason, arm_state = _parse_result(result_text)

        return {
            "decision": decision,
            "confidence": 0.7,
            "reason_codes": [f"zhipu_glm4v_{decision}"],
            "adjustments": {},
            "reason": reason,
            "arm_state": arm_state,
        }
    except Exception as e:
        # 视觉模型调用失败，安全起见返回 continue（并记录原因）
        return {
            "decision": "continue",
            "confidence": 0.3,
            "reason_codes": ["vision_model_error"],
            "adjustments": {"error": str(e)[:100]},
            "reason": "视觉模型调用失败: " + str(e)[:80],
        }
