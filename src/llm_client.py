"""
LLM客户端封装
支持OpenAI兼容接口（通义千问/DeepSeek/GPT等）
"""

import json
import os
from pathlib import Path
import yaml
from openai import OpenAI


_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _apply_env_overrides(config: dict) -> dict:
    """Apply deployment secrets without storing them in the repository."""
    llm = config.setdefault("llm", {})
    vision = config.setdefault("vision", {})
    speech = config.setdefault("speech", {})
    unity = config.setdefault("unity", {})

    llm["api_key"] = (
        os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or llm.get("api_key", "")
    )
    llm["base_url"] = os.getenv("OPENAI_BASE_URL", llm.get("base_url", ""))
    llm["model"] = os.getenv("OPENAI_MODEL", llm.get("model", "deepseek-chat"))

    vision["api_key"] = os.getenv("ZHIPU_API_KEY", vision.get("api_key", ""))
    speech["api_key"] = os.getenv("BAIDU_API_KEY", speech.get("api_key", ""))
    speech["secret_key"] = os.getenv(
        "BAIDU_SECRET_KEY",
        speech.get("secret_key", ""),
    )
    unity["token"] = os.getenv("AGENT_TOKEN", unity.get("token", ""))
    return config


def load_config(config_path: str | None = None) -> dict:
    """Load config.yaml, falling back to the sanitized example config."""
    if config_path is None:
        config_path = os.getenv("AGENT_CONFIG", "")
    if config_path:
        path = Path(config_path).expanduser().resolve()
    else:
        path = _PROJECT_ROOT / "config.yaml"
        if not path.exists():
            path = _PROJECT_ROOT / "config.example.yaml"
    if not path.exists():
        raise FileNotFoundError(
            "Missing config.yaml. Copy config.example.yaml and fill credentials."
        )
    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    return _apply_env_overrides(config)


def create_llm_client(config: dict | None = None) -> OpenAI:
    """创建LLM客户端"""
    if config is None:
        config = load_config()
    
    llm_config = config["llm"]
    return OpenAI(
        api_key=llm_config["api_key"],
        base_url=llm_config["base_url"],
    )


def get_model_name(config: dict | None = None) -> str:
    """获取模型名称"""
    if config is None:
        config = load_config()
    return config["llm"]["model"]


def get_temperature(config: dict | None = None) -> float:
    """获取温度参数"""
    if config is None:
        config = load_config()
    return config["llm"].get("temperature", 0.1)


def get_max_tokens(config: dict | None = None) -> int:
    """获取最大token数"""
    if config is None:
        config = load_config()
    return config["llm"].get("max_tokens", 2048)


def chat_completion(
    system_prompt: str,
    user_prompt: str,
    client: OpenAI | None = None,
    config: dict | None = None,
    temperature: float | None = None,
) -> str:
    """
    调用LLM进行对话补全。
    
    Args:
        system_prompt: 系统提示词
        user_prompt: 用户提示词
        client: OpenAI客户端
        config: 配置字典
        temperature: 温度参数（None则使用配置文件中的值）
    
    Returns:
        LLM响应文本
    """
    if client is None:
        client = create_llm_client(config)
    
    try:
        response = client.chat.completions.create(
            model=get_model_name(config),
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature if temperature is not None else get_temperature(config),
            max_tokens=get_max_tokens(config),
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        return json.dumps({"error": str(e)})


def create_vision_client(config: dict | None = None) -> OpenAI:
    """创建视觉模型客户端（智谱 GLM-4V 等）"""
    if config is None:
        config = load_config()
    vision_config = config.get("vision", config["llm"])
    return OpenAI(
        api_key=vision_config["api_key"],
        base_url=vision_config["base_url"],
    )


def vision_completion(
    system_prompt: str,
    user_prompt: str,
    image_base64: str,
    client: OpenAI | None = None,
    config: dict | None = None,
    temperature: float | None = None,
) -> str:
    """
    调用视觉模型，传入图片（base64 编码）。

    Args:
        system_prompt: 系统提示词
        user_prompt: 用户提示词
        image_base64: 图片的 base64 编码（不含 data:image 前缀）
        client: OpenAI 客户端
        config: 配置字典
        temperature: 温度参数

    Returns:
        视觉模型响应文本
    """
    if config is None:
        config = load_config()
    if client is None:
        client = create_vision_client(config)

    vision_config = config.get("vision", config["llm"])
    model = vision_config.get("model", "glm-4v")
    temp = temperature if temperature is not None else vision_config.get("temperature", 0.1)
    max_tokens = vision_config.get("max_tokens", 2048)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                        },
                    ],
                },
            ],
            temperature=temp,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        return json.dumps({"error": str(e)})


def parse_json_response(response_text: str) -> dict:
    """
    解析LLM返回的JSON响应。
    
    Args:
        response_text: LLM响应文本
    
    Returns:
        解析后的字典，解析失败返回包含error的字典
    """
    try:
        # 尝试直接解析
        return json.loads(response_text)
    except json.JSONDecodeError:
        # 尝试提取JSON块
        text = response_text.strip()
        if "```json" in text:
            start = text.find("```json") + 7
            end = text.find("```", start)
            if end > start:
                try:
                    return json.loads(text[start:end].strip())
                except json.JSONDecodeError:
                    pass
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            if end > start:
                try:
                    return json.loads(text[start:end].strip())
                except json.JSONDecodeError:
                    pass
        return {"error": "JSON解析失败", "raw": response_text[:500]}
