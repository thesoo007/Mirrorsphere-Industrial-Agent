# -*- coding: utf-8 -*-
"""百度云短语音识别(ASR)适配：语音转文字。

用法:
  from src.speech_asr import speech_to_text
  text = speech_to_text(wav_bytes)   # 16k wav
"""
import base64

import requests


def _load_speech_config() -> dict:
    from src.llm_client import load_config
    cfg = load_config()
    return (cfg.get("speech") or {})


def get_access_token(api_key: str, secret_key: str) -> str:
    """用 API Key + Secret Key 换取百度 access_token。"""
    url = ("https://aip.baidubce.com/oauth/2.0/token"
           f"?grant_type=client_credentials&client_id={api_key}&client_secret={secret_key}")
    r = requests.post(url, timeout=30)
    data = r.json()
    if "access_token" not in data:
        raise RuntimeError(f"百度获取 token 失败: {data}")
    return data["access_token"]


def speech_to_text(
    audio_bytes: bytes,
    fmt: str = "wav",
    rate: int = 16000,
    api_key: str | None = None,
    secret_key: str | None = None,
) -> str:
    """百度短语音识别：将 16k wav/pcm 音频转文字。"""
    cfg = _load_speech_config()
    api_key = api_key or cfg.get("api_key", "")
    secret_key = secret_key or cfg.get("secret_key", "")
    if not api_key or not secret_key:
        raise RuntimeError("未配置百度语音 API Key/Secret Key (config.yaml -> speech)")
    token = get_access_token(api_key, secret_key)
    speech_b64 = base64.b64encode(audio_bytes).decode()
    body = {
        "format": fmt,
        "rate": rate,
        "channel": 1,
        "cuid": "industrial-agent",
        "token": token,
        "speech": speech_b64,
        "len": len(audio_bytes),
    }
    r = requests.post("https://vop.baidu.com/server_api", json=body, timeout=30)
    data = r.json()
    if data.get("err_no") != 0:
        raise RuntimeError(
            f"百度识别失败 err_no={data.get('err_no')}: {data.get('err_msg')}")
    results = data.get("result") or []
    return results[0] if results else ""