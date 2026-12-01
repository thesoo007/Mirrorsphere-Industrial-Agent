"""格位解析工具：把自然语言位置描述转成 {row, col}。

供 sort_object 等需要"精确格位"的命令在执行层做参数归一化，
把 LLM 输出的中文位置（"第二排第三格""右上角"）转成 Unity 需要的 {row, col}。
无法确定时返回 None，交由上层要求澄清，不猜测坐标。
"""

from __future__ import annotations

import re

_DIGIT = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
          "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _cn_to_int(text: str | None) -> int | None:
    """中文数字/阿拉伯数字 → int；无法识别返回 None。"""
    if not text:
        return None
    if text.isdigit():
        return int(text)
    total, section = 0, 0
    for ch in text:
        if ch in _DIGIT:
            section = _DIGIT[ch]
        elif ch == "十":
            total += (section or 1) * 10
            section = 0
        elif ch == "百":
            total += (section or 1) * 100
            section = 0
        else:
            return None
    total += section
    return total if total > 0 else None


def parse_slot_desc(text: str | None, rows: int = 3, cols: int = 5) -> dict | None:
    """把位置描述转成 {"row": N, "col": N}；无法解析返回 None。

    规则：
    - "第N排/第N行" → row=N；"第N格/第N列" → col=N
    - 左上(1,1) 右上(1,cols) 左下(rows,1) 右下(rows,cols) 中间/中心((rows+1)//2,(cols+1)//2)
    """
    if not text:
        return None
    text = text.strip()
    if not text:
        return None
    if "左上" in text:
        return {"row": 1, "col": 1}
    if "右上" in text:
        return {"row": 1, "col": cols}
    if "左下" in text:
        return {"row": rows, "col": 1}
    if "右下" in text:
        return {"row": rows, "col": cols}
    if "中间" in text or "中心" in text:
        return {"row": (rows + 1) // 2, "col": (cols + 1) // 2}

    row = col = None
    for num, unit in re.findall(r"第\s*([0-9一二三四五六七八九十]+)\s*(排|行|格|列)", text):
        v = _cn_to_int(num)
        if v is None:
            continue
        if unit in ("排", "行"):
            row = v
        elif unit in ("格", "列"):
            col = v
    if row is None or col is None:
        return None
    return {"row": row, "col": col}