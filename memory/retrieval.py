"""Deterministic retrieval helpers for long-term task experience."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Any


_DIRECTION_ALIASES = {
    "从右往左": "从右到左",
    "从右至左": "从右到左",
    "从左往右": "从左到右",
    "从左至右": "从左到右",
}


def normalize_text(value: Any) -> str:
    """Normalize Chinese instruction text for lightweight similarity search."""
    text = str(value or "").lower()
    for source, target in _DIRECTION_ALIASES.items():
        text = text.replace(source, target)
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", text)


def text_similarity(left: Any, right: Any) -> float:
    """Return a stable 0..1 similarity without an external embedding service."""
    a = normalize_text(left)
    b = normalize_text(right)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    sequence = SequenceMatcher(None, a, b).ratio()
    a_bigrams = {a[i:i + 2] for i in range(max(1, len(a) - 1))}
    b_bigrams = {b[i:i + 2] for i in range(max(1, len(b) - 1))}
    union = a_bigrams | b_bigrams
    overlap = len(a_bigrams & b_bigrams) / len(union) if union else 0.0
    return round(0.65 * sequence + 0.35 * overlap, 4)


def build_scene_fingerprint(scene_data: dict[str, Any] | None) -> dict[str, Any]:
    """Keep scene information useful for matching, without poses or images."""
    scene_data = scene_data or {}
    objects = scene_data.get("objects", []) or []
    scene_info = scene_data.get("scene_info", {}) or {}
    bin_layout = scene_info.get("bin_layout", {}) or {}
    class_counts: dict[str, int] = {}
    for obj in objects:
        class_name = str(obj.get("class", "unknown"))
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    return {
        "object_count": len(objects),
        "object_classes": sorted(class_counts),
        "class_counts": class_counts,
        "bin_rows": bin_layout.get("rows"),
        "bin_cols": bin_layout.get("columns"),
        "occupied_count": len(bin_layout.get("occupied_slots", []) or []),
    }


def _scene_similarity(
    current: dict[str, Any] | None,
    candidate: dict[str, Any] | None,
) -> float:
    if not candidate:
        return 0.35
    current = current or {}
    current_classes = set(current.get("object_classes", []) or [])
    candidate_classes = set(candidate.get("object_classes", []) or [])
    classes = (
        len(current_classes & candidate_classes) / len(current_classes | candidate_classes)
        if current_classes | candidate_classes
        else 0.5
    )
    current_count = current.get("object_count")
    candidate_count = candidate.get("object_count")
    if isinstance(current_count, int) and isinstance(candidate_count, int):
        count_score = 1.0 / (1.0 + abs(current_count - candidate_count))
    else:
        count_score = 0.5
    same_bin = int(
        current.get("bin_rows") == candidate.get("bin_rows")
        and current.get("bin_cols") == candidate.get("bin_cols")
    )
    return 0.55 * classes + 0.30 * count_score + 0.15 * same_bin


def outcome_quality(outcome: dict[str, Any] | None) -> float:
    """Score whether an experience is safe and useful to recommend."""
    outcome = outcome or {}
    status = str(outcome.get("status", "")).lower()
    if outcome.get("final_success") is True or status == "success":
        return 1.0
    if status == "partial":
        return 0.55
    if status in {"stopped", "cancelled"}:
        return 0.2
    if status == "failed":
        return 0.15
    return 0.35


def experience_score(
    experience: dict[str, Any],
    instruction: str,
    intent: dict[str, Any],
    scene_fingerprint: dict[str, Any] | None,
    recency: float,
) -> float:
    """Combine semantic, structured, outcome and freshness signals."""
    current_constraints = set(map(str, intent.get("constraints", []) or []))
    candidate_constraints = set(
        map(str, experience.get("constraints", []) or [])
    )
    constraint_score = (
        len(current_constraints & candidate_constraints)
        / len(current_constraints | candidate_constraints)
        if current_constraints | candidate_constraints
        else 0.5
    )
    intent_score = 1.0 if experience.get("intent") == intent.get("intent") else 0.0
    score = (
        0.40 * text_similarity(instruction, experience.get("instruction", ""))
        + 0.20 * intent_score
        + 0.15 * _scene_similarity(
            scene_fingerprint, experience.get("scene_fingerprint")
        )
        + 0.10 * constraint_score
        + 0.10 * outcome_quality(experience.get("outcome"))
        + 0.05 * max(0.0, min(1.0, recency))
    )
    return round(max(0.0, min(1.0, score)), 4)


def failure_score(
    failure: dict[str, Any],
    action: str,
    failure_type: str,
    instruction: str,
    recency: float,
) -> float:
    exact_type = 1.0 if failure.get("failure_type") == failure_type else 0.0
    exact_action = 1.0 if failure.get("action") == action else 0.0
    score = (
        0.50 * exact_type
        + 0.20 * exact_action
        + 0.20 * text_similarity(instruction, failure.get("instruction", ""))
        + 0.07 * outcome_quality(failure.get("outcome"))
        + 0.03 * max(0.0, min(1.0, recency))
    )
    return round(max(0.0, min(1.0, score)), 4)


def compact_actions(steps: list[dict[str, Any]], limit: int = 12) -> list[str]:
    """Keep action ordering without leaking stale object ids into prompts."""
    actions: list[str] = []
    for step in steps[-limit:]:
        if not isinstance(step, dict):
            continue
        action = str(step.get("action", "")).strip()
        outcome = str(step.get("expected_outcome", "")).strip()
        if action:
            actions.append(f"{action}: {outcome[:80]}" if outcome else action)
    return actions


def compact_corrections(
    corrections: list[dict[str, Any]], limit: int = 8
) -> list[dict[str, str]]:
    result = []
    for step in corrections[-limit:]:
        if not isinstance(step, dict):
            continue
        result.append({
            "action": str(step.get("action", "")),
            "reason": str(step.get("reason", ""))[:120],
        })
    return result


def format_planning_context(experiences: list[dict[str, Any]]) -> str:
    if not experiences:
        return "（无相关历史经验）"
    lines = []
    for index, item in enumerate(experiences, 1):
        outcome = item.get("outcome", {}) or {}
        status = outcome.get("status", "unknown")
        lines.append(
            f"{index}. 历史任务：{str(item.get('instruction', ''))[:100]}"
            f" | 意图：{item.get('intent', 'unknown')} | 结果：{status}"
        )
        actions = item.get("plan_actions", []) or []
        if actions:
            lines.append("   历史动作顺序：" + " -> ".join(actions[:8]))
        failures = item.get("failures", []) or []
        if failures:
            summary = "；".join(
                f"{f.get('action', '?')}:{f.get('failure_type', '?')}"
                for f in failures[:4]
            )
            lines.append("   需要规避的失败：" + summary)
        corrections = item.get("corrections", []) or []
        if corrections:
            summary = "；".join(
                f"{c.get('action', '?')}({c.get('reason', '')[:50]})"
                for c in corrections[:4]
            )
            lines.append("   历史参考修正：" + summary)
    lines.append(
        "以上仅为历史参考。目标物体、scene_revision、格位和占用状态必须以当前场景为准。"
    )
    return "\n".join(lines)


def format_reflection_context(failures: list[dict[str, Any]]) -> str:
    if not failures:
        return "（无相似失败经验）"
    lines = []
    for index, item in enumerate(failures, 1):
        lines.append(
            f"{index}. 动作={item.get('action', '?')}"
            f" 失败码={item.get('failure_type', '?')}"
            f" 原因={str(item.get('failure_message', ''))[:120]}"
        )
        corrections = item.get("corrections", []) or []
        if corrections:
            text = "；".join(
                f"{c.get('action', '?')}({c.get('reason', '')[:50]})"
                for c in corrections[:4]
            )
            lines.append("   曾尝试的修正：" + text)
        lines.append(
            "   对应任务最终结果："
            + str((item.get("outcome") or {}).get("status", "unknown"))
        )
    lines.append(
        "历史修正只用于参考；必须使用当前真实 object_id、格位和成功条件重新校验。"
    )
    return "\n".join(lines)
