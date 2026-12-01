"""Build compact, JSON-safe episodes from a completed Agent task."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from memory.audit import (
    AGENT_VERSION,
    EPISODE_SCHEMA_VERSION,
    evidence_confidence,
    evidence_level,
    runtime_metadata,
    stable_id,
)
from memory.retrieval import build_scene_fingerprint


def _message(value: Any, limit: int = 300) -> str:
    return str(value or "")[:limit]


def _compact_step(step: Any) -> dict[str, Any]:
    if not isinstance(step, dict):
        return {"action": str(step)}
    return {
        "step": step.get("step"),
        "action": step.get("action", ""),
        "target": _message(step.get("target", ""), 120),
        "params": _safe_json(step.get("params", {})),
        "expected_outcome": _message(step.get("expected_outcome", ""), 180),
        "reason": _message(step.get("reason", ""), 180),
    }


def _compact_result(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        return {"message": _message(result)}
    ignored = {"snapshot", "scene_objects", "results"}
    return {
        key: _safe_json(value)
        for key, value in result.items()
        if key not in ignored
    }


def _safe_json(value: Any, depth: int = 0) -> Any:
    """Convert task data to bounded JSON values."""
    if depth > 4:
        return _message(value, 120)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _message(value, 500)
    if isinstance(value, dict):
        return {
            str(key): _safe_json(item, depth + 1)
            for key, item in list(value.items())[:30]
        }
    if isinstance(value, (list, tuple)):
        return [_safe_json(item, depth + 1) for item in list(value)[:30]]
    return _message(value, 200)


def build_episode(
    *,
    summary: dict[str, Any],
    intent: dict[str, Any],
    scene_data: dict[str, Any],
    task_sequence: list[dict[str, Any]],
    execution_history: list[dict[str, Any]],
    outcome: dict[str, Any],
) -> dict[str, Any]:
    executed = []
    failures = []
    for record_index, record in enumerate(execution_history[-60:]):
        step = record.get("step", {}) or {}
        result = record.get("result", {}) or {}
        item = {
            "step": _compact_step(step),
            "status": record.get("status", ""),
            "result": _compact_result(result),
            "timestamp": record.get("timestamp"),
        }
        executed.append(item)
        if record.get("status") == "failed":
            failure_id = stable_id(
                summary.get("task_id", ""),
                "failure",
                record_index,
                step.get("step", ""),
                step.get("action", ""),
            )
            failures.append({
                "failure_id": failure_id,
                "action": step.get("action", ""),
                "failure_type": result.get("failure_type", "unknown"),
                "failure_message": _message(result.get("message", "")),
                "step": _compact_step(step),
                "resolution_status": "unknown",
            })

    corrections = []
    for correction_index, step in enumerate(task_sequence):
        if not str((step or {}).get("step", "")).startswith("C"):
            continue
        compact = _compact_step(step)
        compact["correction_id"] = stable_id(
            summary.get("task_id", ""),
            "correction",
            correction_index,
            step.get("step", ""),
            step.get("action", ""),
        )
        compact["parent_failure_id"] = None
        corrections.append(compact)
    level = evidence_level(execution_history)
    return {
        "schema_version": EPISODE_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runtime_metadata": runtime_metadata(intent),
        "task_id": summary.get("task_id", ""),
        "instruction": _message(summary.get("instruction", ""), 500),
        "intent": intent.get("intent", ""),
        "target_object": intent.get("target_object", ""),
        "constraints": _safe_json(intent.get("constraints", []) or []),
        "sort_order": intent.get("sort_order"),
        "priority_region": intent.get("priority_region"),
        "scene_fingerprint": build_scene_fingerprint(scene_data),
        "plan": [_compact_step(step) for step in task_sequence[-60:]],
        "execution_history": executed,
        "failures": failures[-20:],
        "corrections": corrections[-20:],
        "summary": {
            key: _safe_json(value)
            for key, value in summary.items()
            if key not in {"instruction"}
        },
        "outcome": {
            "status": outcome.get("status", "failed"),
            "completed": bool(outcome.get("completed", False)),
            "final_success": bool(outcome.get("final_success", False)),
            "reason": _message(outcome.get("reason", ""), 300),
            "evidence_level": level,
            "confidence": evidence_confidence(level),
        },
        "software_version": AGENT_VERSION,
    }
