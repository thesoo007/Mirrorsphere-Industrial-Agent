"""Conservative memory metadata and evidence classification.

These helpers do not affect retrieval ranking, planning, or device commands.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


MEMORY_SCHEMA_VERSION = 3
EPISODE_SCHEMA_VERSION = 3
AGENT_VERSION = "stage3a1"
CAPABILITY_VERSION = "stage2"


def stable_id(*parts: Any, length: int = 16) -> str:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:length]


def protocol_version() -> str:
    """Read the existing protocol constant without modifying communication."""
    try:
        from src.simulation.agent_ws_server import PROTOCOL_VERSION

        return str(PROTOCOL_VERSION)
    except Exception:
        return "unknown"


def runtime_metadata(
    intent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    intent = intent or {}
    return {
        "agent_version": AGENT_VERSION,
        "capability_version": CAPABILITY_VERSION,
        "unity_protocol_version": protocol_version(),
        "robot_profile": str(intent.get("robot_profile", "default")),
    }


def evidence_level(execution_history: list[dict[str, Any]]) -> str:
    """Infer only the evidence already present in the task history."""
    mutation_completed = False
    state_verified = False
    physical_verified = False
    mutation_actions = {
        "generate_scene",
        "reset_scene",
        "reset_robot",
        "sort_object",
        "reorient_object",
        "start_batch_sorting",
    }

    for record in execution_history:
        step = record.get("step", {}) or {}
        result = record.get("result", {}) or {}
        action = str(step.get("action", ""))
        success = bool(result.get("success"))
        if action in mutation_actions and success:
            mutation_completed = True
            continue
        if (
            mutation_completed
            and action in {"get_scene_snapshot", "get_scene_objects"}
            and success
        ):
            state_verified = True
        visual = result.get("visual_decision") or result.get("inspection")
        if isinstance(visual, dict) and visual:
            physical_verified = True

    if physical_verified:
        return "physical_verified"
    if state_verified:
        return "state_verified"
    return "command_only"


def evidence_confidence(level: str) -> str:
    return {
        "physical_verified": "high",
        "state_verified": "medium",
        "command_only": "low",
    }.get(level, "low")


def checksum(data: Any) -> str:
    serialized = json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
