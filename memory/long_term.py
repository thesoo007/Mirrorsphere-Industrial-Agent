"""Long-term episodic memory and deterministic experience retrieval."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
import shutil
import uuid
from typing import Any

from memory.audit import (
    MEMORY_SCHEMA_VERSION,
    checksum,
    runtime_metadata,
)
from memory.retrieval import (
    build_scene_fingerprint,
    compact_actions,
    compact_corrections,
    experience_score,
    failure_score,
    outcome_quality,
)


MEMORY_FILE = os.path.join(os.path.dirname(__file__), "long_term_memory.json")


def _default_stats() -> dict[str, Any]:
    return {
        "total_tasks": 0,
        "successful_tasks": 0,
        "partial_tasks": 0,
        "failed_tasks": 0,
        "success_rate": 0.0,
        "common_failures": {},
    }


class LongTermMemory:
    """Persist full task episodes and retrieve relevant prior decisions."""

    def __init__(
        self,
        storage_path: str | None = None,
        retrieval_enabled: bool = True,
        retrieval_limit: int = 3,
        minimum_score: float = 0.18,
        max_episodes: int = 200,
    ) -> None:
        self.storage_path = storage_path or MEMORY_FILE
        self.retrieval_enabled = retrieval_enabled
        self.retrieval_limit = max(1, min(int(retrieval_limit), 10))
        self.minimum_score = max(0.0, min(float(minimum_score), 1.0))
        self.max_episodes = max(1, int(max_episodes))
        self.failure_cases: list[dict[str, Any]] = []
        self.success_cases: list[dict[str, Any]] = []
        self.episodes: list[dict[str, Any]] = []
        self.environment_stats = _default_stats()
        self._loaded_schema_version = 0
        self._load_error = ""
        self._corrupt_path = ""
        self.last_save_error = ""
        self.last_retrieval_audit: dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        """Load new episodic data and legacy memory files."""
        if not os.path.exists(self.storage_path):
            return
        try:
            with open(self.storage_path, "r", encoding="utf-8") as file:
                data = json.load(file)
            if not isinstance(data, dict):
                raise ValueError("memory root must be an object")
            expected_checksum = data.get("integrity_sha256")
            if expected_checksum:
                payload = {
                    key: value
                    for key, value in data.items()
                    if key != "integrity_sha256"
                }
                if checksum(payload) != expected_checksum:
                    raise ValueError("memory integrity checksum mismatch")
            schema_version = int(data.get("schema_version", 1) or 1)
            if schema_version > MEMORY_SCHEMA_VERSION:
                raise ValueError(
                    f"unsupported future memory schema: {schema_version}"
                )
        except (json.JSONDecodeError, OSError, ValueError) as exc:
            self._load_error = str(exc)
            return

        self._loaded_schema_version = schema_version
        self.failure_cases = [
            item for item in data.get("failure_cases", []) if isinstance(item, dict)
        ]
        self.success_cases = [
            item for item in data.get("success_cases", []) if isinstance(item, dict)
        ]
        self.episodes = [
            item for item in data.get("episodes", []) if isinstance(item, dict)
        ]
        self.environment_stats = self._normalize_stats(
            data.get("environment_stats", {})
        )

    @staticmethod
    def _normalize_stats(raw: dict[str, Any] | None) -> dict[str, Any]:
        raw = raw or {}
        stats = {**_default_stats(), **raw}
        stats["common_failures"] = dict(stats.get("common_failures") or {})
        total = max(0, int(stats.get("total_tasks", 0) or 0))
        successful = int(stats.get("successful_tasks", 0) or 0)
        if "successful_tasks" not in raw:
            successful = round(
                total * float(stats.get("success_rate", 0.0) or 0.0)
            )
        partial = max(0, int(stats.get("partial_tasks", 0) or 0))
        failed = int(stats.get("failed_tasks", 0) or 0)
        if "failed_tasks" not in raw:
            failed = max(0, total - successful - partial)
        stats["total_tasks"] = total
        stats["successful_tasks"] = min(max(0, successful), total)
        stats["partial_tasks"] = min(max(0, partial), total)
        stats["failed_tasks"] = min(max(0, failed), total)
        stats["success_rate"] = (
            stats["successful_tasks"] / total if total else 0.0
        )
        return stats

    def _save(self) -> None:
        """Atomically persist bounded memory without changing runtime behavior."""
        directory = os.path.dirname(self.storage_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        if not self._protect_existing_file():
            self.last_save_error = "无法备份或隔离现有记忆文件，已取消写入"
            return
        data = {
            "schema_version": MEMORY_SCHEMA_VERSION,
            "metadata": runtime_metadata(),
            "last_saved_at": datetime.now(timezone.utc).isoformat(),
            "episodes": self.episodes[-self.max_episodes:],
            "failure_cases": self.failure_cases[-200:],
            "success_cases": self.success_cases[-100:],
            "environment_stats": self.environment_stats,
        }
        data["integrity_sha256"] = checksum(data)
        temporary = self.storage_path + ".tmp"
        try:
            with open(temporary, "w", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False, indent=2)
            os.replace(temporary, self.storage_path)
            self.last_save_error = ""
            self._loaded_schema_version = MEMORY_SCHEMA_VERSION
        except OSError as exc:
            self.last_save_error = str(exc)
            try:
                if os.path.exists(temporary):
                    os.remove(temporary)
            except OSError:
                pass

    def _protect_existing_file(self) -> bool:
        """Preserve corrupt or legacy memory before the next write."""
        if not os.path.exists(self.storage_path):
            return True
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if self._load_error:
            if not self._corrupt_path:
                self._corrupt_path = (
                    f"{self.storage_path}.corrupt-{stamp}.json"
                )
                try:
                    os.replace(self.storage_path, self._corrupt_path)
                except OSError:
                    return False
            return True
        if 0 < self._loaded_schema_version < MEMORY_SCHEMA_VERSION:
            backup = (
                f"{self.storage_path}.v{self._loaded_schema_version}.bak"
            )
            if not os.path.exists(backup):
                try:
                    shutil.copy2(self.storage_path, backup)
                except OSError:
                    return False
        return True

    def record_failure(
        self,
        action: str,
        failure_type: str,
        failure_message: str,
        correction: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> None:
        """Keep the legacy failure case for immediate reflection compatibility."""
        failure_id = f"failure-{uuid.uuid4().hex[:16]}"
        linked_corrections = []
        for index, item in enumerate(correction or []):
            if isinstance(item, dict):
                linked_corrections.append({
                    **item,
                    "correction_id": (
                        item.get("correction_id")
                        or f"correction-{uuid.uuid4().hex[:16]}-{index}"
                    ),
                    "parent_failure_id": failure_id,
                })
            else:
                linked_corrections.append(item)
        case = {
            "failure_id": failure_id,
            "action": action,
            "failure_type": failure_type,
            "failure_message": failure_message,
            "correction": linked_corrections,
            "context": context or {},
            "resolution_status": "unknown",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.failure_cases.append(case)
        common = self.environment_stats.setdefault("common_failures", {})
        common[failure_type] = int(common.get(failure_type, 0)) + 1
        self._save()

    def record_success(self, task_summary: dict[str, Any]) -> None:
        """Legacy compatibility entry point for a successful task summary."""
        self.success_cases.append(task_summary)
        self._record_outcome("success")
        self._save()

    def record_episode(self, episode: dict[str, Any]) -> None:
        """Persist one complete task and update outcome statistics once."""
        task_id = str(episode.get("task_id", "")).strip()
        if not task_id:
            return
        episode.setdefault(
            "schema_version",
            MEMORY_SCHEMA_VERSION,
        )
        episode.setdefault("runtime_metadata", runtime_metadata())
        for index, existing in enumerate(self.episodes):
            if existing.get("task_id") == task_id:
                self.episodes[index] = episode
                self._save()
                return

        self.episodes.append(episode)
        status = str((episode.get("outcome") or {}).get("status", "failed"))
        self._record_outcome(status)
        self._save()

    def _record_outcome(self, status: str) -> None:
        stats = self.environment_stats
        stats["total_tasks"] = int(stats.get("total_tasks", 0)) + 1
        if status == "success":
            stats["successful_tasks"] = int(stats.get("successful_tasks", 0)) + 1
        elif status == "partial":
            stats["partial_tasks"] = int(stats.get("partial_tasks", 0)) + 1
        else:
            stats["failed_tasks"] = int(stats.get("failed_tasks", 0)) + 1
        total = stats["total_tasks"]
        stats["success_rate"] = stats.get("successful_tasks", 0) / max(total, 1)

    @staticmethod
    def _compact_episode(
        episode: dict[str, Any],
        score: float,
        outcome: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raw_failures = episode.get("failures", [])
        if not isinstance(raw_failures, list):
            raw_failures = []
        return {
            "task_id": episode.get("task_id", ""),
            "instruction": episode.get("instruction", ""),
            "intent": episode.get("intent", ""),
            "target_object": episode.get("target_object", ""),
            "constraints": episode.get("constraints", []) or [],
            "scene_fingerprint": episode.get("scene_fingerprint", {}) or {},
            "plan_actions": compact_actions(episode.get("plan", []) or []),
            "failures": [
                {
                    "action": item.get("action", ""),
                    "failure_type": item.get("failure_type", ""),
                    "failure_message": item.get("failure_message", ""),
                }
                for item in raw_failures[:8]
                if isinstance(item, dict)
            ],
            "corrections": compact_corrections(
                episode.get("corrections", []) or []
            ),
            "outcome": outcome or episode.get("outcome", {}) or {},
            "score": score,
        }

    def retrieve_experiences(
        self,
        instruction: str,
        intent: dict[str, Any],
        scene_data: dict[str, Any] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return relevant task episodes ranked by usefulness and recency."""
        if not self.retrieval_enabled:
            self.last_retrieval_audit = {
                "kind": "experiences",
                "enabled": False,
                "returned": 0,
            }
            return []
        limit = min(limit or self.retrieval_limit, self.retrieval_limit)
        fingerprint = build_scene_fingerprint(scene_data)
        candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []

        for episode in self.episodes[-self.max_episodes:]:
            candidates.append((episode, episode))

        episode_ids = {episode.get("task_id") for episode in self.episodes}
        for summary in self.success_cases[-100:]:
            if summary.get("task_id") in episode_ids:
                continue
            failures = int(summary.get("failures", 0) or 0)
            candidates.append((
                summary,
                {
                    "task_id": summary.get("task_id", ""),
                    "instruction": summary.get("instruction", ""),
                    "intent": "",
                    "constraints": [],
                    "outcome": {
                        "status": "success" if failures == 0 else "partial",
                        "final_success": failures == 0,
                    },
                    "commands": [],
                },
            ))

        ranked = []
        count = max(1, len(candidates))
        for index, (source, comparable) in enumerate(candidates):
            score = experience_score(
                comparable,
                instruction,
                intent,
                fingerprint,
                (index + 1) / count,
            )
            if score < self.minimum_score:
                continue
            ranked.append(
                self._compact_episode(
                    source,
                    score,
                    comparable.get("outcome"),
                )
            )
        ranked.sort(key=lambda item: item["score"], reverse=True)
        results = ranked[:limit]
        self.last_retrieval_audit = {
            "kind": "experiences",
            "enabled": True,
            "returned": len(results),
            "experience_ids": [
                item.get("task_id", "") for item in results
            ],
        }
        return results

    def retrieve_failures(
        self,
        action: str,
        failure_type: str,
        instruction: str = "",
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve similar failures and corrections for reflection prompts."""
        if not self.retrieval_enabled:
            self.last_retrieval_audit = {
                "kind": "failures",
                "enabled": False,
                "returned": 0,
            }
            return []
        limit = min(limit or self.retrieval_limit, self.retrieval_limit)
        items: list[dict[str, Any]] = []

        for episode in self.episodes[-self.max_episodes:]:
            outcome = episode.get("outcome", {}) or {}
            corrections = compact_corrections(
                episode.get("corrections", []) or []
            )
            for failure in episode.get("failures", []) or []:
                items.append({
                    "task_id": episode.get("task_id", ""),
                    "instruction": episode.get("instruction", ""),
                    "action": failure.get("action", ""),
                    "failure_type": failure.get("failure_type", ""),
                    "failure_message": failure.get("failure_message", ""),
                    "corrections": corrections,
                    "outcome": outcome,
                })

        for case in self.failure_cases[-200:]:
            context = case.get("context", {}) or {}
            step = context.get("step", {}) or {}
            result = context.get("result", {}) or {}
            items.append({
                "task_id": (
                    context.get("task_id")
                    or result.get("task_id")
                    or ""
                ),
                "instruction": step.get("expected_outcome", ""),
                "action": case.get("action", ""),
                "failure_type": case.get("failure_type", ""),
                "failure_message": case.get("failure_message", ""),
                "corrections": compact_corrections(
                    case.get("correction", []) or []
                ),
                "outcome": {
                    "status": str(context.get("decision", "failed")),
                    "final_success": False,
                },
            })

        ranked = []
        count = max(1, len(items))
        for index, item in enumerate(items):
            score = failure_score(
                item,
                action,
                failure_type,
                instruction,
                (index + 1) / count,
            )
            if score < self.minimum_score:
                continue
            ranked.append({**item, "score": score})
        ranked.sort(key=lambda item: item["score"], reverse=True)
        results = ranked[:limit]
        self.last_retrieval_audit = {
            "kind": "failures",
            "enabled": True,
            "returned": len(results),
            "experience_ids": [
                item.get("task_id", "") for item in results
            ],
        }
        return results

    def find_similar_failures(
        self, action: str, failure_type: str | None = None
    ) -> list[dict[str, Any]]:
        matches = [
            case for case in self.failure_cases
            if case.get("action") == action
            and (
                failure_type is None
                or case.get("failure_type") == failure_type
            )
        ]
        return matches[-5:]

    def get_correction_suggestion(
        self, action: str, failure_type: str
    ) -> list[dict[str, Any]] | None:
        cases = self.retrieve_failures(action, failure_type, limit=5)
        for case in cases:
            if outcome_quality(case.get("outcome")) >= 0.55:
                return case.get("corrections") or None
        return None

    def get_stats(self) -> dict[str, Any]:
        evidence_counts: dict[str, int] = {}
        for episode in self.episodes:
            level = str(
                (episode.get("outcome") or {}).get(
                    "evidence_level",
                    "unknown",
                )
            )
            evidence_counts[level] = evidence_counts.get(level, 0) + 1
        return {
            **self.environment_stats,
            "failure_cases_count": len(self.failure_cases),
            "success_cases_count": len(self.success_cases),
            "episodes_count": len(self.episodes),
            "retrieval_enabled": self.retrieval_enabled,
            "memory_schema_version": MEMORY_SCHEMA_VERSION,
            "loaded_schema_version": self._loaded_schema_version,
            "load_error": self._load_error,
            "last_save_error": self.last_save_error,
            "evidence_counts": evidence_counts,
        }

    def clear(self) -> None:
        self.failure_cases = []
        self.success_cases = []
        self.episodes = []
        self.environment_stats = _default_stats()
        if os.path.exists(self.storage_path):
            os.remove(self.storage_path)
