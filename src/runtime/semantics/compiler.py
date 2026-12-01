"""Compile natural-language goals with strict validation and safe fallback."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from prompts.semantic_prompt import (
    SEMANTIC_SYSTEM_PROMPT,
    SEMANTIC_USER_PROMPT_TEMPLATE,
)
from src.llm_client import chat_completion, load_config, parse_json_response
from src.runtime.semantics.grounding import target_matches_object
from src.runtime.semantics.models import (
    ConditionalAction,
    ConditionalRule,
    ConditionalTrigger,
    FallbackStrategy,
    SemanticGoal,
    SlotPosition,
    SortOrder,
)


_COMPLEX_MARKERS = (
    "如果",
    "否则",
    "除了",
    "除非",
    "当",
    "同时",
    "先",
    "再",
    "直到",
    "这个",
    "那个",
    "刚才",
    "同一个",
    "占用",
    "满",
)


class GoalCompiler:
    """Use the LLM only for bounded semantic extraction with hard fallback."""

    def __init__(
        self,
        use_llm: bool = True,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.use_llm = use_llm
        self.config = config or load_config()
        self.complex_instructions_only = bool(
            (self.config.get("agent_semantics", {}) or {}).get(
                "complex_instructions_only",
                True,
            )
        )

    def compile(
        self,
        instruction: str,
        intent: dict[str, Any],
        scene_data: dict[str, Any],
        conversation_context: dict[str, Any] | None = None,
    ) -> SemanticGoal:
        deterministic = self._deterministic_goal(
            instruction,
            intent,
            scene_data,
            conversation_context,
        )
        if not self.use_llm or not self._needs_llm(instruction):
            return deterministic

        try:
            user_prompt = SEMANTIC_USER_PROMPT_TEMPLATE.format(
                instruction=instruction,
                existing_intent=json.dumps(intent, ensure_ascii=False),
                scene_summary=self._scene_summary(scene_data),
                conversation_context=json.dumps(
                    conversation_context or {},
                    ensure_ascii=False,
                ),
            )
            response = chat_completion(
                system_prompt=SEMANTIC_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                config=self.config,
                temperature=0.0,
            )
            parsed = parse_json_response(response)
            if "error" in parsed:
                deterministic.notes.append(
                    f"LLM语义编译失败: {str(parsed.get('error'))[:120]}"
                )
                deterministic.source = "fallback"
                return deterministic
            candidate = SemanticGoal.model_validate(parsed)
            return self._merge_and_validate(
                deterministic,
                candidate,
                scene_data,
                instruction,
            )
        except (ValidationError, ValueError, TypeError, KeyError) as exc:
            deterministic.notes.append(
                f"LLM语义结果未通过校验: {str(exc)[:160]}"
            )
            deterministic.source = "fallback"
            return deterministic
        except Exception as exc:
            deterministic.notes.append(
                f"LLM语义调用异常: {str(exc)[:160]}"
            )
            deterministic.source = "fallback"
            return deterministic

    def _needs_llm(self, instruction: str) -> bool:
        if not self.complex_instructions_only:
            return True
        return any(marker in instruction for marker in _COMPLEX_MARKERS)

    def _deterministic_goal(
        self,
        instruction: str,
        intent: dict[str, Any],
        scene_data: dict[str, Any],
        conversation_context: dict[str, Any] | None,
    ) -> SemanticGoal:
        target_object = str(intent.get("target_object", "") or "")
        if (
            target_object in {"", "未知", "未知物体"}
            and conversation_context
        ):
            target_object = str(
                conversation_context.get("last_target_object", "") or ""
            )
        if target_object in {"未知", "未知物体"}:
            target_object = ""

        object_ids = self._resolve_target_ids(
            target_object,
            scene_data,
            intent.get("target_object_id"),
        )
        unknown_items = []
        if intent.get("reference_ambiguous"):
            object_ids = []
            unknown_items.append("多轮指代目标不唯一")
        constraints = [
            str(value)
            for value in (intent.get("constraints", []) or [])
        ]
        sort_order = self._extract_sort_order(instruction, constraints)
        fallback = FallbackStrategy.NONE
        fallback_slot = None
        conditions: list[ConditionalRule] = []
        has_slot_fallback = "占用" in instruction and (
            any(
                marker in instruction
                for marker in ("下一格", "下一个", "其他空", "别的格", "换一格")
            )
            or any(marker in instruction for marker in ("如果", "否则", "那就"))
        )
        if has_slot_fallback:
            fallback = FallbackStrategy.NEXT_FREE_SLOT
            slots = self._extract_explicit_slots(instruction)
            if len(slots) >= 2:
                fallback_slot = SlotPosition(
                    row=slots[-1][0],
                    col=slots[-1][1],
                )
            conditions.append(ConditionalRule(
                trigger=ConditionalTrigger.TARGET_SLOT_OCCUPIED,
                action=ConditionalAction.NEXT_FREE_SLOT,
                description="目标格位占用时使用下一个空闲格位",
            ))
        if "满" in instruction and any(
            marker in instruction for marker in ("停止", "停", "结束")
        ):
            conditions.append(ConditionalRule(
                trigger=ConditionalTrigger.BIN_FULL,
                action=ConditionalAction.STOP,
                description="料箱满时停止",
            ))
        require_upright = any(
            marker in instruction
            for marker in ("翻正", "正常姿态", "倒放")
        )
        unknowns = unknown_items
        if not object_ids and target_object:
            unknowns.append("target_object_id")

        return SemanticGoal(
            objective=str(
                intent.get("action")
                or intent.get("objective")
                or instruction
            )[:300],
            intent=str(intent.get("intent", "pick_and_place")),
            target_object=target_object,
            target_object_ids=object_ids,
            hard_constraints=constraints,
            preferences=[
                str(value)
                for value in (intent.get("preferences", []) or [])
            ],
            success_criteria=self._default_success_criteria(
                str(intent.get("intent", "")),
                instruction,
            ),
            unknowns=unknowns,
            sort_order=sort_order,
            require_upright=require_upright,
            fallback_strategy=fallback,
            fallback_slot=fallback_slot,
            conditions=conditions,
            expected_count=self._extract_count(intent, instruction),
            risk_level=self._risk_level(instruction),
            source="deterministic",
        )

    @staticmethod
    def _merge_and_validate(
        deterministic: SemanticGoal,
        candidate: SemanticGoal,
        scene_data: dict[str, Any],
        instruction: str,
    ) -> SemanticGoal:
        valid_ids = {
            str(obj.get("id"))
            for obj in scene_data.get("objects", []) or []
            if obj.get("id") is not None
        }
        unknown_ids = (
            set(candidate.target_object_ids) - valid_ids
            if valid_ids
            else set()
        )
        if unknown_ids:
            raise ValueError(
                "LLM引用了当前场景不存在的 object_id: "
                + ", ".join(sorted(unknown_ids))
            )

        hard_constraints = list(dict.fromkeys(
            deterministic.hard_constraints + candidate.hard_constraints
        ))
        conditions = list(deterministic.conditions)
        known_conditions = {
            (rule.trigger, rule.action) for rule in conditions
        }
        for rule in candidate.conditions:
            key = (rule.trigger, rule.action)
            if key not in known_conditions:
                conditions.append(rule)
                known_conditions.add(key)
        if deterministic.sort_order and candidate.sort_order:
            if deterministic.sort_order != candidate.sort_order:
                raise ValueError("LLM排序结果与原始指令确定性解析冲突")
        candidate_constraint_order = GoalCompiler._extract_sort_order(
            " ".join(candidate.hard_constraints),
            [],
        )
        if (
            deterministic.sort_order
            and candidate_constraint_order
            and deterministic.sort_order != candidate_constraint_order
        ):
            raise ValueError("LLM约束文本与原始指令排序冲突")
        deterministic_ids = set(deterministic.target_object_ids)
        candidate_ids = set(candidate.target_object_ids)
        selected_ids = (
            candidate.target_object_ids
            if candidate_ids
            and (
                not deterministic.target_object
                or (
                    bool(deterministic_ids)
                    and candidate_ids.issubset(deterministic_ids)
                    and (
                        candidate_ids == deterministic_ids
                        or GoalCompiler._allows_subset(instruction)
                    )
                )
            )
            else deterministic.target_object_ids
        )
        merged = candidate.model_copy(update={
            "intent": deterministic.intent,
            "target_object": (
                deterministic.target_object or candidate.target_object
            ),
            "target_object_ids": (
                selected_ids
            ),
            "hard_constraints": hard_constraints,
            "conditions": conditions,
            "sort_order": (
                deterministic.sort_order or candidate.sort_order
            ),
            "require_upright": (
                deterministic.require_upright or candidate.require_upright
            ),
            "fallback_strategy": (
                deterministic.fallback_strategy
                if deterministic.fallback_strategy
                != FallbackStrategy.NONE
                else candidate.fallback_strategy
            ),
            "fallback_slot": (
                deterministic.fallback_slot or candidate.fallback_slot
            ),
            "source": "llm",
        })
        if not merged.success_criteria:
            merged.success_criteria = deterministic.success_criteria
        return merged

    @staticmethod
    def _allows_subset(instruction: str) -> bool:
        if any(word in instruction for word in ("全部", "所有", "每个")):
            return False
        return any(
            word in instruction
            for word in ("最", "前", "后", "左", "右", "上", "下", "这个")
        ) or bool(
            re.search(r"[0-9一二三四五六七八九十百两]\s*[个块只]", instruction)
        )

    @staticmethod
    def _resolve_target_ids(
        target_object: str,
        scene_data: dict[str, Any],
        explicit_id: Any = None,
    ) -> list[str]:
        objects = scene_data.get("objects", []) or []
        ids = {
            str(obj.get("id"))
            for obj in objects
            if obj.get("id") is not None
        }
        if explicit_id is not None and str(explicit_id) in ids:
            return [str(explicit_id)]
        if not target_object:
            return []
        matches = [
            str(obj.get("id"))
            for obj in objects
            if obj.get("id") is not None
            and target_matches_object(obj, target_object)
        ]
        return sorted(matches)[:20]

    @staticmethod
    def _extract_sort_order(
        instruction: str,
        constraints: list[str],
    ) -> SortOrder | None:
        text = instruction + " " + " ".join(constraints)
        mappings = [
            (("从右往左", "从右到左", "从右至左"), SortOrder.RIGHT_TO_LEFT),
            (("从左往右", "从左到右", "从左至右"), SortOrder.LEFT_TO_RIGHT),
            (("从上到下", "从上往下", "自上而下"), SortOrder.TOP_TO_BOTTOM),
            (("从下到上", "从下往上", "自下而上"), SortOrder.BOTTOM_TO_TOP),
        ]
        for markers, order in mappings:
            if any(marker in text for marker in markers):
                return order
        if "密集" in text:
            return SortOrder.DENSITY_DESC
        return None

    @staticmethod
    def _extract_explicit_slots(
        instruction: str,
    ) -> list[tuple[int, int]]:
        import re
        from src.tools.slot_parser import _cn_to_int

        results = []
        pattern = re.compile(
            r"第\s*([一二三四五六七八九十百\d]+)\s*排"
            r"\s*第\s*([一二三四五六七八九十百\d]+)\s*[格列]"
        )
        for row_text, col_text in pattern.findall(instruction):
            row = _cn_to_int(row_text)
            col = _cn_to_int(col_text)
            if row and col:
                results.append((row, col))
        return results

    @staticmethod
    def _extract_count(
        intent: dict[str, Any],
        instruction: str,
    ) -> int | None:
        from src.task_planner import _parse_count

        quantity = intent.get("quantity")
        if quantity:
            return _parse_count(quantity)
        if "全部" in instruction or "所有" in instruction:
            return None
        return None

    @staticmethod
    def _default_success_criteria(intent: str, instruction: str) -> list[str]:
        criteria = ["动作执行结果符合当前用户目标"]
        if intent == "sort":
            criteria = ["目标物体完成装箱", "执行顺序和格位满足用户约束"]
        elif intent == "query":
            criteria = ["已获取并报告当前场景信息"]
        if "无碰撞" in instruction or "不得碰撞" in instruction:
            criteria.append("执行过程中无碰撞")
        return criteria

    @staticmethod
    def _risk_level(instruction: str) -> str:
        if any(word in instruction for word in ("急停", "危险", "碰撞", "高速")):
            return "high"
        if any(word in instruction for word in ("翻正", "密集", "挤")):
            return "medium"
        return "low"

    @staticmethod
    def _scene_summary(scene_data: dict[str, Any]) -> str:
        lines = []
        for obj in (scene_data.get("objects", []) or [])[:30]:
            lines.append(
                f"{obj.get('id')} | {obj.get('class')} | "
                f"{obj.get('orientation', 'normal')}"
            )
        layout = (scene_data.get("scene_info", {}) or {}).get("bin_layout", {}) or {}
        return "\n".join(lines) + (
            f"\nbin={layout.get('rows')}x{layout.get('columns')} "
            f"occupied={layout.get('occupied_slots', [])}"
        )
