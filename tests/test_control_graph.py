from __future__ import annotations

from copy import deepcopy
import unittest

from memory.short_term import ShortTermMemory
from src.runtime.control_graph import AgentControlGraphRuntime
from src.runtime.models import GoalSpec
from src.runtime.policy import PolicyEngine
from src.runtime.runtime import AgentRuntime
from src.runtime.semantics.models import SemanticGoal


class ScriptedExecutor:
    def __init__(self, scene: dict, handler=None) -> None:
        self.scene = scene
        self.handler = handler
        self.actions: list[str] = []
        self.calls_by_action: dict[str, int] = {}

    def execute_step(self, step: dict) -> dict:
        action = str(step.get("action", ""))
        self.actions.append(action)
        count = self.calls_by_action.get(action, 0) + 1
        self.calls_by_action[action] = count
        if self.handler is not None:
            result = self.handler(action, step, count)
            if result is not None:
                return result
        if action in {"get_scene_snapshot", "get_scene_objects"}:
            return {
                "success": True,
                "message": "snapshot",
                "snapshot": deepcopy(self.scene),
            }
        return {
            "success": True,
            "message": "ok",
            "action": action,
        }


class StubReflector:
    def __init__(self, reflection: dict | None = None) -> None:
        self.reflection = reflection or {
            "step_status": "failed",
            "decision": "safe_stop",
            "failure_reason": "stop",
            "correction_steps": [],
        }
        self.calls = 0

    def reflect(self, step: dict, result: dict) -> dict:
        self.calls += 1
        return deepcopy(self.reflection)


def make_scene(
    orientation: str = "normal",
    occupied_slots: list[dict] | None = None,
) -> dict:
    bin_layout = {
        "rows": 2,
        "columns": 2,
        "occupied_slots": occupied_slots or [],
    }
    return {
        "scene_revision": 1,
        "objects": [{
            "id": "cube-1",
            "class": "real_cube",
            "orientation": orientation,
        }],
        "bin_layout": deepcopy(bin_layout),
        "scene_info": {
            "bin_layout": bin_layout,
        },
    }


def sort_steps() -> list[dict]:
    return [{
        "step": "1",
        "action": "sort_object",
        "target": "cube-1",
        "params": {
            "object_id": "cube-1",
            "target_slot": {"row": 1, "col": 1},
        },
        "expected_outcome": "cube sorted",
    }]


def build_runtime(
    executor: ScriptedExecutor,
    reflector: StubReflector,
    *,
    steps: list[dict] | None = None,
    task_id: str = "task-control-graph",
    allowed_actions: set[str] | None = None,
) -> AgentRuntime:
    memory = ShortTermMemory()
    memory.start_task("sort cube-1", task_id=task_id)
    memory.store_task_sequence(deepcopy(steps or sort_steps()))
    actions = allowed_actions or {
        "sort_object",
        "reorient_object",
        "get_scene_snapshot",
        "get_scene_objects",
    }
    return AgentRuntime(
        memory=memory,
        executor=executor,
        reflector=reflector,
        policy=PolicyEngine(actions, max_consecutive_failures=3),
        max_iterations=10,
    )


def basic_goal(task_id: str = "task-control-graph") -> GoalSpec:
    return GoalSpec(
        task_id=task_id,
        instruction="sort cube-1",
        objective="sort cube-1",
        intent="sort",
    )


class AgentControlGraphRuntimeTests(unittest.TestCase):
    def test_executes_one_step_loop_and_records_action_journal(self) -> None:
        scene = make_scene()
        executor = ScriptedExecutor(scene)
        core = build_runtime(executor, StubReflector())
        runtime = AgentControlGraphRuntime(core, use_checkpointer=True)

        outcome = runtime.run(basic_goal(), scene)

        self.assertEqual(outcome.status, "success")
        self.assertEqual(outcome.iterations, 2)
        self.assertEqual(executor.actions, ["sort_object"])
        self.assertEqual(core.memory.current_step_index, 1)
        self.assertEqual(
            [item["phase"] for item in runtime.last_graph_metadata["action_journal"]],
            ["intent", "settled"],
        )
        snapshot = runtime.get_task_snapshot("task-control-graph")
        self.assertEqual(snapshot["phase"], "finished")

    def test_matches_direct_runtime_action_sequence(self) -> None:
        scene = make_scene()
        direct_executor = ScriptedExecutor(scene)
        direct = build_runtime(direct_executor, StubReflector())
        direct_outcome = direct.run(basic_goal(), scene)

        graph_executor = ScriptedExecutor(scene)
        graph_core = build_runtime(graph_executor, StubReflector())
        graph_runtime = AgentControlGraphRuntime(
            graph_core,
            use_checkpointer=False,
        )
        graph_outcome = graph_runtime.run(basic_goal(), scene)

        self.assertEqual(graph_outcome.status, direct_outcome.status)
        self.assertEqual(graph_executor.actions, direct_executor.actions)
        self.assertEqual(
            [item["decision_type"] for item in graph_outcome.trace],
            [item["decision_type"] for item in direct_outcome.trace],
        )

    def test_cycles_across_multiple_plan_steps(self) -> None:
        scene = {
            **make_scene(),
            "objects": [
                {"id": "cube-1", "class": "real_cube", "orientation": "normal"},
                {"id": "cube-2", "class": "real_cube", "orientation": "normal"},
            ],
        }
        steps = [
            {
                "step": "1",
                "action": "sort_object",
                "target": "cube-1",
                "params": {
                    "object_id": "cube-1",
                    "target_slot": {"row": 1, "col": 1},
                },
            },
            {
                "step": "2",
                "action": "sort_object",
                "target": "cube-2",
                "params": {
                    "object_id": "cube-2",
                    "target_slot": {"row": 1, "col": 2},
                },
            },
        ]
        executor = ScriptedExecutor(scene)
        core = build_runtime(executor, StubReflector(), steps=steps)
        runtime = AgentControlGraphRuntime(
            core,
            use_checkpointer=False,
        )

        outcome = runtime.run(basic_goal(), scene)

        self.assertEqual(outcome.status, "success")
        self.assertEqual(outcome.iterations, 3)
        self.assertEqual(executor.actions, ["sort_object", "sort_object"])
        self.assertEqual(core.memory.current_step_index, 2)

    def test_policy_rejection_stops_before_sort_command(self) -> None:
        scene = make_scene(occupied_slots=[{"row": 1, "col": 1}])
        executor = ScriptedExecutor(scene)
        core = build_runtime(executor, StubReflector())
        runtime = AgentControlGraphRuntime(
            core,
            use_checkpointer=False,
        )

        outcome = runtime.run(basic_goal(), scene)

        self.assertEqual(outcome.status, "stopped")
        self.assertEqual(executor.actions, ["get_scene_snapshot"])
        self.assertNotIn("sort_object", executor.actions)

    def test_semantic_critic_inserts_reorient_before_sort(self) -> None:
        scene = make_scene(orientation="tilted")
        executor = ScriptedExecutor(scene)
        core = build_runtime(executor, StubReflector())
        semantic = SemanticGoal(
            objective="sort upright",
            intent="sort",
            target_object="real_cube",
            target_object_ids=["cube-1"],
            success_criteria=["cube sorted upright"],
            require_upright=True,
        )
        goal = GoalSpec.from_semantic(
            "task-control-graph",
            "sort cube upright",
            semantic,
            {"intent": "sort"},
        )
        runtime = AgentControlGraphRuntime(
            core,
            use_checkpointer=False,
        )

        outcome = runtime.run(goal, scene)

        self.assertEqual(outcome.status, "success")
        self.assertEqual(
            executor.actions,
            ["reorient_object", "sort_object"],
        )

    def test_failure_reflection_inserts_observation_then_retries(self) -> None:
        scene = make_scene()

        def handler(action: str, step: dict, count: int):
            if action == "sort_object" and count == 1:
                return {
                    "success": False,
                    "message": "transient",
                    "failure_type": "grasp_failed",
                }
            return None

        executor = ScriptedExecutor(scene, handler=handler)
        reflector = StubReflector({
            "step_status": "failed",
            "decision": "reobserve",
            "failure_reason": "transient",
            "correction_steps": [{
                "step": "C1",
                "action": "get_scene_snapshot",
                "target": "当前场景",
                "params": {},
                "expected_outcome": "refresh scene",
            }],
        })
        core = build_runtime(executor, reflector)
        runtime = AgentControlGraphRuntime(
            core,
            use_checkpointer=False,
        )

        outcome = runtime.run(basic_goal(), scene)

        self.assertEqual(outcome.status, "success")
        self.assertEqual(
            executor.actions,
            ["sort_object", "get_scene_snapshot", "sort_object"],
        )
        self.assertEqual(reflector.calls, 1)

    def test_adapter_exception_is_not_executed_twice(self) -> None:
        scene = make_scene()

        def handler(action: str, step: dict, count: int):
            if action == "sort_object":
                raise RuntimeError("adapter failed")
            return None

        executor = ScriptedExecutor(scene, handler=handler)
        core = build_runtime(executor, StubReflector())
        runtime = AgentControlGraphRuntime(
            core,
            use_checkpointer=False,
        )

        outcome = runtime.run(basic_goal(), scene)

        self.assertEqual(outcome.status, "stopped")
        self.assertEqual(executor.calls_by_action["sort_object"], 1)

    def test_repeated_task_id_starts_a_fresh_graph_run(self) -> None:
        scene = make_scene()
        executor = ScriptedExecutor(scene)
        core = build_runtime(executor, StubReflector())
        runtime = AgentControlGraphRuntime(
            core,
            use_checkpointer=True,
        )

        first = runtime.run(basic_goal(), scene)
        core.memory.current_step_index = 0
        core.memory.task_sequence = sort_steps()
        second = runtime.run(basic_goal(), scene)

        self.assertEqual(first.status, "success")
        self.assertEqual(second.status, "success")
        self.assertEqual(
            [item["node"] for item in runtime.last_graph_metadata["graph_trace"]],
            [
                "prepare",
                "iteration_guard",
                "decide",
                "semantic_review",
                "condition_adapt",
                "policy_check",
                "action_journal",
                "execute_action",
                "verify_action",
                "handle_success",
                "iteration_guard",
                "finalize",
            ],
        )
        self.assertEqual(executor.actions, ["sort_object", "sort_object"])


if __name__ == "__main__":
    unittest.main()
