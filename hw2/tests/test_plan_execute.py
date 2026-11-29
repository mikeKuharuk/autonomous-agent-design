"""Тести графа Plan-and-Execute на сценарній моделі: план, крок-ReAct, переплан, HITL, збереження стану, ліміти."""

import itertools
import json

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

import core.tools as core_tools
from core.schemas import SupportAnswer
from plan_execute import Plan, PlanExecuteAgent, ReplanDecision, make_checkpointer, summarize_run

_ids = itertools.count(1)


def call(name: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{next(_ids)}"}])


def text(content: str) -> AIMessage:
    return AIMessage(content=content)


FINAL = SupportAnswer(
    answer="Готово.", category="technical", resolved=True, next_action="compensation",
    evidence=[], compensation=430,
)


class ScriptedModel:
    """Відповіді по черзі: tool-виклики для executor'а та об'єкти для structured output за назвою схеми."""

    def __init__(self, steps, plans=(), decisions=(), finals=None):
        self.steps = list(steps)
        self.queues = {"Plan": list(plans), "ReplanDecision": list(decisions), "SupportAnswer": list(finals or [FINAL])}

    def bind_tools(self, _tools):
        model = self

        class Bound:
            def invoke(self, _messages):
                return model.steps.pop(0)

        return Bound()

    def with_structured_output(self, schema, method=None):
        queue = self.queues[schema.__name__]

        class Structured:
            def invoke(self, _messages):
                return queue.pop(0) if len(queue) > 1 else queue[0]

        return Structured()


COMPENSATION_PLAN = Plan(goal="Компенсація за пропущений івент", steps=[
    "Отримати профіль P-1001 (get_player_profile)",
    "Розрахувати компенсацію (calculate_compensation)",
    "Нарахувати компенсацію (grant_compensation)",
    "Сформувати відповідь гравцю",
])


def compensation_model(final_steps=None):
    return ScriptedModel(
        steps=[
            call("get_player_profile", player_id="P-1001"), text("Рівень 42."),
            call("calculate_compensation", issue_type="missed_event", player_level=42), text("430 кристалів."),
            call("grant_compensation", player_id="P-1001", crystals=430, reason="пропущений івент через KI-01"),
            *(final_steps or [text("Відповідь сформовано.")]),
        ],
        plans=[COMPENSATION_PLAN],
        decisions=[ReplanDecision(action="continue", reasoning="ок")] * 3
        + [ReplanDecision(action="finish", reasoning="готово")],
    )


@pytest.fixture(autouse=True)
def clean_grants():
    core_tools.GRANTS.clear()
    yield
    core_tools.GRANTS.clear()


def test_plan_steps_and_tools():
    model = ScriptedModel(
        steps=[call("get_server_status", region="eu"), text("Сервери працюють.")],
        plans=[Plan(goal="Стан серверів", steps=["Перевірити сервери EU (get_server_status)"])],
        decisions=[ReplanDecision(action="finish", reasoning="відповідь є")],
    )
    agent = PlanExecuteAgent(model, checkpointer=InMemorySaver())
    state = agent.start("t1", "Чи працюють сервери?")
    run = summarize_run(state)
    assert run["tools_called"] == ["get_server_status"]
    assert run["steps_executed"] == 1
    assert state["final"]["answer"] == "Готово."
    nodes = [t["node"] for t in state["trace"]]
    assert nodes == ["planner", "executor", "replanner", "finalize"]


def test_step_fixes_validation_error_within_step():
    model = ScriptedModel(
        steps=[call("check_client", platform="android", app_version="latest"),
               call("check_client", platform="android", app_version="2.3.0"), text("Є відомий краш.")],
        plans=[Plan(goal="Краш", steps=["Перевірити клієнт (check_client)"])],
        decisions=[ReplanDecision(action="finish", reasoning="ок")],
    )
    agent = PlanExecuteAgent(model, checkpointer=InMemorySaver())
    state = agent.start("t2", "Вилітає гра")
    executor = [t for t in state["trace"] if t["node"] == "executor"][0]
    assert [c["ok"] for c in executor["tool_calls"]] == [False, True]


def test_replan_replaces_remaining_steps():
    model = ScriptedModel(
        steps=[call("get_purchase_status", player_id="P-1002", transaction_id="T-1099"), text("syncing"),
               call("search_knowledge", query="покупка syncing"), text("Чекати до 2 годин.")],
        plans=[Plan(goal="Компенсація", steps=["Статус покупки (get_purchase_status)", "Нарахувати (grant_compensation)"])],
        decisions=[
            ReplanDecision(action="replan", reasoning="syncing — компенсація не належить",
                           updated_steps=["Знайти політику для syncing (search_knowledge)"]),
            ReplanDecision(action="finish", reasoning="ок"),
        ],
    )
    agent = PlanExecuteAgent(model, checkpointer=InMemorySaver())
    state = agent.start("t3", "Нарахуйте компенсацію за T-1099")
    assert state["replans"] == 1
    assert state["plan"][1].startswith("Знайти політику")
    assert "grant_compensation" not in summarize_run(state)["tools_called"]


@pytest.mark.parametrize(
    "decision, granted",
    [
        ({"decision": "approve"}, 430),
        ({"decision": "edit", "args": {"crystals": 300}}, 300),
        ({"decision": "reject", "comment": "вже компенсовано"}, None),
    ],
)
def test_hitl_decisions(decision, granted):
    agent = PlanExecuteAgent(compensation_model(), checkpointer=InMemorySaver())
    paused = agent.start("hitl", "Нарахуйте компенсацію")
    run = summarize_run(paused)
    assert run["paused_for_approval"] and run["pending"]["args"]["crystals"] == 430
    assert core_tools.GRANTS == []  # до рішення людини нічого не нараховано
    state = agent.resume("hitl", decision)
    assert [g["crystals"] for g in core_tools.GRANTS] == ([granted] if granted else [])
    applied = [t for t in state["trace"] if t["node"] == "apply_decision"][0]
    assert applied["executed"] is (granted is not None)
    assert state["completed"]


def test_invalid_edit_is_not_executed():
    agent = PlanExecuteAgent(compensation_model(), checkpointer=InMemorySaver())
    agent.start("bad-edit", "Нарахуйте компенсацію")
    state = agent.resume("bad-edit", {"decision": "edit", "args": {"crystals": 99999}})
    assert core_tools.GRANTS == []
    assert "некоректні" in [r for r in state["results"] if "оператор" in r][0]


def test_state_survives_new_process_and_threads_are_independent(tmp_path):
    db = str(tmp_path / "agent_state.db")
    first = PlanExecuteAgent(compensation_model(), checkpointer=make_checkpointer(db))
    first.start("A", "Нарахуйте компенсацію")
    before = first.state("A").values

    # «Перезапуск»: новий агент, нове з'єднання до того самого файлу.
    second = PlanExecuteAgent(ScriptedModel(steps=[text("Відповідь сформовано.")],
                                            decisions=[ReplanDecision(action="finish", reasoning="ок")]),
                              checkpointer=make_checkpointer(db))
    restored = second.state("A")
    assert restored.next == ("approval",)
    assert restored.values["plan"] == before["plan"] and restored.values["results"] == before["results"]
    assert second.state("B").values == {}  # інший потік не бачить стану A

    state = second.resume("A", {"decision": "approve"})
    assert state["completed"] and core_tools.GRANTS[0]["crystals"] == 430


def test_max_plan_steps_stops():
    model = ScriptedModel(
        steps=[call("get_server_status", region=r) if i % 2 == 0 else text("ok")
               for i, r in enumerate(["eu", "", "na", "", "asia", ""])],
        plans=[Plan(goal="Усі регіони", steps=[f"Регіон {r}" for r in ["eu", "na", "asia", "latam"]])],
        decisions=[ReplanDecision(action="continue", reasoning="далі")],
    )
    agent = PlanExecuteAgent(model, checkpointer=InMemorySaver(), max_plan_steps=2)
    state = agent.start("limit", "Перевір усі регіони")
    assert state["stop_reason"] == "max_steps"
    assert state["final"]["next_action"] == "escalate"


def test_loop_inside_step_stops_run():
    model = ScriptedModel(
        steps=[call("get_purchase_status", player_id="P-1002", transaction_id="T-1099") for _ in range(4)],
        plans=[Plan(goal="Чекати покупку", steps=["Перевіряти статус (get_purchase_status)"])],
    )
    agent = PlanExecuteAgent(model, checkpointer=InMemorySaver())
    state = agent.start("loop", "Перевіряй, доки не прийде")
    assert state["stop_reason"] == "loop"


def test_trace_is_json_serializable():
    agent = PlanExecuteAgent(compensation_model(), checkpointer=InMemorySaver())
    agent.start("json", "Нарахуйте компенсацію")
    state = agent.resume("json", {"decision": "approve"})
    json.dumps(state["trace"], ensure_ascii=False, default=str)
