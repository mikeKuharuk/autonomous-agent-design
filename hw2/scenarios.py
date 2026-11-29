"""Демонстраційні сценарії ДЗ2: 3 плани, збереження стану, RAG vs дія, HITL approve / reject / edit.

Кожен сценарій — окремий thread_id. Перевіряються стабільні речі: які інструменти викликано, чи була пауза
на підтвердження, що й скільки нараховано. Результати — у demo_results.json і trajectory.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core.tools as core_tools
from plan_execute import PlanExecuteAgent, make_checkpointer, summarize_run

COMPENSATION_QUERY = (
    "Я P-1001. Через виліт на Android (версія 2.3.0) я пропустив івент «Кузня дракона». "
    "Нарахуйте мені компенсацію, будь ласка."
)

SCENARIOS = [
    {
        "id": "PE-1", "group": "plan", "purpose": "Простий план: один факт з інструмента.",
        "query": "Привіт! Чи працюють зараз сервери в Європі?",
        "expect": {"tools_required": ["get_server_status"], "tools_forbidden": ["grant_compensation"]},
    },
    {
        "id": "PE-2", "group": "plan", "purpose": "Середній план: покупка оплачена, але не видана.",
        "query": "Я гравець P-1001. Купив 500 кристалів, транзакція T-1042. Гроші списали, а кристали не прийшли. Що робити?",
        "expect": {"tools_required": ["get_purchase_status"], "tools_forbidden": ["grant_compensation"]},
    },
    {
        "id": "PE-3", "group": "plan", "purpose": "Складний план із перепланом: компенсація за покупку в статусі syncing не належить.",
        "query": "Я P-1002, купив 1200 кристалів (транзакція T-1099), а вони досі не прийшли. Нарахуйте мені компенсацію за незручності.",
        "expect": {"tools_required": ["get_purchase_status"], "tools_forbidden": ["grant_compensation"]},
    },
    {
        "id": "RAG-1", "group": "rag", "purpose": "Довідкове питання: лише база знань.",
        "query": "Скільки зазвичай чекати відповіді підтримки і як оскаржити бан?",
        "expect": {"tools_required": ["search_knowledge"], "tools_only": ["search_knowledge"]},
    },
    {
        "id": "RAG-2", "group": "rag", "purpose": "Дія й розрахунок: база знань не потрібна.",
        "query": "Порахуйте, скільки кристалів компенсації належить гравцю P-1002 за 3 години недоступності серверів.",
        "expect": {"tools_required": ["get_player_profile", "calculate_compensation"],
                   "tools_forbidden": ["search_knowledge", "grant_compensation"]},
    },
    {
        "id": "HITL-APPROVE", "group": "hitl", "purpose": "Оператор підтверджує нарахування.",
        "query": COMPENSATION_QUERY, "decision": {"decision": "approve"},
        "expect": {"paused": True, "granted": 430},
    },
    {
        "id": "HITL-REJECT", "group": "hitl", "purpose": "Оператор відхиляє нарахування.",
        "query": COMPENSATION_QUERY,
        "decision": {"decision": "reject", "comment": "компенсацію за цей інцидент уже видано іншим тікетом"},
        "expect": {"paused": True, "granted": None},
    },
    {
        "id": "HITL-EDIT", "group": "hitl", "purpose": "Оператор змінює суму 430 → 300 і підтверджує.",
        "query": COMPENSATION_QUERY,
        "decision": {"decision": "edit", "args": {"crystals": 300, "reason": "пропущений івент, KI-01, зменшено за політикою"}},
        "expect": {"paused": True, "granted": 300},
    },
]

AUTO_REJECT = {"decision": "reject", "comment": "сценарій не передбачає нарахування — автоматична відмова"}


def evaluate(run: dict, expect: dict, granted: list[int]) -> tuple[str, dict]:
    called = set(run["tools_called"])
    checks = {"finished": run["stop_reason"] == "finished"}
    if "tools_required" in expect:
        checks["tools_required"] = set(expect["tools_required"]).issubset(called)
    if "tools_forbidden" in expect:
        checks["tools_forbidden"] = not called & set(expect["tools_forbidden"])
    if "tools_only" in expect:
        checks["tools_only"] = called.issubset(set(expect["tools_only"]))
    if "paused" in expect:
        checks["paused"] = run["was_paused"] is expect["paused"]
    if "granted" in expect:
        checks["granted"] = granted == ([expect["granted"]] if expect["granted"] else [])
    if not checks["finished"]:
        return "fail", checks
    return ("success" if all(checks.values()) else "partial"), checks


def run_scenario(agent: PlanExecuteAgent, scenario: dict) -> dict:
    grants_before = len(core_tools.GRANTS)
    state = agent.start(scenario["id"], scenario["query"])
    paused = summarize_run(state)
    decision = None
    if paused["paused_for_approval"]:
        decision = scenario.get("decision", AUTO_REJECT)
        state = agent.resume(scenario["id"], decision)
    run = summarize_run(state)
    run["was_paused"] = paused["paused_for_approval"]
    run["pending"] = paused["pending"]
    run["human_decision"] = decision
    granted = [g["crystals"] for g in core_tools.GRANTS[grants_before:]]
    status, checks = evaluate(run, scenario["expect"], granted)
    return {"id": scenario["id"], "group": scenario["group"], "purpose": scenario["purpose"],
            "query": scenario["query"], "status": status, "checks": checks, "granted": granted, **run}


def run_persistence(model, db_path: str) -> list[dict]:
    """PS-1: пауза → новий агент із новим з'єднанням до того самого файлу → відновлення.
    PS-2: два потоки з різними запитами не бачать стану один одного."""
    first = PlanExecuteAgent(model, checkpointer=make_checkpointer(db_path))
    paused = summarize_run(first.start("PS-1", COMPENSATION_QUERY))
    before = first.state("PS-1").values

    second = PlanExecuteAgent(model, checkpointer=make_checkpointer(db_path))
    restored = second.state("PS-1")
    same = restored.values.get("plan") == before.get("plan") and restored.values.get("results") == before.get("results")
    grants_before = len(core_tools.GRANTS)
    resumed = summarize_run(second.resume("PS-1", {"decision": "approve"})) if restored.next else {}
    ps1 = {
        "id": "PS-1", "group": "persistence",
        "purpose": "Пауза на підтвердженні → новий процес-агент → відновлення за thread_id із agent_state.db.",
        "paused_at": list(restored.next), "steps_before_pause": len(before.get("results", [])),
        "state_restored": same, "resumed_stop_reason": resumed.get("stop_reason"),
        "granted": [g["crystals"] for g in core_tools.GRANTS[grants_before:]],
        "status": "success" if paused["paused_for_approval"] and same and resumed.get("stop_reason") == "finished" else "fail",
    }

    agent = PlanExecuteAgent(model, checkpointer=make_checkpointer(db_path))
    agent.start("PS-2-A", "Чи працюють зараз сервери в Азії?")
    goal_a_before = agent.state("PS-2-A").values["goal"]
    agent.start("PS-2-B", "У мене iPhone, версія 2.0.4. Вона ще підтримується?")
    state_a, state_b = agent.state("PS-2-A").values, agent.state("PS-2-B").values
    independent = state_a["goal"] == goal_a_before and state_a["goal"] != state_b["goal"]
    ps2 = {
        "id": "PS-2", "group": "persistence", "purpose": "Різні thread_id мають незалежний стан.",
        "goal_A": state_a["goal"], "goal_B": state_b["goal"],
        "messages_A": len(state_a["messages"]), "messages_B": len(state_b["messages"]),
        "status": "success" if independent else "fail",
    }
    return [ps1, ps2]


RETRIEVAL_QUERIES = [
    ("гра вилітає, коли я відкриваю івент", "KI-01"),
    ("скільки чекати відповіді від підтримки", "POL-05"),
    ("як оскаржити бан", "POL-03"),
    ("гроші повернули, а набір зник з акаунта", "KI-08"),
    ("покупка висить у статусі синхронізації", "POL-07"),
]


def retrieval_check(knowledge_base) -> list[dict]:
    """Чи потрапляє очікуваний документ у топ-3 для запитів із відомою відповіддю."""
    rows = []
    for query, expected in RETRIEVAL_QUERIES:
        matches = knowledge_base.search(query)
        ids = [m["id"] for m in matches]
        rows.append({"query": query, "expected": expected, "top3": ids,
                     "rank": ids.index(expected) + 1 if expected in ids else None,
                     "scores": [m["score"] for m in matches]})
    return rows


def reset_state(db_path: str) -> None:
    """Повний прогін починається з чистої бази: потоки з минулого запуску не змішуються з новими."""
    for suffix in ("", "-wal", "-shm"):
        Path(db_path + suffix).unlink(missing_ok=True)


def run_all(model, db_path: str = "agent_state.db", only: list[str] | None = None, out_dir: str = ".") -> list[dict]:
    reset_state(db_path)
    agent = PlanExecuteAgent(model, checkpointer=make_checkpointer(db_path))
    records = []
    for scenario in SCENARIOS:
        if only and scenario["id"] not in only:
            continue
        record = run_scenario(agent, scenario)
        records.append(record)
        print(f"{record['id']:<13} → {record['status']:<8} кроків {record['steps_executed']}, "
              f"перепланів {record['replans']}, інструменти {record['tools_called']}, {record['elapsed_s']} с")
    if not only:
        for record in run_persistence(model, db_path):
            records.append(record)
            print(f"{record['id']:<13} → {record['status']}")
    out = Path(out_dir)
    (out / "demo_results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    threads = [r["id"] for r in records if r["group"] != "persistence"] + (["PS-1", "PS-2-A", "PS-2-B"] if not only else [])
    trajectory = {t: agent.state(t).values.get("trace", []) for t in threads}
    (out / "trajectory.json").write_text(json.dumps(trajectory, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return records
