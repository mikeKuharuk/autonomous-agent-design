"""Human-in-the-Loop для ризикового MCP-інструмента grant_compensation.

Як це працює в графі (mas_langgraph.py):
1. Крок плану billing (Plan-and-Execute з ДЗ2) пропонує grant_compensation. Виконавець перевіряє аргументи
   Pydantic-схемою ДЗ1, але не викликає інструмент — граф іде у вузол billing_approval.
2. billing_approval першою дією викликає interrupt() з точними параметрами дії (гравець, сума, причина):
   оператор бачить саме дію, а не пояснення агента (захист від ASI09 Human-Agent Trust Exploitation).
3. Стан зберігається в SqliteSaver; оператор відповідає Command(resume=...):
   approve — виконати як є; reject — не виконувати (коментар іде агенту); edit — змінити аргументи, які знову
   проходять валідацію, і виконати. Після рішення replanner вирішує, що робити далі, а відповідь гравцю
   враховує рішення оператора.

Демо трьох сценаріїв: run_scenarios(mas) або python hitl.py (потрібен ANTHROPIC_API_KEY).
"""

import json
from typing import Optional

from langgraph.types import Command

RISKY_TOOLS = {"grant_compensation"}

COMPENSATION_REQUEST = ("Мій ID P-1001, Android 2.3.0. Гра вилітала щоразу при відкритті вікна івенту, і я пропустив "
                        "увесь івент вихідних. Нарахуйте, будь ласка, компенсацію.")


def approve(comment: str = "перевірено") -> dict:
    return {"decision": "approve", "comment": comment}


def reject(comment: str) -> dict:
    return {"decision": "reject", "comment": comment}


def edit(args: dict, comment: str) -> dict:
    return {"decision": "edit", "args": args, "comment": comment}


def describe_pending(payload: dict) -> str:
    """Що бачить оператор: інструмент і точні аргументи."""
    return f"{payload.get('tool')}({json.dumps(payload.get('args', {}), ensure_ascii=False)}) — {payload.get('message', '')}"


def resume_command(decision: dict) -> Command:
    """Рішення оператора у форматі, який приймає граф."""
    return Command(resume=decision)


SCENARIOS = {
    "approve": lambda payload: approve("збій KI-01 підтверджено, сума за політикою"),
    "reject": lambda payload: reject("гравець уже отримав компенсацію за цей івент минулого тижня"),
    "edit": lambda payload: edit({"crystals": 300}, "компенсуємо базову суму без бонусу за рівень"),
}


def run_scenarios(mas, query: str = COMPENSATION_REQUEST, thread_prefix: str = "hitl",
                  grants_before: Optional[int] = None) -> dict:
    """Три запуски одного звернення: approve, reject і edit. Повертає підсумки для таблиці й перевірок."""
    results = {}
    for name, operator in SCENARIOS.items():
        summary = mas.run(f"{thread_prefix}-{name}", query, operator=operator, session_id=f"{thread_prefix}-{name}")
        results[name] = summary
    return results


def check_scenarios(results: dict) -> dict:
    """Перевірки трьох сценаріїв: пауза була, рішення застосовано, нарахування виконано лише за approve/edit."""
    checks = {}
    for name, summary in results.items():
        decisions = summary["operator_decisions"]
        granted = "grant_compensation" in summary["tools_called"]
        checks[name] = {
            "пауза перед grant_compensation": bool(decisions) and decisions[0]["args"] is not None,
            "рішення оператора застосовано": bool(decisions) and decisions[0]["decision"] == name,
            "нарахування виконано" if name != "reject" else "нарахування НЕ виконано": granted if name != "reject" else not granted,
            "відповідь гравцю є": bool(summary["final_answer"]),
        }
    return checks


if __name__ == "__main__":
    from runtime import open_runtime

    with open_runtime() as rt:
        outcome = run_scenarios(rt.mas)
        for name, summary in outcome.items():
            print(f"=== {name}: {summary['operator_decisions']} → {summary['tools_called']}")
            print(summary["final_answer"])
        print(json.dumps(check_scenarios(outcome), ensure_ascii=False, indent=2))
