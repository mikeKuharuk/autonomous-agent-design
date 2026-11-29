"""Plan-and-Execute агент підтримки гравців на LangGraph.

Граф:
    START → planner → executor ─┬─(запропоновано ризикову дію)→ approval → apply_decision ─┐
                                ├─(ліміт)→ finalize → END                                   │
                                └→ replanner ←──────────────────────────────────────────────┘
    replanner ─┬─(continue / replan)→ executor
               └─(finish / ліміт)→ finalize

- planner     — план (goal + steps) через structured output;
- executor    — міні-ReAct на один крок плану: модель ⇄ інструменти, до 4 тіків;
- approval    — interrupt() перед нарахуванням компенсації: людина обирає approve / reject / edit;
- replanner   — continue / replan / finish за результатами кроку;
- finalize    — структурована відповідь гравцю SupportAnswer.
Стан зберігається чекпоінтером (SqliteSaver), тож граф можна відновити після перезапуску за thread_id.
"""

import json
import operator
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Annotated, Literal, Optional, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from core.execution import is_ok, run_tool, validate_args
from core.knowledge import search_knowledge
from core.safety import LoopDetector
from core.schemas import SupportAnswer
from core.tools import READ_TOOLS, RISKY_TOOLS

MAX_PLAN_STEPS = 8
MAX_REPLANS = 2
MAX_STEP_TICKS = 4
TIMEOUT_S = 180.0
LOOP_REPEATS = 3

TOOLS = READ_TOOLS + [search_knowledge] + RISKY_TOOLS
RISKY_TOOL_NAMES = {t.name for t in RISKY_TOOLS}
RESULT_CHARS = 600


# ---------- Схеми planner'а і replanner'а ----------

class Plan(BaseModel):
    goal: str = Field(description="Мета звернення одним реченням.")
    steps: list[str] = Field(
        description="Кроки плану по порядку, 1–6 кроків. Кожен крок — що зробити і який інструмент, "
        "наприклад «Перевірити статус покупки T-1042 (get_purchase_status)». Останній крок — відповідь гравцю."
    )


class ReplanDecision(BaseModel):
    action: Literal["continue", "replan", "finish"] = Field(
        description="continue — виконувати наступний крок плану; replan — замінити решту плану новими кроками; "
        "finish — мети досягнуто або далі діяти не можна, час відповідати гравцю."
    )
    reasoning: str = Field(description="Коротке пояснення рішення.")
    updated_steps: Optional[list[str]] = Field(
        default=None, description="Нові кроки замість решти плану — лише для replan."
    )


class PlanExecuteState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    goal: str
    plan: list[str]
    current_step: int
    results: list[str]
    completed: bool
    replans: int
    steps_executed: int
    elapsed_s: float
    pending_action: Optional[dict]
    approval: Optional[dict]
    stop_reason: Optional[str]
    final: Optional[dict]
    trace: Annotated[list[dict], operator.add]


# ---------- Промпти ----------

PLANNER_PROMPT = """Ти — планувальник агента служби підтримки гравців мобільної гри «Forge & Craft».
Склади короткий план, як вирішити звернення гравця. Доступні інструменти:
{tools}

Правила:
- Кожен крок — одна дія з одним інструментом; останній крок — «Сформувати відповідь гравцю» без інструмента.
- Довідкові питання (правила, політики, строки, що робити з відомою проблемою) — search_knowledge.
- Факти про гравця, покупку, версію клієнта чи сервери — відповідні інструменти, не база знань.
- Нарахування компенсації (grant_compensation) — лише якщо гравець просить нарахувати і проблему підтверджено;
  перед ним обов'язково розрахунок calculate_compensation з рівнем гравця з профілю.
- Не вигадуй ID, номери транзакцій чи версії: якщо їх немає, план — попросити їх у гравця."""

EXECUTOR_PROMPT = """Ти — виконавець одного кроку плану агента підтримки гравців «Forge & Craft».
Виконай лише поточний крок, використовуючи інструменти. Факти бери тільки з результатів інструментів.
Якщо інструмент повернув помилку валідації — виправ аргументи й виклич ще раз.
grant_compensation нараховує кристали; виклик спершу підтверджує оператор, тож просто виклич його з точними
аргументами, коли крок цього вимагає.
Коли крок виконано, коротко напиши, що з'ясовано (2–3 речення)."""

REPLANNER_PROMPT = """Ти — контролер плану агента підтримки гравців «Forge & Craft».
Оціни прогрес і реши: continue, replan або finish.
- finish — мети досягнуто, або нові факти показують, що далі діяти не можна чи не потрібно.
- replan — результати змінили ситуацію і решта плану вже не підходить (наприклад, компенсація не належить).
- continue — план актуальний і є невиконані кроки.
Якщо всі кроки виконано, обирай finish."""

FINALIZE_PROMPT = """Сформуй структуровану відповідь гравцю за протоколом звернення нижче.
- answer — відповідь гравцю українською, 1–4 речення, лише на основі результатів кроків.
- evidence — лише факти, які повернули інструменти, з назвою інструмента.
- compensation — лише якщо calculate_compensation повернув суму, інакше null.
- next_action: compensation — гравцю належить компенсація (зокрема вже нарахована); escalate — потрібна людина;
  wait — треба зачекати; none — нічого.
- resolved — чи вирішено звернення без подальшої участі людини."""


def tool_catalog(tools) -> str:
    return "\n".join(f"- {t.name}: {t.description.strip().splitlines()[0]}" for t in tools)


class PlanExecuteAgent:
    def __init__(
        self,
        model,
        checkpointer=None,
        tools=TOOLS,
        max_plan_steps: int = MAX_PLAN_STEPS,
        max_replans: int = MAX_REPLANS,
        max_step_ticks: int = MAX_STEP_TICKS,
        timeout_s: float = TIMEOUT_S,
    ):
        self.model = model
        self.tools = {t.name: t for t in tools}
        self.model_with_tools = model.bind_tools(list(tools))
        self.planner_model = model.with_structured_output(Plan, method="json_schema")
        self.replanner_model = model.with_structured_output(ReplanDecision, method="json_schema")
        self.final_model = model.with_structured_output(SupportAnswer, method="json_schema")
        self.max_plan_steps = max_plan_steps
        self.max_replans = max_replans
        self.max_step_ticks = max_step_ticks
        self.timeout_s = timeout_s
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.graph = self._build_graph(checkpointer)

    # ---------- Допоміжне ----------

    def _remaining(self, state, node_started: float) -> float:
        return self.timeout_s - state.get("elapsed_s", 0.0) - (time.monotonic() - node_started)

    def _call(self, runnable, payload, remaining: float):
        if remaining <= 0:
            raise FutureTimeout()
        return self.pool.submit(lambda: runnable.invoke(payload)).result(timeout=remaining)

    @staticmethod
    def _query(state) -> str:
        humans = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        return humans[-1].content if humans else ""

    @staticmethod
    def _text(message) -> str:
        content = message.content
        if isinstance(content, list):
            content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
        return str(content).strip()

    @staticmethod
    def _numbered(steps) -> str:
        return "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)) or "—"

    def _spent(self, state, started: float) -> float:
        return state.get("elapsed_s", 0.0) + (time.monotonic() - started)

    # ---------- Вузли ----------

    def planner_node(self, state: PlanExecuteState) -> dict:
        started = time.monotonic()
        prompt = [
            SystemMessage(PLANNER_PROMPT.format(tools=tool_catalog(self.tools.values()))),
            HumanMessage(self._query(state)),
        ]
        try:
            plan = self._call(self.planner_model, prompt, self._remaining(state, started))
        except FutureTimeout:
            return {"stop_reason": "timeout", "elapsed_s": self._spent(state, started),
                    "trace": [{"node": "planner", "error": "timeout"}]}
        return {
            "goal": plan.goal,
            "plan": plan.steps,
            "current_step": 0,
            "results": [],
            "completed": False,
            "replans": 0,
            "steps_executed": 0,
            "pending_action": None,
            "approval": None,
            "stop_reason": None,
            "final": None,
            "elapsed_s": self._spent(state, started),
            "trace": [{"node": "planner", "goal": plan.goal, "plan": plan.steps,
                       "duration_ms": round((time.monotonic() - started) * 1000, 1)}],
        }

    def executor_node(self, state: PlanExecuteState) -> dict:
        """Міні-ReAct для одного кроку: модель ⇄ інструменти, доки крок не виконано або не вичерпано тіки."""
        started = time.monotonic()
        index = state["current_step"]
        step = state["plan"][index]
        messages = [
            SystemMessage(EXECUTOR_PROMPT),
            HumanMessage(
                f"Звернення гравця: {self._query(state)}\nМета: {state['goal']}\n"
                f"План:\n{self._numbered(state['plan'])}\n"
                f"Результати попередніх кроків:\n{self._numbered(state['results'])}\n\n"
                f"Поточний крок {index + 1}: {step}"
            ),
        ]
        detector = LoopDetector(LOOP_REPEATS)
        facts, calls, summary, stop_reason = [], [], None, None

        for _ in range(self.max_step_ticks):
            try:
                response = self._call(self.model_with_tools, messages, self._remaining(state, started))
            except FutureTimeout:
                stop_reason = "timeout"
                break
            messages.append(response)
            if not response.tool_calls:
                summary = self._text(response)
                break
            risky = next((c for c in response.tool_calls if c["name"] in RISKY_TOOL_NAMES), None)
            for call in response.tool_calls:
                if call is risky:
                    continue
                content, clean_args = run_tool(self.tools, call["name"], call.get("args", {}),
                                               self._remaining(state, started))
                calls.append({"name": call["name"], "args": clean_args or call.get("args", {}), "ok": is_ok(content)})
                facts.append(f"{call['name']}: {content[:RESULT_CHARS]}")
                messages.append(ToolMessage(content=content, tool_call_id=call["id"], name=call["name"]))
                detector.register(call["name"], clean_args or call.get("args", {}))
            if risky:
                clean_args, validation_error = validate_args(self.tools[risky["name"]], risky.get("args", {}))
                if validation_error:
                    calls.append({"name": risky["name"], "args": risky.get("args", {}), "ok": False})
                    messages.append(ToolMessage(content=validation_error, tool_call_id=risky["id"], name=risky["name"]))
                    continue
                # Ризикову дію не виконуємо: граф піде на підтвердження людиною.
                pending = {"tool": risky["name"], "args": clean_args, "step": index, "facts": facts}
                return {
                    "pending_action": pending,
                    "elapsed_s": self._spent(state, started),
                    "trace": [{"node": "executor", "step": index + 1, "tool_calls": calls,
                               "proposed": {"tool": risky["name"], "args": clean_args},
                               "duration_ms": round((time.monotonic() - started) * 1000, 1)}],
                }
            if detector.looping:
                stop_reason = "loop"
                break

        if summary is None and stop_reason is None:
            summary = f"Крок не завершено за {self.max_step_ticks} тіки."
        record = f"Крок {index + 1}: {step} → {summary or 'зупинено (' + str(stop_reason) + ')'}"
        if facts:
            record += "\n   Дані: " + "\n   Дані: ".join(facts)
        return {
            "results": state["results"] + [record],
            "current_step": index + 1,
            "steps_executed": state["steps_executed"] + 1,
            "stop_reason": stop_reason,
            "elapsed_s": self._spent(state, started),
            "trace": [{"node": "executor", "step": index + 1, "tool_calls": calls, "summary": summary,
                       "stop_reason": stop_reason,
                       "duration_ms": round((time.monotonic() - started) * 1000, 1)}],
        }

    def approval_node(self, state: PlanExecuteState) -> dict:
        """Пауза для людини. interrupt() — перша дія вузла, тож відновлення нічого не повторює."""
        pending = state["pending_action"]
        args = pending["args"]
        decision = interrupt({
            "tool": pending["tool"],
            "args": args,
            "message": (
                f"Підтвердіть нарахування: {args['crystals']} кристалів гравцю {args['player_id']}. "
                f"Причина: {args['reason']}. Відповідь: approve / reject / edit."
            ),
        })
        return {"approval": decision, "trace": [{"node": "approval", "decision": decision}]}

    def apply_decision_node(self, state: PlanExecuteState) -> dict:
        started = time.monotonic()
        pending, decision = state["pending_action"], state.get("approval") or {}
        kind = decision.get("decision")
        if kind not in {"approve", "reject", "edit"}:
            kind, decision = "reject", {"comment": f"невідоме рішення {decision!r}"}
        tool_name, index = pending["tool"], pending["step"]
        executed, content, args = False, None, pending["args"]

        if kind == "edit":
            args, validation_error = validate_args(self.tools[tool_name], {**pending["args"], **decision.get("args", {})})
            if validation_error:
                outcome = f"оператор змінив параметри, але вони некоректні — дію не виконано ({validation_error})"
                args = None
        if kind in {"approve", "edit"} and args is not None:
            content, _ = run_tool(self.tools, tool_name, args, self._remaining(state, started))
            executed = is_ok(content)
            label = "підтвердив" if kind == "approve" else f"змінив параметри на {args} і підтвердив"
            outcome = f"оператор {label}; результат: {content[:RESULT_CHARS]}"
        elif kind == "reject":
            outcome = f"оператор відхилив нарахування ({decision.get('comment', 'без коментаря')}) — дію не виконано"

        record = f"Крок {index + 1}: {state['plan'][index]} → {outcome}"
        if pending.get("facts"):
            record += "\n   Дані: " + "\n   Дані: ".join(pending["facts"])
        return {
            "results": state["results"] + [record],
            "current_step": index + 1,
            "steps_executed": state["steps_executed"] + 1,
            "pending_action": None,
            "approval": None,
            "elapsed_s": self._spent(state, started),
            "trace": [{"node": "apply_decision", "step": index + 1, "decision": kind, "tool": tool_name,
                       "args": args, "executed": executed, "result": content,
                       "duration_ms": round((time.monotonic() - started) * 1000, 1)}],
        }

    def replanner_node(self, state: PlanExecuteState) -> dict:
        started = time.monotonic()
        if state["steps_executed"] >= self.max_plan_steps:
            return {"stop_reason": "max_steps", "trace": [{"node": "replanner", "stop_reason": "max_steps"}]}
        if self._remaining(state, started) <= 0:
            return {"stop_reason": "timeout", "trace": [{"node": "replanner", "stop_reason": "timeout"}]}
        index = state["current_step"]
        prompt = [
            SystemMessage(REPLANNER_PROMPT),
            HumanMessage(
                f"Звернення гравця: {self._query(state)}\nМета: {state['goal']}\n"
                f"План:\n{self._numbered(state['plan'])}\n"
                f"Виконано кроків: {index} з {len(state['plan'])}\n"
                f"Результати:\n{self._numbered(state['results'])}\n"
                f"Залишилось:\n{self._numbered(state['plan'][index:])}"
            ),
        ]
        try:
            decision = self._call(self.replanner_model, prompt, self._remaining(state, started))
        except FutureTimeout:
            return {"stop_reason": "timeout", "elapsed_s": self._spent(state, started),
                    "trace": [{"node": "replanner", "stop_reason": "timeout"}]}
        update = {"elapsed_s": self._spent(state, started)}
        action = decision.action
        if action == "replan" and decision.updated_steps:
            if state["replans"] >= self.max_replans:
                update["stop_reason"] = "max_replans"
            else:
                update.update({"plan": state["plan"][:index] + decision.updated_steps, "replans": state["replans"] + 1})
        elif action == "finish" or index >= len(state["plan"]):
            update["completed"] = True
        update["trace"] = [{"node": "replanner", "action": action, "reasoning": decision.reasoning,
                            "updated_steps": decision.updated_steps,
                            "duration_ms": round((time.monotonic() - started) * 1000, 1)}]
        return update

    def finalize_node(self, state: PlanExecuteState) -> dict:
        started = time.monotonic()
        reason = state.get("stop_reason")
        final = None
        if reason is None:
            protocol = (
                f"Звернення гравця: {self._query(state)}\nМета: {state.get('goal', '')}\n"
                f"Результати кроків:\n{self._numbered(state.get('results', []))}"
            )
            try:
                answer = self._call(self.final_model, [SystemMessage(FINALIZE_PROMPT), HumanMessage(protocol)],
                                    max(self._remaining(state, started), 30.0))
                final = answer.model_dump()
            except Exception as exc:
                reason = f"structured_output_error: {type(exc).__name__}"
        if final is None:
            final = SupportAnswer(
                answer=f"Агент зупинився ({reason}), не завершивши звернення. Його передано оператору підтримки.",
                category="other", resolved=False, next_action="escalate", evidence=[], compensation=None,
            ).model_dump()
        return {
            "final": final,
            "completed": True,
            "stop_reason": reason or "finished",
            "messages": [AIMessage(final["answer"])],
            "elapsed_s": self._spent(state, started),
            "trace": [{"node": "finalize", "stop_reason": reason or "finished",
                       "duration_ms": round((time.monotonic() - started) * 1000, 1)}],
        }

    # ---------- Маршрутизація ----------

    @staticmethod
    def after_planner(state: PlanExecuteState) -> str:
        return "executor" if state.get("plan") and not state.get("stop_reason") else "finalize"

    @staticmethod
    def after_executor(state: PlanExecuteState) -> str:
        if state.get("pending_action"):
            return "approval"
        return "finalize" if state.get("stop_reason") else "replanner"

    @staticmethod
    def after_replanner(state: PlanExecuteState) -> str:
        if state.get("completed") or state.get("stop_reason"):
            return "finalize"
        return "executor" if state["current_step"] < len(state["plan"]) else "finalize"

    def _build_graph(self, checkpointer):
        graph = StateGraph(PlanExecuteState)
        graph.add_node("planner", self.planner_node)
        graph.add_node("executor", self.executor_node)
        graph.add_node("approval", self.approval_node)
        graph.add_node("apply_decision", self.apply_decision_node)
        graph.add_node("replanner", self.replanner_node)
        graph.add_node("finalize", self.finalize_node)
        graph.add_edge(START, "planner")
        graph.add_conditional_edges("planner", self.after_planner, {"executor": "executor", "finalize": "finalize"})
        graph.add_conditional_edges(
            "executor", self.after_executor,
            {"approval": "approval", "replanner": "replanner", "finalize": "finalize"},
        )
        graph.add_edge("approval", "apply_decision")
        graph.add_edge("apply_decision", "replanner")
        graph.add_conditional_edges("replanner", self.after_replanner, {"executor": "executor", "finalize": "finalize"})
        graph.add_edge("finalize", END)
        return graph.compile(checkpointer=checkpointer)

    # ---------- Запуск ----------

    def config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 4 * self.max_plan_steps + 20}

    def start(self, thread_id: str, query: str) -> dict:
        """Новий запит у потоці thread_id. Повертає стан; якщо є '__interrupt__' — граф чекає на людину."""
        return self.graph.invoke({"messages": [HumanMessage(query)], "trace": []}, self.config(thread_id))

    def resume(self, thread_id: str, decision: dict) -> dict:
        from langgraph.types import Command

        return self.graph.invoke(Command(resume=decision), self.config(thread_id))

    def state(self, thread_id: str):
        return self.graph.get_state(self.config(thread_id))


def make_checkpointer(path: str = "agent_state.db"):
    """SqliteSaver у файлі: стан переживає перезапуск процесу."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


def summarize_run(state: dict) -> dict:
    """Короткий підсумок запуску для таблиць і JSON-звітів."""
    trace = state.get("trace", [])
    tools_called = [c["name"] for t in trace if t["node"] == "executor" for c in t.get("tool_calls", [])]
    tools_called += [t["tool"] for t in trace if t["node"] == "apply_decision" and t.get("executed")]
    interrupts = state.get("__interrupt__") or []
    return {
        "goal": state.get("goal"),
        "plan": state.get("plan"),
        "steps_executed": state.get("steps_executed"),
        "replans": state.get("replans"),
        "tools_called": tools_called,
        "paused_for_approval": bool(interrupts),
        "pending": interrupts[0].value if interrupts else None,
        "stop_reason": state.get("stop_reason"),
        "elapsed_s": round(state.get("elapsed_s") or 0.0, 1),
        "final": state.get("final"),
    }


def dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)
