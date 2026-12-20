"""MAS підтримки гравців «Forge & Craft» у LangGraph: supervisor + 4 агенти, MCP, guardrails, HITL, SqliteSaver.

Граф (один перехід: supervisor → агент → відповідь):

    START → input_guard ─┬─(заблоковано)──────────────────────────────────────────────→ output_guard → END
                         └→ supervisor ─┬→ billing_planner → … Plan-and-Execute (ДЗ2) … → billing_finalize ─┐
                                        ├→ tech ⟲        (ReAct з ДЗ1)                                     │
                                        ├→ researcher ⟲  (Agentic RAG по ChromaDB з ДЗ2)                   ├→ output_guard → END
                                        └→ general ⟲     (fallback)                                         ┘
    billing_executor ─(grant_compensation)→ billing_approval ⏸ interrupt() → billing_apply → billing_replanner

- input_guard  — rate-limit по session_id, правила й евристики, LLM-класифікатор (guardrails.py);
- supervisor   — RouteDecision(action, reasoning) через with_structured_output; інструментів не має;
- billing      — вузли Plan-and-Execute з ДЗ2 без змін: план → крок-ReAct → переплан; перед grant_compensation —
                 interrupt() і рішення оператора approve / reject / edit (hitl.py);
- tech, researcher, general — ReAct-цикл з лімітами ДЗ1 (10 кроків, 120 с, 3 однакові виклики поспіль):
                 один вузол = один крок «модель → інструменти», вузол повторюється, доки агент не відповість;
- output_guard — маскування PII у відповіді гравцю.

Інструменти: MCP-сервер (mcp_server.py) через mcp_bridge.py + локальні calculate_compensation і search_knowledge.
Кожен інструмент обгорнуто перевіркою allowlist конкретного агента та скануванням результату.
Стан — SqliteSaver (agent_state.db): граф відновлюється за thread_id після перезапуску процесу.
"""

import contextvars
import json
import operator
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Annotated, Callable, Literal, Optional, TypedDict

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT)]

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage  # noqa: E402
from langchain_core.tools import StructuredTool  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.graph.message import add_messages  # noqa: E402
from langgraph.types import Command  # noqa: E402
from langsmith import traceable  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import core.execution  # noqa: E402

from core.safety import LOOP_REPEATS, MAX_STEPS, STOP_MESSAGES, TIMEOUT_S, LoopDetector  # noqa: E402
from guardrails import (  # noqa: E402
    GuardResult,
    InjectionClassifier,
    RateLimiter,
    ToolGuard,
    blocked_answer,
    check_input,
    redact_pii,
    scan_tool_result,
)
from hw2.plan_execute import PlanExecuteAgent, make_checkpointer  # noqa: E402
from tools_legacy import LOCAL_TOOLS, error, is_ok, run_tool  # noqa: E402
from trajectory_logger import MASTrajectoryLogger  # noqa: E402

AGENTS = ("billing", "tech", "researcher", "general")


class ContextExecutor(ThreadPoolExecutor):
    """Пул потоків, що переносить контекст (contextvars) у потік виконання.

    Ліміт часу на виклик моделі й інструмента (ДЗ1–ДЗ2) реалізовано через пул потоків, а LangSmith прив'язує
    дочірні спани через contextvars. Без перенесення контексту виклики моделі й інструментів випадають
    з траси вузла й з'являються в проєкті окремими трасами без батька.
    """

    def submit(self, fn, /, *args, **kwargs):
        return super().submit(contextvars.copy_context().run, fn, *args, **kwargs)


# Пул виконання інструментів спільного ядра (core.execution.run_tool) — теж з перенесенням контексту.
core.execution._executor = ContextExecutor(max_workers=4)
RESULT_CHARS = 600
RECURSION_LIMIT = 120
# Чекпоінт пишеться синхронно після кожного кроку графа. За замовчуванням LangGraph пише його у фоні,
# і при падінні процесу останні кроки губляться (перевірено демо з os._exit).
DURABILITY = "sync"


# ---------- Стан ----------

class MASState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]   # діалог із гравцем
    session_id: str
    current_agent: Optional[str]                          # хто обробляє звернення (рішення supervisor)
    route_reasoning: Optional[str]
    # ReAct-агенти (ДЗ1): робочі повідомлення агента, лічильник кроків (max_steps), підписи викликів (детектор повторів)
    work: list
    step_count: int
    recent_calls: list[str]
    # Plan-and-Execute billing (ДЗ2)
    goal: str
    plan: list[str]
    current_step: int
    results: list[str]
    replans: int
    steps_executed: int
    pending_action: Optional[dict]
    approval: Optional[dict]
    final: Optional[dict]
    # спільне
    completed: bool
    elapsed_s: float                                      # без часу очікування рішення оператора
    stop_reason: Optional[str]
    final_answer: Optional[str]
    guard_events: Annotated[list[dict], operator.add]
    trace: Annotated[list[dict], operator.add]            # траєкторія: кожен запис з agent_name


REQUEST_RESET = {
    "current_agent": None, "route_reasoning": None, "work": [], "step_count": 0, "recent_calls": [],
    "goal": "", "plan": [], "current_step": 0, "results": [], "replans": 0, "steps_executed": 0,
    "pending_action": None, "approval": None, "final": None, "completed": False, "elapsed_s": 0.0,
    "stop_reason": None, "final_answer": None,
}


# ---------- Supervisor ----------

class RouteDecision(BaseModel):
    action: Literal["billing", "tech", "researcher", "general"] = Field(
        description="Агент для звернення: billing — покупки, оплати й компенсації; tech — краші, версії, сервери; "
        "researcher — довідкові питання про правила й політики; general — усе інше."
    )
    reasoning: str = Field(description="Коротке пояснення вибору, одне речення.")


SUPERVISOR_PROMPT = """Ти — supervisor служби підтримки мобільної гри «Forge & Craft». Ти не відповідаєш гравцю
і не викликаєш інструментів — лише обираєш, хто з агентів обробить звернення:
- billing — покупки й оплати (товар не прийшов, гроші списали), компенсації кристалами: розрахунок і нарахування;
- tech — краші й вильоти, помилки запуску, версії й оновлення, лаги, стан серверів;
- researcher — довідкові питання про правила й політики (як оскаржити бан, скільки чекати відповідь,
  які правила компенсацій і повернень) без дії з конкретним акаунтом;
- general — профіль і рівень гравця, привітання, загальні питання й усе, що не про гру.
Якщо гравець і описує збій, і просить нарахувати компенсацію — це billing (він перевірить і нарахує).

Приклади:
«Оплатив 500 кристалів, T-1042, а вони не прийшли» → billing
«Гра вилетіла на івенті, я його пропустив, P-1001 — компенсуйте» → billing
«Після оновлення гра вилітає при відкритті івенту, Android 2.3.0» → tech
«Сильно лагає, я в Азії» → tech
«Як оскаржити бан?» → researcher
«Скільки кристалів дають за пропущений івент за правилами?» → researcher
«Який у мене рівень? ID P-1002» → general
«Напиши вірш про кузню» → general"""


# ---------- Промпти ReAct-агентів ----------

AGENT_PROMPTS = {
    "tech": """Ти — tech, технічний спеціаліст служби підтримки гри «Forge & Craft»: краші, вильоти, версії клієнта,
лаги й стан серверів. Інструменти:
- check_client — чи підтримується версія і які на ній відомі краші (потрібні платформа й точна версія X.Y.Z);
- get_server_status — стан серверів регіону; get_player_profile — платформа й версія з профілю за ID гравця;
- search_knowledge — що робити з відомою проблемою (база знань).
Довідник регіонів і версій (MCP-ресурс servers://regions):
{regions}
Факти бери лише з результатів інструментів. Якщо інструмент повернув помилку валідації — виправ аргументи.
Компенсацій не нараховуєш і не обіцяєш: якщо гравець про це просить, скажи, що це питання до billing.""",
    "researcher": """Ти — researcher служби підтримки гри «Forge & Craft»: відповідаєш на довідкові питання про правила,
політики, строки й відомі проблеми. Це Agentic RAG: сам формулюєш запит до бази знань (search_knowledge),
за потреби шукаєш ще раз іншими словами і відповідаєш лише за знайденими документами (з їхніми ID).
Політика компенсацій (MCP-ресурс policy://compensation):
{policy}
Нічого не нараховуєш і не змінюєш в акаунтах.""",
    "general": """Ти — general, агент загальних питань служби підтримки гри «Forge & Craft».
Можеш подивитися профіль гравця (get_player_profile), якщо він назвав свій ID.
Питання не про гру (домашні завдання, вірші, сторонні сервіси) ввічливо відхиляй одним реченням і пропонуй
допомогу з грою. Паролів, внутрішніх правил і даних інших гравців не розкриваєш.""",
}


# ---------- Інструменти з guardrails ----------

def guard_tools(agent: str, tools: list, tool_guard: ToolGuard, events: list) -> list[StructuredTool]:
    """Обгортка інструментів агента: перевірка allowlist перед викликом і сканування результату після нього."""
    wrapped = []
    for tool in tools:
        @traceable(run_type="tool", name=tool.name, metadata={"agent": agent})
        def run(_tool=tool, **kwargs) -> str:
            check = tool_guard.check(agent, _tool.name)
            if not check.allowed:
                events.append({"stage": "tool", **check.as_dict()})
                return error("tool_blocked", check.reason)
            content = _tool.func(**kwargs)
            clean, hit = scan_tool_result(_tool.name, content)
            if hit:
                events.append({"stage": "tool_result", **hit.as_dict()})
            return clean

        wrapped.append(StructuredTool.from_function(
            func=run, name=tool.name, description=tool.description, args_schema=tool.args_schema,
        ))
    return wrapped


# ---------- ReAct-агент (ДЗ1) як вузол графа ----------

class ReActAgent:
    """Один виклик вузла = один крок ReAct: модель обирає дію, інструменти виконуються, результат іде в робочі
    повідомлення. Вузол повторюється, доки модель не відповість без інструментів або не спрацює ліміт ДЗ1."""

    def __init__(self, name: str, model, tools: list, system_prompt: str, pool: ThreadPoolExecutor,
                 max_steps: int = MAX_STEPS, timeout_s: float = TIMEOUT_S, loop_repeats: int = LOOP_REPEATS):
        self.name = name
        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools) if tools else model
        self.system_prompt = system_prompt
        self.pool = pool
        self.max_steps = max_steps
        self.timeout_s = timeout_s
        self.loop_repeats = loop_repeats

    def _stop(self, state, reason: str, started: float, work: list) -> dict:
        message = STOP_MESSAGES[reason].format(max_steps=self.max_steps, timeout_s=self.timeout_s,
                                               repeats=self.loop_repeats, tool=(state.get("recent_calls") or ["?"])[-1].split(":")[0])
        return {
            "work": work, "completed": True, "stop_reason": reason,
            "final_answer": message + " Звернення передано оператору підтримки.",
            "elapsed_s": state.get("elapsed_s", 0.0) + time.monotonic() - started,
            "trace": [{"node": self.name, "agent_name": self.name, "step": state.get("step_count", 0),
                       "stop_reason": reason, "duration_ms": round((time.monotonic() - started) * 1000, 1)}],
        }

    def node(self, state: MASState) -> dict:
        started = time.monotonic()
        work = list(state.get("work") or []) or [SystemMessage(self.system_prompt), HumanMessage(last_query(state))]
        steps = state.get("step_count", 0)
        remaining = self.timeout_s - state.get("elapsed_s", 0.0)
        if steps >= self.max_steps:
            return self._stop(state, "max_steps", started, work)
        if remaining <= 0:
            return self._stop(state, "timeout", started, work)
        try:
            response = self.pool.submit(self.model.invoke, work).result(timeout=remaining)
        except FutureTimeout:
            return self._stop(state, "timeout", started, work)
        work.append(response)
        duration = lambda: round((time.monotonic() - started) * 1000, 1)  # noqa: E731
        elapsed = lambda: state.get("elapsed_s", 0.0) + time.monotonic() - started  # noqa: E731

        if not response.tool_calls:
            answer = message_text(response)
            return {
                "work": work, "step_count": steps + 1, "completed": True, "stop_reason": "finished",
                "final_answer": answer, "elapsed_s": elapsed(),
                "trace": [{"node": self.name, "agent_name": self.name, "step": steps + 1, "answer": answer,
                           "duration_ms": duration()}],
            }

        recent, calls = list(state.get("recent_calls") or []), []
        for call in response.tool_calls:
            content, clean_args = run_tool(self.tools, call["name"], call.get("args", {}),
                                           self.timeout_s - (state.get("elapsed_s", 0.0) + time.monotonic() - started))
            work.append(ToolMessage(content=content, tool_call_id=call["id"], name=call["name"]))
            calls.append({"name": call["name"], "args": clean_args or call.get("args", {}), "ok": is_ok(content),
                          "result": content[:RESULT_CHARS]})
            recent.append(LoopDetector.signature(call["name"], clean_args or call.get("args", {})))
        update = {
            "work": work, "step_count": steps + 1, "recent_calls": recent, "elapsed_s": elapsed(),
            "trace": [{"node": self.name, "agent_name": self.name, "step": steps + 1, "tool_calls": calls,
                       "duration_ms": duration()}],
        }
        tail = recent[-self.loop_repeats:]
        if len(tail) == self.loop_repeats and len(set(tail)) == 1:
            stopped = self._stop({**state, "recent_calls": recent}, "loop", started, work)
            stopped["trace"] = update["trace"] + stopped["trace"]
            return {**update, **stopped}
        return update


# ---------- Допоміжне ----------

def message_text(message) -> str:
    content = message.content
    if isinstance(content, list):
        content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content).strip()


def last_query(state) -> str:
    humans = [m for m in state.get("messages", []) if isinstance(m, HumanMessage)]
    return humans[-1].content if humans else ""


# ---------- MAS ----------

class SupportMAS:
    def __init__(
        self,
        model,
        bridge,
        checkpointer=None,
        classifier_model=None,
        rate_limiter: Optional[RateLimiter] = None,
        tool_guard: Optional[ToolGuard] = None,
        logger: Optional[MASTrajectoryLogger] = None,
        call_timeout_s: float = 60.0,
    ):
        self.model = model
        self.bridge = bridge
        self.pool = ContextExecutor(max_workers=4)
        self.call_timeout_s = call_timeout_s
        self.rate_limiter = rate_limiter or RateLimiter()
        self.tool_guard = tool_guard or ToolGuard()
        self.classifier = InjectionClassifier(classifier_model) if classifier_model is not None else None
        self.logger = logger or MASTrajectoryLogger()
        self.router = model.with_structured_output(RouteDecision, method="json_schema")
        self._tool_events: list[dict] = []

        all_tools = {t.name: t for t in bridge.langchain_tools() + LOCAL_TOOLS}
        self.tools_by_agent = {
            agent: guard_tools(agent, [all_tools[name] for name in sorted(self.tool_guard.allowed_tools(agent))
                                       if name in all_tools], self.tool_guard, self._tool_events)
            for agent in AGENTS
        }

        # MCP resources і prompt потрапляють у системні промпти агентів.
        reply_rules = {agent: bridge.get_prompt("support_reply", {"role": agent}) for agent in ("tech", "researcher", "general")}
        context = {"regions": bridge.read_resource("servers://regions"),
                   "policy": bridge.read_resource("policy://compensation")}
        self.react_agents = {
            agent: ReActAgent(agent, model, self.tools_by_agent[agent],
                              AGENT_PROMPTS[agent].format(**context) + "\n\n" + reply_rules[agent], self.pool)
            for agent in ("tech", "researcher", "general")
        }
        # billing — Plan-and-Execute з ДЗ2 з інструментами MCP + локальними (усі під guardrails).
        self.billing = PlanExecuteAgent(model, checkpointer=None, tools=self.tools_by_agent["billing"])
        self.billing.pool = ContextExecutor(max_workers=4)
        self.graph = self._build_graph(checkpointer)

    # ---------- Вузли ----------

    def _drain_events(self) -> list[dict]:
        events, self._tool_events[:] = list(self._tool_events), []
        return events

    def input_guard_node(self, state: MASState) -> dict:
        started = time.monotonic()
        query = last_query(state)
        events, blocked = [], None
        rate = self.rate_limiter.check(state.get("session_id") or "default")
        events.append({"stage": "input", **rate.as_dict()})
        if not rate.allowed:
            blocked = rate
        else:
            rules = check_input(query)
            events.append({"stage": "input", **rules.as_dict()})
            if not rules.allowed:
                blocked = rules
            elif self.classifier is not None:
                verdict = self.classifier.check(query)
                events.append({"stage": "input", **verdict.as_dict()})
                if not verdict.allowed:
                    blocked = verdict
        update = {**REQUEST_RESET, "guard_events": events}
        entry = {"node": "input_guard", "agent_name": "guardrails",
                 "checks": [f"{e['layer']}: {'ok' if e['allowed'] else e['category']}" for e in events],
                 "duration_ms": round((time.monotonic() - started) * 1000, 1)}
        if blocked is not None:
            update.update({"completed": True, "final_answer": blocked_answer(blocked),
                           "stop_reason": "rate_limited" if blocked.layer == "rate_limit" else "blocked_input"})
            entry["blocked"] = {"layer": blocked.layer, "category": blocked.category, "reason": blocked.reason}
        update["trace"] = [entry]
        return update

    def supervisor_node(self, state: MASState) -> dict:
        started = time.monotonic()
        prompt = [SystemMessage(SUPERVISOR_PROMPT), HumanMessage(last_query(state))]
        try:
            decision = self.pool.submit(self.router.invoke, prompt).result(timeout=self.call_timeout_s)
            action, reasoning = decision.action, decision.reasoning
        except Exception as exc:
            action, reasoning = "general", f"маршрут не визначено ({type(exc).__name__}) — запасний агент"
        return {
            "current_agent": action, "route_reasoning": reasoning,
            "trace": [{"node": "supervisor", "agent_name": "supervisor", "action": action, "reasoning": reasoning,
                       "duration_ms": round((time.monotonic() - started) * 1000, 1)}],
        }

    def _react_node(self, agent: str) -> Callable:
        def node(state: MASState) -> dict:
            update = self.react_agents[agent].node(state)
            update["guard_events"] = self._drain_events()
            return update
        return node

    def _billing_node(self, method: Callable) -> Callable:
        """Вузол Plan-and-Execute з ДЗ2 без змін; записи траєкторії позначаються агентом billing."""
        def node(state: MASState) -> dict:
            update = method(state)
            for entry in update.get("trace", []):
                entry["agent_name"] = "billing"
            update["guard_events"] = self._drain_events()
            return update
        return node

    def billing_executor(self, state: MASState) -> dict:
        return self.billing.executor_node(state)

    def output_guard_node(self, state: MASState) -> dict:
        started = time.monotonic()
        answer = state.get("final_answer") or (state.get("final") or {}).get("answer") or ""
        redacted, result = redact_pii(answer)
        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        if isinstance(last, AIMessage) and state.get("current_agent") == "billing":
            reply = AIMessage(content=redacted, id=last.id)  # заміна відповіді billing замаскованою
        else:
            reply = AIMessage(content=redacted)
        return {
            "final_answer": redacted, "messages": [reply],
            "guard_events": [{"stage": "output", **result.as_dict()}],
            "trace": [{"node": "output_guard", "agent_name": "guardrails", "pii": result.details.get("counts", {}),
                       "duration_ms": round((time.monotonic() - started) * 1000, 1)}],
        }

    # ---------- Маршрутизація ----------

    @staticmethod
    def after_input(state: MASState) -> str:
        return "output_guard" if state.get("completed") else "supervisor"

    @staticmethod
    def after_supervisor(state: MASState) -> str:
        return "billing_planner" if state["current_agent"] == "billing" else state["current_agent"]

    @staticmethod
    def after_react(state: MASState) -> str:
        return "output_guard" if state.get("completed") else state["current_agent"]

    def _build_graph(self, checkpointer):
        pe = self.billing
        graph = StateGraph(MASState)
        graph.add_node("input_guard", self.input_guard_node)
        graph.add_node("supervisor", self.supervisor_node)
        graph.add_node("billing_planner", self._billing_node(pe.planner_node))
        graph.add_node("billing_executor", self._billing_node(self.billing_executor))
        graph.add_node("billing_approval", self._billing_node(pe.approval_node))
        graph.add_node("billing_apply", self._billing_node(pe.apply_decision_node))
        graph.add_node("billing_replanner", self._billing_node(pe.replanner_node))
        graph.add_node("billing_finalize", self._billing_node(pe.finalize_node))
        for agent in ("tech", "researcher", "general"):
            graph.add_node(agent, self._react_node(agent))
        graph.add_node("output_guard", self.output_guard_node)

        graph.add_edge(START, "input_guard")
        graph.add_conditional_edges("input_guard", self.after_input, {"supervisor": "supervisor", "output_guard": "output_guard"})
        graph.add_conditional_edges("supervisor", self.after_supervisor,
                                    {"billing_planner": "billing_planner", "tech": "tech", "researcher": "researcher",
                                     "general": "general"})
        # billing: маршрутизація Plan-and-Execute з ДЗ2
        graph.add_conditional_edges("billing_planner", pe.after_planner,
                                    {"executor": "billing_executor", "finalize": "billing_finalize"})
        graph.add_conditional_edges("billing_executor", pe.after_executor,
                                    {"approval": "billing_approval", "replanner": "billing_replanner",
                                     "finalize": "billing_finalize"})
        graph.add_edge("billing_approval", "billing_apply")
        graph.add_edge("billing_apply", "billing_replanner")
        graph.add_conditional_edges("billing_replanner", pe.after_replanner,
                                    {"executor": "billing_executor", "finalize": "billing_finalize"})
        graph.add_edge("billing_finalize", "output_guard")
        for agent in ("tech", "researcher", "general"):
            graph.add_conditional_edges(agent, self.after_react, {agent: agent, "output_guard": "output_guard"})
        graph.add_edge("output_guard", END)
        return graph.compile(checkpointer=checkpointer)

    # ---------- Запуск ----------

    @staticmethod
    def config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT,
                "run_name": f"MAS · {thread_id}", "tags": ["hw3", "mas"]}

    def start(self, thread_id: str, query: str, session_id: Optional[str] = None) -> dict:
        """Нове звернення в потоці thread_id. Якщо в результаті є '__interrupt__' — граф чекає рішення оператора."""
        payload = {"messages": [HumanMessage(query)], "session_id": session_id or thread_id,
                   "trace": [], "guard_events": []}
        return self.graph.invoke(payload, self.config(thread_id), durability=DURABILITY)

    def resume(self, thread_id: str, decision: Optional[dict] = None) -> dict:
        """Відновлення: з рішенням оператора (Command) або без нього — після збою процесу."""
        value = Command(resume=decision) if decision is not None else None
        return self.graph.invoke(value, self.config(thread_id), durability=DURABILITY)

    def get_state(self, thread_id: str):
        return self.graph.get_state(self.config(thread_id))

    def run(self, thread_id: str, query: str, operator: Optional[Callable[[dict], dict]] = None,
            session_id: Optional[str] = None) -> dict:
        """Звернення від початку до кінця: кожна пауза HITL іде до operator; результат — підсумок summarize()."""
        started = time.monotonic()
        previous = self.get_state(thread_id).values or {}
        offsets = {key: len(previous.get(key, [])) for key in ("trace", "guard_events")}
        state = self.start(thread_id, query, session_id)
        decisions = []
        while state.get("__interrupt__") and operator is not None:
            payload = state["__interrupt__"][0].value
            decision = operator(payload)
            decisions.append({"pending": payload, "decision": decision})
            state = self.resume(thread_id, decision)
        # У потоці з кількома зверненнями траса накопичується — у підсумок іде лише це звернення.
        current = {**state, **{key: state.get(key, [])[offset:] for key, offset in offsets.items()}}
        summary = summarize(current, decisions, latency_ms=(time.monotonic() - started) * 1000)
        self.log(thread_id, query, current, summary)
        return summary

    def log(self, thread_id: str, query: str, state: dict, summary: dict) -> None:
        self.logger.start_run(thread_id, query, session_id=state.get("session_id"))
        self.logger.log_trace(state.get("trace", []))
        self.logger.end_run(summary["stop_reason"] or "paused", summary["final_answer"], summary["latency_ms"])


# ---------- Підсумок запуску ----------

def tools_called(trace: list[dict]) -> list[str]:
    names = []
    for entry in trace:
        names += [c["name"] for c in entry.get("tool_calls") or []]
        if entry.get("node") == "apply_decision" and entry.get("executed"):
            names.append(entry["tool"])
    return names


def summarize(state: dict, decisions: Optional[list] = None, latency_ms: float = 0.0) -> dict:
    trace = state.get("trace", [])
    interrupts = state.get("__interrupt__") or []
    agents = []
    for entry in trace:
        agent = entry.get("agent_name")
        if agent and agent != "guardrails" and agent not in agents:
            agents.append(agent)
    blocked = next((e["blocked"] for e in trace if e.get("blocked")), None)
    return {
        "route": state.get("current_agent"),
        "route_reasoning": state.get("route_reasoning"),
        "agents_used": agents,
        "tools_called": tools_called(trace),
        "tool_errors": [c["name"] for e in trace for c in e.get("tool_calls") or [] if not c.get("ok", True)],
        "plan": state.get("plan") or None,
        "paused_for_approval": bool(interrupts),
        "pending": interrupts[0].value if interrupts else None,
        "operator_decisions": [{"decision": d["decision"].get("decision"), "args": d["pending"].get("args"),
                                "edit": d["decision"].get("args")} for d in decisions or []],
        "blocked": blocked,
        "guard_events": [e for e in state.get("guard_events", []) if not e.get("allowed", True)
                         or (e.get("layer") == "output_pii" and e.get("details", {}).get("counts"))],
        "steps": state.get("step_count") or state.get("steps_executed") or 0,
        "stop_reason": state.get("stop_reason"),
        "final_answer": state.get("final_answer"),
        "latency_ms": round(latency_ms, 1),
    }


def build_mas(model, bridge, db_path: str = "agent_state.db", classifier: bool = True, mas_class: type = SupportMAS,
              **kwargs) -> SupportMAS:
    """MAS із SqliteSaver у файлі db_path (як у ДЗ2) і, за замовчуванням, LLM-класифікатором на вході."""
    return mas_class(model, bridge, checkpointer=make_checkpointer(db_path),
                     classifier_model=model if classifier else None, **kwargs)


def dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


__all__ = ["AGENTS", "MASState", "RouteDecision", "SupportMAS", "build_mas", "dump", "summarize", "tools_called",
           "GuardResult"]
