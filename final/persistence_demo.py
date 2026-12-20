"""Демо «запуск → крах → відновлення» на справжньому процесі (SqliteSaver, agent_state.db).

    python persistence_demo.py crash    процес 1: звернення про компенсацію йде в billing (Plan-and-Execute);
                                        перед 3-м кроком плану процес гине через os._exit(137) — без except,
                                        без finally, без збереження пам'яті;
    python persistence_demo.py resume   процес 2: відкриває той самий agent_state.db, показує збережений стан
                                        і продовжує з того самого thread_id; далі пауза HITL і approve.

Кроки 1–2 після відновлення не повторюються: у трасі кожен крок виконавця трапляється один раз,
а процес 2 починає з кроку 3. Підсумок — persistence_demo.json.
"""

import json
import os
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]

from hitl import COMPENSATION_REQUEST, approve  # noqa: E402
from mas_langgraph import SupportMAS, summarize  # noqa: E402
from runtime import open_runtime  # noqa: E402

THREAD_ID = "crash-demo"
CRASH_BEFORE_STEP = 3
REPORT = Path("persistence_demo.json")
# Окрема копія бази знань: ноутбук тримає chroma_db відкритою, а два процеси не пишуть в одну SQLite ChromaDB.
KB_PATH = "chroma_persistence"


class CrashingMAS(SupportMAS):
    """MAS, що гине посеред плану billing: імітація падіння процесу (OOM, kill, перезапуск сервера)."""

    def billing_executor(self, state):
        if state["current_step"] + 1 == CRASH_BEFORE_STEP:
            done = [e["step"] for e in state["trace"] if e.get("node") == "executor"]
            print(f"[процес {os.getpid()}] виконано кроки {done}; перед кроком {CRASH_BEFORE_STEP} — os._exit(137)", flush=True)
            REPORT.write_text(json.dumps({"crash": {"pid": os.getpid(), "steps_done": done,
                                                    "plan": state["plan"]}}, ensure_ascii=False, indent=2),
                              encoding="utf-8")
            os._exit(137)
        return super().billing_executor(state)


def crash() -> None:
    with open_runtime(mas_class=CrashingMAS, kb_path=KB_PATH) as rt:
        rt.mas.graph.checkpointer.delete_thread(THREAD_ID)  # чистий старт, якщо демо вже запускали
        print(f"[процес {os.getpid()}] старт звернення в потоці {THREAD_ID}", flush=True)
        rt.mas.start(THREAD_ID, COMPENSATION_REQUEST, session_id=THREAD_ID)
    print("Процес не впав — план закінчився раніше за крок", CRASH_BEFORE_STEP)


def resume() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {}
    with open_runtime(kb_path=KB_PATH) as rt:
        snapshot = rt.mas.get_state(THREAD_ID)
        saved = {"next": list(snapshot.next), "current_step": snapshot.values.get("current_step"),
                 "results": len(snapshot.values.get("results", [])), "agent": snapshot.values.get("current_agent")}
        print(f"[процес {os.getpid()}] стан із agent_state.db: {saved}", flush=True)
        trace_before = len(snapshot.values.get("trace", []))
        started = time.monotonic()
        state = rt.mas.resume(THREAD_ID)  # без Command: продовжити з місця збою
        decisions = []
        while state.get("__interrupt__"):
            payload = state["__interrupt__"][0].value
            decision = approve("демо відновлення: збій KI-01 підтверджено")
            decisions.append({"pending": payload, "decision": decision})
            print(f"[процес {os.getpid()}] пауза HITL: {payload['tool']} {payload['args']} → approve", flush=True)
            state = rt.mas.resume(THREAD_ID, decision)
        summary = summarize(state, decisions, latency_ms=(time.monotonic() - started) * 1000)
        executors = [e["step"] for e in state["trace"] if e.get("node") == "executor"]
        after_restart = [e["step"] for e in state["trace"][trace_before:] if e.get("node") == "executor"]
        rt.mas.log(THREAD_ID, COMPENSATION_REQUEST, state, summary)
        rt.mas.logger.save("trajectory_persistence.json")
        report["resume"] = {
            "pid": os.getpid(), "restored_state": saved, "executor_steps_total": executors,
            "executor_steps_after_restart": after_restart, "steps_repeated": len(executors) != len(set(executors)),
            "tools_called": summary["tools_called"], "final_answer": summary["final_answer"],
            "stop_reason": summary["stop_reason"],
        }
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[процес {os.getpid()}] кроки виконавця всього {executors}, після відновлення {after_restart}; "
              f"повторів: {'так' if report['resume']['steps_repeated'] else 'ні'}")
        print("Відповідь гравцю:", summary["final_answer"])


if __name__ == "__main__":
    {"crash": crash, "resume": resume}[sys.argv[1]]()
