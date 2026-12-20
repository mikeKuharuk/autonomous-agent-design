"""Журнал траєкторії MAS: TrajectoryLogger з ДЗ1, розширений полем agent_name.

Кожен вузол графа пише в стан запис trace з назвою вузла й агента. Після запуску (а для HITL — після
відновлення) журнал перетворює ці записи на кроки trajectory.json, тож у кожному кроці видно, який агент
його зробив: supervisor, billing, tech, researcher, general або guardrails.
"""

import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.logger import TrajectoryLogger, now_iso, truncate  # noqa: E402

# Вузли Plan-and-Execute з ДЗ2 пишуть trace без агента — вони належать billing.
NODE_AGENT = {
    "planner": "billing",
    "executor": "billing",
    "approval": "billing",
    "apply_decision": "billing",
    "replanner": "billing",
    "finalize": "billing",
}


class MASTrajectoryLogger(TrajectoryLogger):
    def log_step(
        self,
        node: str,
        input_data: Any = None,
        output_data: Any = None,
        tool_calls: Optional[list] = None,
        duration_ms: Optional[float] = None,
        error: Optional[str] = None,
        agent_name: str = "unknown",
    ) -> None:
        super().log_step(node, input_data, output_data, tool_calls, duration_ms, error)
        step = self.current["steps"][-1]
        # agent_name — одразу після номера кроку, щоб у JSON його було видно першим.
        self.current["steps"][-1] = {"step": step["step"], "agent_name": agent_name,
                                     **{k: v for k, v in step.items() if k != "step"}}

    def log_trace(self, trace: list[dict]) -> None:
        """Записує кроки з trace стану графа (лише ті, що ще не записані в поточний запуск)."""
        logged = self.current.setdefault("_logged", 0)
        for entry in trace[logged:]:
            agent = entry.get("agent_name") or NODE_AGENT.get(entry.get("node"), "unknown")
            details = {k: v for k, v in entry.items()
                       if k not in {"node", "agent_name", "tool_calls", "duration_ms", "error"}}
            self.log_step(
                node=entry.get("node", "?"),
                output_data=details or None,
                tool_calls=entry.get("tool_calls"),
                duration_ms=entry.get("duration_ms"),
                error=entry.get("error"),
                agent_name=agent,
            )
        self.current["_logged"] = len(trace)

    def end_run(self, stop_reason: str, final_answer: Any, elapsed_ms: float) -> None:
        if self.current is not None:
            self.current.pop("_logged", None)
        super().end_run(stop_reason, final_answer, elapsed_ms)


__all__ = ["MASTrajectoryLogger", "NODE_AGENT", "now_iso", "truncate"]
