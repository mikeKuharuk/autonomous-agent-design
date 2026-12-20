"""Observability: трасування MAS у LangSmith і експорт фрагмента траси в JSON (з ПР2).

LangGraph трасується нативно: досить змінних середовища LANGSMITH_TRACING / LANGSMITH_API_KEY / LANGSMITH_PROJECT.
У трасі видно ієрархію вузлів MAS (input_guard → supervisor → агент → output_guard), виклики моделі з токенами,
виклики інструментів і окремі спани guardrails (@traceable у guardrails.py).
Кожне звернення — окрема траса з назвою «MAS · <thread_id>»; пауза HITL розриває трасу на дві частини:
до interrupt() і після Command(resume=...), тому export_trace уміє склеїти кілька частин.
"""

import json
import os
import warnings
from datetime import datetime, timezone
from typing import Optional

PROJECT = "hw3-mas-forge-support"

# Ціни Claude Sonnet 5.5, USD за мільйон токенів (platform.claude.com, 12.12.2026).
PRICE_INPUT_PER_MTOK = 2.0
PRICE_OUTPUT_PER_MTOK = 10.0


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return round(input_tokens / 1e6 * PRICE_INPUT_PER_MTOK + output_tokens / 1e6 * PRICE_OUTPUT_PER_MTOK, 5)


def setup_langsmith(project: str = PROJECT) -> bool:
    """Вмикає трасування; ключ — LANGSMITH_API_KEY (у Colab — із Secrets). Без ключа трасування вимкнене."""
    if not os.environ.get("LANGSMITH_API_KEY"):
        os.environ["LANGSMITH_TRACING"] = "false"
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = project
    return True


def _compact_run(run, depth: int) -> dict:
    latency = (run.end_time - run.start_time).total_seconds() if run.end_time and run.start_time else None
    item = {"name": run.name, "run_type": run.run_type, "latency_s": round(latency, 2) if latency else None,
            "status": getattr(run, "status", None), "depth": depth}
    tokens = getattr(run, "total_tokens", None)
    if tokens:
        item["total_tokens"] = tokens
    if run.error:
        item["error"] = str(run.error)[:300]
    return item


def export_trace(project: str, since: datetime, name_contains: Optional[str] = None, path: Optional[str] = None,
                 segments: int = 1, max_runs: int = 100) -> Optional[dict]:
    """JSON-фрагмент останньої траси в проєкті: дерево спанів (назва, тип, затримка, токени).

    segments > 1 — кілька останніх кореневих спанів з тією самою назвою. Так склеюємо траси LangGraph,
    які пауза HITL розриває на дві: до interrupt() і після Command(resume=...).
    """
    if not os.environ.get("LANGSMITH_API_KEY"):
        return None
    from langsmith import Client

    client = Client()
    # list_runs і get_run_url позначено застарілими (працюють до 31.01.2027); для разового експорту цього досить.
    # Кореневі спани читаємо всі (клієнт гортає сторінки сам): за повний прогін їх більше сотні.
    # Для спанів однієї траси API приймає limit не більше 100.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        roots = [r for r in client.list_runs(project_name=project, is_root=True, start_time=since)
                 if name_contains is None or name_contains.lower() in (r.name or "").lower()]
        if not roots:
            return None
        roots.sort(key=lambda r: r.start_time)
        parts = [r for r in roots if r.name == roots[-1].name][-segments:]
        tree = []
        for root in parts:
            runs = list(client.list_runs(project_name=project, trace_id=root.trace_id, limit=min(max_runs, 100)))
            by_parent: dict = {}
            for run in runs:
                by_parent.setdefault(run.parent_run_id, []).append(run)

            def walk(run, depth):
                tree.append(_compact_run(run, depth))
                for child in sorted(by_parent.get(run.id, []), key=lambda r: r.start_time):
                    walk(child, depth + 1)

            walk(root, 0)
        url = client.get_run_url(run=parts[0], project_name=project) if hasattr(client, "get_run_url") else None
    fragment = {"project": project, "trace_ids": [str(r.trace_id) for r in parts], "root": parts[-1].name,
                "segments": len(parts), "url": url,
                "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "spans": tree}
    if path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(fragment, f, ensure_ascii=False, indent=2, default=str)
    return fragment