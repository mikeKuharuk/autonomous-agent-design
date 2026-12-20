"""Перевикористані компоненти ДЗ1 і ДЗ2, які лишаються локальними (не за MCP).

- calculate_compensation (ДЗ1) — чистий розрахунок без побічних ефектів, тож окремий процес йому не потрібен;
- search_knowledge + KnowledgeBase (ДЗ2) — Agentic RAG по ChromaDB: база лежить поруч з агентом;
- Pydantic-схеми ДЗ1 для інструментів, що переїхали в MCP: проксі в mcp_bridge.py перевіряють ними
  аргументи ще до виклику сервера, а HITL-правка оператора проходить ту саму валідацію.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.execution import format_validation_error, is_ok, run_tool, validate_args  # noqa: E402
from core.knowledge import KNOWLEDGE_DOCS, KnowledgeBase, init_knowledge_base, search_knowledge  # noqa: E402
from core.tools import (  # noqa: E402
    ClientCheckInput,
    GrantCompensationInput,
    PlayerProfileInput,
    PurchaseStatusInput,
    ServerStatusInput,
    calculate_compensation,
    error,
    ok,
)

# Схеми ДЗ1 для інструментів MCP-сервера (назва інструмента → Pydantic-модель аргументів).
LEGACY_SCHEMAS = {
    "get_player_profile": PlayerProfileInput,
    "get_purchase_status": PurchaseStatusInput,
    "check_client": ClientCheckInput,
    "get_server_status": ServerStatusInput,
    "grant_compensation": GrantCompensationInput,
}

LOCAL_TOOLS = [calculate_compensation, search_knowledge]

__all__ = [
    "KNOWLEDGE_DOCS",
    "KnowledgeBase",
    "LEGACY_SCHEMAS",
    "LOCAL_TOOLS",
    "calculate_compensation",
    "error",
    "format_validation_error",
    "init_knowledge_base",
    "is_ok",
    "ok",
    "run_tool",
    "search_knowledge",
    "validate_args",
]
