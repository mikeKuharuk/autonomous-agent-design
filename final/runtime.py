"""Збирання середовища MAS: модель, база знань ChromaDB, постійна MCP-сесія, SqliteSaver і журнал траєкторії."""

import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]

from mas_langgraph import SupportMAS, build_mas  # noqa: E402
from mcp_bridge import MCPBridge  # noqa: E402
from tools_legacy import KnowledgeBase, init_knowledge_base  # noqa: E402


@dataclass
class Runtime:
    model: object
    bridge: MCPBridge
    mas: SupportMAS
    knowledge_base: KnowledgeBase


@contextmanager
def open_runtime(model=None, db_path: str = "agent_state.db", state_path: str = "mcp_state.json",
                 kb_path: str = "chroma_db", embedding_function=None, classifier: bool = True, **mas_kwargs):
    """with open_runtime() as rt: rt.mas.run(...). MCP-сесія закривається на виході з блоку."""
    if model is None:
        from core.llm import make_model

        model = make_model()
    knowledge_base = init_knowledge_base(path=kb_path, embedding_function=embedding_function)
    bridge = MCPBridge(state_path=state_path)
    try:
        mas = build_mas(model, bridge, db_path=db_path, classifier=classifier, **mas_kwargs)
        yield Runtime(model, bridge, mas, knowledge_base)
    finally:
        bridge.close()
