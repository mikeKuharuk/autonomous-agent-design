"""pytest: модулі final/, спільне ядро core/ і hw2/ імпортуються з цієї папки та кореня репозиторію.

Спільні фікстури: детермінований ембединг (без завантаження моделі), сценарна модель замість LLM
і одна MCP-сесія на всі тести MAS.
"""

import hashlib
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from chromadb.api.types import EmbeddingFunction
from langchain_core.messages import AIMessage

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
os.environ.setdefault("LANGSMITH_TRACING", "false")

_ids = itertools.count(1)


class HashEmbedding(EmbeddingFunction):
    """Детермінований ембединг за словами — база знань без завантаження моделі."""

    def __init__(self):
        pass

    def __call__(self, input):
        vectors = []
        for text in input:
            vec = np.zeros(256)
            for word in text.lower().split():
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
            vectors.append(vec / (np.linalg.norm(vec) or 1))
        return vectors

    @staticmethod
    def name() -> str:
        return "hash-test"

    def get_config(self) -> dict:
        return {}


def call(name: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{next(_ids)}"}])


def text(content: str) -> AIMessage:
    return AIMessage(content=content)


class ScriptedModel:
    """Сценарна модель: tool-виклики й тексти по черзі; structured output — з черги за назвою схеми
    (останній елемент черги повторюється)."""

    def __init__(self, steps=(), **structured):
        self.steps = list(steps)
        self.queues = {name: list(items) for name, items in structured.items()}

    def _next_step(self):
        return self.steps.pop(0) if self.steps else text("Готово.")

    def invoke(self, _messages):
        return self._next_step()

    def bind_tools(self, _tools):
        model = self

        class Bound:
            def invoke(self, _messages):
                return model._next_step()

        return Bound()

    def with_structured_output(self, schema, method=None, include_raw=False):
        queue = self.queues.setdefault(schema.__name__, [])

        class Structured:
            def invoke(self, _messages):
                if not queue:
                    raise RuntimeError(f"У сценарії немає відповіді для {schema.__name__}")
                return queue.pop(0) if len(queue) > 1 else queue[0]

        return Structured()


@pytest.fixture(scope="session")
def mcp_state(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("mcp") / "mcp_state.json"


@pytest.fixture(scope="session")
def bridge(mcp_state):
    from mcp_bridge import MCPBridge

    with MCPBridge(state_path=str(mcp_state)) as session:
        yield session


@pytest.fixture(scope="session")
def knowledge_base(tmp_path_factory):
    from tools_legacy import init_knowledge_base

    return init_knowledge_base(path=str(tmp_path_factory.mktemp("chroma")), embedding_function=HashEmbedding())
