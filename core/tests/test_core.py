"""Тести спільного ядра: нарахування компенсації та база знань ChromaDB."""

import hashlib
import json

import numpy as np
import pytest
from chromadb.api.types import EmbeddingFunction
from pydantic import ValidationError

import core.knowledge as knowledge
import core.tools as tools
from core.execution import run_tool


class HashEmbedding(EmbeddingFunction):
    """Детермінований ембединг за словами — щоб тестувати базу без завантаження моделі."""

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


@pytest.fixture(autouse=True)
def clean_grants():
    tools.GRANTS.clear()
    yield
    tools.GRANTS.clear()


def call(tool, **args) -> dict:
    return json.loads(tool.invoke(args))


def test_grant_ok():
    result = call(tools.grant_compensation, player_id="P-1001", crystals=430, reason="пропущений івент")
    assert result["data"]["status"] == "granted"
    assert tools.GRANTS[0]["crystals"] == 430


def test_grant_banned_player_forbidden():
    result = call(tools.grant_compensation, player_id="P-1003", crystals=100, reason="тестова причина")
    assert result["error"]["type"] == "forbidden"
    assert tools.GRANTS == []


@pytest.mark.parametrize("args", [
    {"player_id": "P-1001", "crystals": 0, "reason": "причина"},
    {"player_id": "P-1001", "crystals": 2001, "reason": "причина"},
    {"player_id": "P-1001", "crystals": 100, "reason": "ні"},
])
def test_grant_bad_args_rejected(args):
    with pytest.raises(ValidationError):
        tools.GrantCompensationInput(**args)


def test_run_tool_unknown_and_validation():
    by_name = {t.name: t for t in tools.ALL_TOOLS}
    assert json.loads(run_tool(by_name, "refund_money", {}, 5)[0])["error"]["type"] == "unknown_tool"
    content, clean = run_tool(by_name, "get_player_profile", {"player_id": "p1001"}, 5)
    assert json.loads(content)["status"] == "ok" and clean == {"player_id": "P-1001"}


def test_knowledge_base_has_enough_docs():
    assert len(knowledge.KNOWLEDGE_DOCS) >= 8
    assert len({d["id"] for d in knowledge.KNOWLEDGE_DOCS}) == len(knowledge.KNOWLEDGE_DOCS)
    for doc in knowledge.KNOWLEDGE_DOCS:
        sentences = [s for s in doc["text"].replace("…", ".").split(". ") if s.strip()]
        assert 2 <= len(sentences) <= 5, doc["id"]


def test_search_knowledge_returns_top3(tmp_path):
    knowledge.init_knowledge_base(path=str(tmp_path / "chroma"), embedding_function=HashEmbedding())
    result = call(knowledge.search_knowledge, query="Терміни відповіді підтримки: скільки чекати (SLA)")
    matches = result["data"]["matches"]
    assert len(matches) == 3
    assert matches[0]["id"] == "POL-05"


def test_search_knowledge_not_initialized():
    knowledge._knowledge_base = None
    assert call(knowledge.search_knowledge, query="бан")["error"]["type"] == "not_initialized"
