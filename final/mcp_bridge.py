"""Підключення MCP-сервера до LangGraph через MultiServerMCPClient (langchain-mcp-adapters).

Без сесії клієнт запускає процес сервера на кожен виклик інструмента: у Colab це ~3 с на виклик
(заміряно в ПР2). Тут сесія одна на весь запуск: її тримає окремий потік зі своїм event loop.
Граф MAS лишається синхронним, як агенти ДЗ1 і ДЗ2, і викликає MCP-інструменти через проксі:
- назва й опис — з MCP-сервера (модель читає docstring сервера);
- схема аргументів — Pydantic-модель ДЗ1, тож валідація відбувається ще до виклику сервера,
  а правка оператора в HITL проходить ту саму перевірку.
"""

import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from typing import Optional

from langchain_core.tools import StructuredTool

from tools_legacy import LEGACY_SCHEMAS, error

SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"
SERVER_LOG = "mcp_server.log"
SERVER_NAME = "forge"


def redirect_server_stderr(log_path: str = SERVER_LOG) -> None:
    """stderr процесу MCP-сервера пишемо у файл.

    stdio_client за замовчуванням віддає серверу sys.stderr, а в Colab це потік ноутбука без fileno(),
    тож запуск сервера падає з UnsupportedOperation (знахідка ПР2).
    """
    from mcp.client import stdio

    stdio.stdio_client.__wrapped__.__defaults__ = (open(log_path, "a", encoding="utf-8"),)


def server_config(state_path: str = "mcp_state.json") -> dict:
    """Конфігурація MultiServerMCPClient: абсолютний шлях до сервера й той самий інтерпретатор Python."""
    return {
        SERVER_NAME: {
            "command": sys.executable,
            "args": [str(SERVER_SCRIPT)],
            "transport": "stdio",
            "env": {
                "PATH": os.environ.get("PATH", ""),
                "PYTHONIOENCODING": "utf-8",
                "MCP_STATE_PATH": str(Path(state_path).resolve()),
            },
        }
    }


def content_text(content) -> str:
    """Текст результату MCP: адаптер повертає рядок або список блоків контенту."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(block.get("text", "") if isinstance(block, dict) else getattr(block, "text", str(block))
                       for block in content)
    return str(content)


class MCPBridge:
    """Постійна MCP-сесія у фоновому потоці й синхронний доступ до tools, resources і prompts."""

    def __init__(self, state_path: str = "mcp_state.json", call_timeout_s: float = 30.0):
        from langchain_mcp_adapters.client import MultiServerMCPClient

        redirect_server_stderr()
        self.client = MultiServerMCPClient(server_config(state_path))
        self.call_timeout_s = call_timeout_s
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, name="mcp-session", daemon=True)
        self.thread.start()
        self._ready = threading.Event()
        self._stop: Optional[asyncio.Event] = None
        self._error: Optional[BaseException] = None
        self.session = None
        self.mcp_tools: dict = {}
        self._task = asyncio.run_coroutine_threadsafe(self._hold_session(), self.loop)
        if not self._ready.wait(timeout=60):
            raise TimeoutError("MCP-сервер не відповів за 60 с.")
        if self._error:
            raise RuntimeError(f"Не вдалося підключитися до MCP-сервера: {self._error!r}") from self._error

    async def _hold_session(self) -> None:
        """Одна задача відкриває й закриває сесію: anyio вимагає виходу з контексту в тій самій задачі."""
        from langchain_mcp_adapters.tools import load_mcp_tools

        self._stop = asyncio.Event()
        try:
            async with self.client.session(SERVER_NAME) as session:
                self.session = session
                self.mcp_tools = {tool.name: tool for tool in await load_mcp_tools(session)}
                self._ready.set()
                await self._stop.wait()
        except BaseException as exc:
            self._error = exc
            self._ready.set()

    def _run(self, coro, timeout: Optional[float] = None):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout or self.call_timeout_s)

    # ---------- Tools ----------

    def call_tool(self, name: str, args: dict, timeout: Optional[float] = None) -> str:
        """Виклик MCP-інструмента через адаптер LangChain; помилка транспорту — JSON-помилка, а не виняток."""
        tool = self.mcp_tools.get(name)
        if tool is None:
            return error("unknown_tool", f"MCP-сервер не має інструмента {name}.")
        try:
            return content_text(self._run(tool.ainvoke(args), timeout))
        except Exception as exc:
            return error("mcp_error", f"{type(exc).__name__}: {exc}")

    def langchain_tools(self, names: Optional[list[str]] = None) -> list[StructuredTool]:
        """Синхронні проксі MCP-інструментів зі схемами ДЗ1 (для bind_tools і run_tool з core.execution)."""
        proxies = []
        for name, tool in self.mcp_tools.items():
            if names is not None and name not in names:
                continue
            proxies.append(StructuredTool.from_function(
                func=lambda _name=name, **kwargs: self.call_tool(_name, kwargs),
                name=name,
                description=tool.description,
                args_schema=LEGACY_SCHEMAS.get(name),
            ))
        return proxies

    # ---------- Resources і prompts ----------

    def list_resources(self) -> list[str]:
        return [str(r.uri) for r in self._run(self.session.list_resources()).resources]

    def read_resource(self, uri: str) -> str:
        result = self._run(self.session.read_resource(uri))
        return "".join(getattr(item, "text", "") for item in result.contents)

    def list_prompts(self) -> list[str]:
        return [p.name for p in self._run(self.session.list_prompts()).prompts]

    def get_prompt(self, name: str, arguments: Optional[dict] = None) -> str:
        result = self._run(self.session.get_prompt(name, arguments or {}))
        return "\n".join(getattr(m.content, "text", "") for m in result.messages)

    def describe(self) -> dict:
        return {"tools": list(self.mcp_tools), "resources": self.list_resources(), "prompts": self.list_prompts()}

    # ---------- Завершення ----------

    def close(self) -> None:
        if self._stop is not None and self.loop.is_running():
            self.loop.call_soon_threadsafe(self._stop.set)
            try:
                self._task.result(timeout=10)
            except Exception:
                pass
            self.loop.call_soon_threadsafe(self.loop.stop)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)
