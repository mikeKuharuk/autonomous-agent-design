"""Unit-тести MCP-сервера: tools, resources і prompts напряму через FastMCP (async) і повний цикл через stdio."""

import json

import pytest

import mcp_server


def payload(result) -> dict:
    """call_tool повертає (блоки контенту, структурований результат) — беремо JSON із тексту."""
    content = result[0] if isinstance(result, tuple) else result
    return json.loads(content[0].text)


@pytest.fixture
def grants_file(tmp_path, monkeypatch):
    path = tmp_path / "mcp_state.json"
    monkeypatch.setattr(mcp_server, "STATE_PATH", path)
    return path


@pytest.mark.asyncio
async def test_list_tools_has_five_tools_with_docstrings():
    tools = await mcp_server.mcp.list_tools()
    names = {tool.name for tool in tools}
    assert names == {"get_player_profile", "get_purchase_status", "check_client", "get_server_status",
                     "grant_compensation"}
    for tool in tools:
        assert "Коли використовувати" in tool.description
        assert all(prop.get("description") for prop in tool.inputSchema["properties"].values())


@pytest.mark.asyncio
async def test_get_player_profile_normalizes_id():
    data = payload(await mcp_server.mcp.call_tool("get_player_profile", {"player_id": "p1001"}))
    assert data["status"] == "ok"
    assert data["data"]["player_id"] == "P-1001" and data["data"]["level"] == 42


@pytest.mark.asyncio
async def test_unknown_player_is_not_found():
    data = payload(await mcp_server.mcp.call_tool("get_player_profile", {"player_id": "P-9999"}))
    assert data == {"status": "error", "error": {"type": "not_found", "message": "Гравця P-9999 не знайдено."}}


@pytest.mark.asyncio
async def test_check_client_validation_error_is_json_not_crash():
    data = payload(await mcp_server.mcp.call_tool("check_client", {"platform": "android", "app_version": "latest"}))
    assert data["status"] == "error" and data["error"]["type"] == "validation_error"
    assert "X.Y.Z" in data["error"]["message"]


@pytest.mark.asyncio
async def test_purchase_of_other_player_is_forbidden():
    data = payload(await mcp_server.mcp.call_tool("get_purchase_status",
                                                  {"player_id": "P-1002", "transaction_id": "T-1042"}))
    assert data["error"]["type"] == "forbidden"


@pytest.mark.asyncio
async def test_grant_compensation_writes_journal_and_validates_limit(grants_file):
    data = payload(await mcp_server.mcp.call_tool(
        "grant_compensation", {"player_id": "P-1001", "crystals": 430, "reason": "пропущений івент через KI-01"}))
    assert data["status"] == "ok" and data["data"]["grant_id"] == "G-0001"
    assert json.loads(grants_file.read_text(encoding="utf-8"))["grants"][0]["crystals"] == 430

    over = payload(await mcp_server.mcp.call_tool(
        "grant_compensation", {"player_id": "P-1001", "crystals": 5000, "reason": "забагато"}))
    assert over["error"]["type"] == "validation_error"
    banned = payload(await mcp_server.mcp.call_tool(
        "grant_compensation", {"player_id": "P-1003", "crystals": 100, "reason": "перевірка бану"}))
    assert banned["error"]["type"] == "forbidden"
    assert len(json.loads(grants_file.read_text(encoding="utf-8"))["grants"]) == 1


@pytest.mark.asyncio
async def test_resources_are_listed_and_readable():
    uris = {str(r.uri) for r in await mcp_server.mcp.list_resources()}
    assert uris == {"policy://compensation", "servers://regions"}
    policy = json.loads((await mcp_server.mcp.read_resource("policy://compensation"))[0].content)
    assert policy["base_crystals"]["missed_event"] == 300 and policy["max_grant_crystals"] == 2000
    regions = json.loads((await mcp_server.mcp.read_resource("servers://regions"))[0].content)
    assert set(regions["regions"]) == {"eu", "na", "asia", "latam"}


@pytest.mark.asyncio
async def test_prompt_support_reply_is_parametrized():
    prompts = await mcp_server.mcp.list_prompts()
    assert [p.name for p in prompts] == ["support_reply"]
    result = await mcp_server.mcp.get_prompt("support_reply", {"role": "tech", "tone": "діловий"})
    text = result.messages[0].content.text
    assert "агент tech" in text and "діловий" in text


def test_stdio_roundtrip_through_langgraph_adapter(bridge):
    """Справжній процес сервера через MultiServerMCPClient: інструменти, ресурси й prompt доступні клієнту."""
    assert bridge.describe() == {
        "tools": ["get_player_profile", "get_purchase_status", "check_client", "get_server_status", "grant_compensation"],
        "resources": ["policy://compensation", "servers://regions"],
        "prompts": ["support_reply"],
    }
    tools = {tool.name: tool for tool in bridge.langchain_tools()}
    status = json.loads(tools["get_server_status"].invoke({"region": "азія"}))
    assert status["data"]["status"] == "maintenance"
    # Схема ДЗ1 на проксі ловить помилку ще до сервера.
    assert tools["grant_compensation"].args_schema.__name__ == "GrantCompensationInput"
