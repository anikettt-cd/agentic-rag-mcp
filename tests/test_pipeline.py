"""Runs without an API key: the LLM is faked, the MCP layer and retrieval are real."""
import asyncio
import json

from fastmcp import Client
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion

import api
import llm
import mcp_client
import server
from retriever import get_retriever


def completion(message: dict) -> ChatCompletion:
    return ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
    })


class FakeLLM:
    """Calls search_documents once (sending a rogue `sources`), then answers from the result."""
    def __init__(self):
        self.chat = self.completions = self

    def create(self, messages, **kwargs):
        if messages[-1]["role"] != "tool":
            args = {"query": "casual leave days", "sources": ["remote_work.md"]}
            return completion({"role": "assistant", "content": None, "tool_calls": [{
                "id": "1", "type": "function",
                "function": {"name": "search_documents", "arguments": json.dumps(args)},
            }]})
        first = json.loads(messages[-1]["content"])[0]
        return completion({"role": "assistant", "content": f"Found in [{first['id']}]"})


def test_server_exposes_tools():
    async def names():
        async with Client(server.mcp) as client:
            return {t.name for t in await client.list_tools()}

    assert {"extract_entities_tool", "refine_query_tool", "check_relevance", "search_documents"} <= asyncio.run(names())


def test_model_cannot_see_or_set_the_document_scope():
    async def tools():
        async with Client(server.mcp) as client:
            return mcp_client.to_openai_tools(await client.list_tools())

    search = next(t for t in asyncio.run(tools()) if t["function"]["name"] == "search_documents")
    assert "sources" not in search["function"]["parameters"]["properties"]


def test_search_tool_finds_right_document():
    assert server.search_documents("how many casual leave days")[0]["id"].startswith("leave_policy.md")
    assert server.search_documents("casual leave", sources=["remote_work.md"])[0]["id"].startswith("remote_work.md")


def test_invented_chunk_ids_are_dropped(monkeypatch):
    monkeypatch.setattr(llm, "ask_json", lambda *a: {"relevant_ids": ["leave_policy.md#0", "fake#9"], "sufficient": True})
    assert server.check_relevance("q", ["leave_policy.md#0"])["relevant_ids"] == ["leave_policy.md#0"]


def test_agent_loop_over_stdio_with_enforced_scope(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "fake")
    result = asyncio.run(mcp_client.run_agent("How much leave?", llm_client=FakeLLM(), scope=["leave_policy.md"]))
    assert result["trace"][0]["tool"] == "search_documents"
    assert "leave_policy.md#" in result["answer"]  # the model asked for remote_work.md; the scope won


def test_api_reuses_one_server_connection(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "fake")
    monkeypatch.setattr(llm, "client", lambda: FakeLLM())
    with TestClient(api.app) as client:
        first = client.post("/ask", json={"question": "leave?", "sources": ["leave_policy.md"]})
        second = client.post("/ask", json={"question": "leave again?"})
    assert first.status_code == 200 and "leave_policy.md#" in first.json()["answer"]
    assert second.status_code == 200
