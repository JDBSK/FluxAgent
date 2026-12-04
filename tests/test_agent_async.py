"""Provider entry points must follow the graph's sync/async execution mode."""

import asyncio

from langchain_core.messages import AIMessage, HumanMessage

from fluxagent.core.agent import create_agent_app
from tests.support.stub import make_tool


class DualModeModel:
    def __init__(self):
        self.calls = []
        self.async_loop = None

    def bind_tools(self, tools):
        return self

    def _respond(self, mode, messages, config):
        self.calls.append((mode, config))
        if messages[-1].type == "tool":
            return AIMessage(content="Inspection complete")
        return AIMessage(content="", tool_calls=[{
            "name": "inspect_value", "args": {"value": "sample"}, "id": "inspect",
        }])

    def invoke(self, messages, config=None):
        return self._respond("sync", messages, config)

    async def ainvoke(self, messages, config=None):
        loop = asyncio.get_running_loop()
        if self.async_loop is None:
            self.async_loop = loop
        # Async HTTP clients have the same affinity to their first event loop.
        assert self.async_loop is loop
        await asyncio.sleep(0)
        return self._respond("async", messages, config)


def _app(monkeypatch, tmp_path, model):
    monkeypatch.setattr("fluxagent.core.agent.MEMORY_DIR", str(tmp_path))
    monkeypatch.setattr("fluxagent.core.agent.get_provider", lambda **kwargs: model)
    return create_agent_app(
        tools=[make_tool("inspect_value")],
        enable_planner=False,
        require_approval=False,
    )


def test_sync_graph_uses_sync_provider_across_tool_loops_and_turns(monkeypatch, tmp_path):
    model = DualModeModel()
    app = _app(monkeypatch, tmp_path, model)
    config = {"configurable": {"thread_id": "sync-provider"}}
    try:
        for _ in range(2):
            result = app.invoke({"messages": [HumanMessage(content="inspect")]}, config)
            assert result["messages"][-1].content == "Inspection complete"
        assert [mode for mode, _ in model.calls] == ["sync"] * 4
        assert all(call_config["configurable"]["thread_id"] == "sync-provider"
                   for _, call_config in model.calls)
        assert model.async_loop is None
    finally:
        app.permission_broker.close()


def test_async_graph_keeps_native_async_provider_after_sync_invocation(monkeypatch, tmp_path):
    model = DualModeModel()
    app = _app(monkeypatch, tmp_path, model)
    config = {"configurable": {"thread_id": "async-provider"}}

    async def run():
        for _ in range(2):
            result = await app.ainvoke(
                {"messages": [HumanMessage(content="inspect")]}, config
            )
            assert result["messages"][-1].content == "Inspection complete"

    try:
        app.invoke({"messages": [HumanMessage(content="inspect")]}, config)
        model.calls.clear()
        asyncio.run(run())
        assert [mode for mode, _ in model.calls] == ["async"] * 4
        assert all(call_config["configurable"]["thread_id"] == "async-provider"
                   for _, call_config in model.calls)
    finally:
        app.permission_broker.close()
