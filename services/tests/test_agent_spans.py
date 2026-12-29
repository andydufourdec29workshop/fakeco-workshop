"""The spans of an agent run (agents/loop.py, model.py): invoke_agent, chat and execute_tool, with the GenAI attributes, the conversation and the
customer. No database, no network, no waits. The spans go to a provider of this test only: test_loadgen reads every span of the global one."""
import asyncio, collections

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from fakeco import config, faults, telemetry
from fakeco.agents import loop, tools
from fakeco.agents.loop import ToolResult
from fakeco.model import jd

BASE = {"gen_ai.conversation.id": "conv-test", "gen_ai.provider.name": config.PROVIDER, "app.customer.id": "CUS-0042", "app.customer.name": "Test Customer"}
MODEL = config.model_for("TicketSpecialist")


@pytest.fixture
def spans(monkeypatch):
    exporter, tp = InMemorySpanExporter(), TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "tracer", lambda: tp.get_tracer("test"))
    monkeypatch.setenv("FAKECO_MODEL_SPEED", "0")

    async def no_faults(name):
        return None
    monkeypatch.setattr(faults, "get", no_faults)
    return exporter


def ticket_run(monkeypatch, result, question="Where does ticket TKT-7F3A9C21 stand?", **kw):
    """A TicketSpecialist run whose check_ticket tool returns `result` (a ToolResult)."""
    async def backend(name, args):
        return result
    monkeypatch.setattr(tools, "backend", backend)
    return asyncio.run(loop.run(tools.specialist("ticket-specialist"), [{"role": "user", "content": question}], BASE, **kw))


def by_kind(out):
    """{"invoke_agent": [...], "chat": [...], "execute_tool": [...], "POST": [...]}: the spans by the first word of their name."""
    d = collections.defaultdict(list)
    for s in out:
        d[s.name.split(" ")[0]].append(s)
    return d


def test_a_run_is_an_agent_span_with_its_model_calls_and_tool_calls_under_it(spans, monkeypatch):
    r = {"ticket_id": "TKT-7F3A9C21", "kind": "trade", "state": "completed"}
    res = ticket_run(monkeypatch, ToolResult(jd(r), data=r))
    assert res.outcome == "ok" and res.used == ["check_ticket"]
    out = spans.get_finished_spans()
    assert dict(collections.Counter(s.name for s in out)) == {"invoke_agent TicketSpecialist": 1, f"chat {MODEL}": 2, "execute_tool check_ticket": 1, "POST": 2}
    k = by_kind(out)
    agent, chats, (tool,), posts = k["invoke_agent"][0], k["chat"], k["execute_tool"], k["POST"]
    assert res.span_context.span_id == agent.context.span_id   # the evaluation records sit on the agent span
    assert agent.attributes["gen_ai.operation.name"] == "invoke_agent" and agent.attributes["gen_ai.request.model"] == MODEL
    assert agent.attributes["app.agent.outcome"] == "ok"
    for s in out:
        assert s.attributes["app.customer.id"] == "CUS-0042" and s.attributes["app.customer.name"] == "Test Customer"
        assert s.status.status_code != StatusCode.ERROR
    for s in [agent, *chats, tool]:
        assert s.attributes["gen_ai.conversation.id"] == "conv-test" and s.attributes["gen_ai.agent.name"] == "TicketSpecialist"
    for c in chats:
        a = c.attributes
        assert c.kind == SpanKind.CLIENT and c.parent.span_id == agent.context.span_id
        assert a["gen_ai.operation.name"] == "chat" and a["gen_ai.provider.name"] == config.PROVIDER
        assert a["gen_ai.request.model"] == a["gen_ai.response.model"] == MODEL and a["gen_ai.response.id"].startswith("msg_")
        assert a["gen_ai.usage.input_tokens"] > 0 and a["gen_ai.usage.output_tokens"] > 0
    assert sorted(tuple(c.attributes["gen_ai.response.finish_reasons"]) for c in chats) == [("end_turn",), ("tool_use",)]
    assert tool.parent.span_id == agent.context.span_id
    assert tool.attributes["gen_ai.operation.name"] == "execute_tool" and tool.attributes["gen_ai.tool.name"] == "check_ticket"
    assert tool.attributes["gen_ai.tool.call.id"].startswith("toolu_") and tool.attributes["app.tool.outcome"] == "ok"
    assert {p.parent.span_id for p in posts} == {c.context.span_id for c in chats}   # the provider's HTTP request is under its model call
    assert not any("gen_ai.conversation.id" in p.attributes for p in posts)


def test_a_tool_that_fails_fails_its_span_and_the_agent_still_answers(spans, monkeypatch):
    res = ticket_run(monkeypatch, ToolResult("NotFoundError: no ticket TKT-7F3A9C21", error=("NotFoundError", "no ticket TKT-7F3A9C21")))
    assert res.outcome == "ok" and "couldn't find" in res.answer
    k = by_kind(spans.get_finished_spans())
    (tool,), (agent,) = k["execute_tool"], k["invoke_agent"]
    assert tool.status.status_code == StatusCode.ERROR and tool.attributes["error.type"] == "NotFoundError"
    assert agent.status.status_code != StatusCode.ERROR and agent.attributes["app.agent.outcome"] == "ok"


def test_a_rejected_model_call_fails_its_chat_span_and_the_agent_span(spans, monkeypatch):
    res = ticket_run(monkeypatch, None, question="x" * 810_000)   # past the context window on the first call
    assert res.outcome == "context_overflow"
    k = by_kind(spans.get_finished_spans())
    assert {n: len(v) for n, v in k.items()} == {"invoke_agent": 1, "chat": 1, "POST": 1}
    for s in (k["invoke_agent"][0], k["chat"][0]):
        assert s.status.status_code == StatusCode.ERROR and s.attributes["error.type"] == "ContextWindowExceededError"
    assert "gen_ai.usage.input_tokens" not in k["chat"][0].attributes   # a rejected request uses no tokens
    assert k["POST"][0].attributes["http.response.status_code"] == 400


def test_a_model_call_that_hangs_until_the_caller_gives_up_ends_cancelled(spans, monkeypatch):
    async def go():
        task = asyncio.create_task(loop.run(tools.specialist("ticket-specialist"), [{"role": "user", "content": "Where is TKT-7F3A9C21?"}], BASE, stall=True))
        for _ in range(3):
            await asyncio.sleep(0)
        task.cancel()
        return await asyncio.gather(task, return_exceptions=True)
    (outcome,) = asyncio.run(go())
    assert isinstance(outcome, asyncio.CancelledError)
    k = by_kind(spans.get_finished_spans())
    assert {n: len(v) for n, v in k.items()} == {"invoke_agent": 1, "chat": 1}   # no HTTP request: the provider never answered
    for s in (k["invoke_agent"][0], k["chat"][0]):
        assert s.status.status_code == StatusCode.ERROR and s.attributes["error.type"] == "CancelledError"
