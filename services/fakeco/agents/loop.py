"""The agent loop: model call, tool calls, model call, until the model answers. The tools one model call asked for run side by side.

A run is traced with the spans of the OpenTelemetry GenAI semantic conventions: `invoke_agent <Agent>` for the run, and under it `chat <model>` for
each model call (model.create makes it) and `execute_tool <tool>` for each tool call. Every one of them carries what is known about the run (`base`:
the conversation and the customer). A tool span also records the tool's arguments and result, redacted (content.py).
"""
import asyncio, contextlib, dataclasses, logging, time

from .. import config, content, model, telemetry
from . import policies

log = logging.getLogger("fakeco.agents")
PRIORITY = ["ok", "error", "tool_timeout_recovered", "context_overflow", "agent_bug"]   # the worst outcome of a turn wins
MAX_CYCLES = 40
BUG_ANSWER = ("I couldn't total your positions. An unexpected error ({type}: {message}) happened in my own code after the portfolio data came back, "
              "so I have no figures to give you.")
FAILED_ANSWER = "Sorry, I ran into a problem and couldn't finish that. Please try again later."   # the Concierge's own call can fail too: nothing about how


def worst(*outcomes):
    return max(outcomes, key=PRIORITY.index)


@dataclasses.dataclass
class ToolResult:
    text: str                       # what the model reads
    error: tuple = None             # (type, message) when the tool failed
    outcome: str = "ok"
    cards: list = dataclasses.field(default_factory=list)
    data: object = None             # the backend's JSON, for the agent's own code
    calls: list = dataclasses.field(default_factory=list)   # the tool calls a specialist made (ask tools)


@dataclasses.dataclass
class Agent:
    name: str
    system: str
    tools: list                     # tool definitions (Messages API)
    execute: object                 # async (tool name, arguments) -> ToolResult
    after_tools: object = None      # the agent's own code on a tool result: (tool name, ToolResult) -> ToolResult; a bug in it is an agent bug
    limits: dict = None             # tool name -> (most calls in one run, the tool the model is told to call instead)


@dataclasses.dataclass
class Result:
    answer: str = ""
    cards: list = dataclasses.field(default_factory=list)
    outcome: str = "ok"
    error: tuple = None             # (type, message) when the agent itself failed
    calls: list = dataclasses.field(default_factory=list)   # [{"agent", "tool", "arguments", "result", "error"}], for the support transcript
    used: list = dataclasses.field(default_factory=list)    # names of the tools this agent called
    seen: list = dataclasses.field(default_factory=list)    # the text of every tool result this agent read
    span_context: object = None     # the span of this run (invoke_agent <Agent>); the evaluation records sit on it
    started_at: int = None          # when this run started and ended (Unix ns); the evaluation records are stamped with the end
    ended_at: int = None


@contextlib.contextmanager
def _span(name, attributes):
    """A span of the loop. An exception that leaves it, a cancellation too, ends it failed; the failures the loop handles are marked where they happen."""
    with telemetry.tracer().start_as_current_span(name, attributes=attributes, record_exception=False, set_status_on_exception=False) as sp:
        try:
            yield sp
        except asyncio.CancelledError:   # the caller stopped waiting (it hung up, or gave up on a call that hangs)
            telemetry.fail(sp, "CancelledError", "cancelled before it finished")
            raise
        except Exception as e:
            telemetry.fail(sp, type(e).__name__, str(e))
            raise


def _limited(agent):
    """The agent of one run, with agent.limits: a call past its tool's limit does not run, and the model is told which tool to call instead."""
    if not agent.limits:
        return agent
    made = {}

    async def execute(name, args):
        made[name] = made.get(name, 0) + 1   # counted before the call runs, so the calls of one model request count in their order
        most, instead = agent.limits.get(name, (None, None))
        if most is not None and made[name] > most:
            message = f"{name} is limited to {most} calls in one run; call {instead} instead"
            return ToolResult(f"ToolLimitError: {message}", error=("ToolLimitError", message))
        return await agent.execute(name, args)
    return dataclasses.replace(agent, execute=execute)


async def _tool(agent, use, base):
    name, args = use["name"], use["input"]
    with _span(f"execute_tool {name}", {**base, "gen_ai.operation.name": "execute_tool", "gen_ai.agent.name": agent.name, "gen_ai.tool.name": name,
                                         "gen_ai.tool.call.id": use["id"], "gen_ai.tool.type": "function"}) as sp:
        content.set_value(sp, "gen_ai.tool.call.arguments", args, base)
        try:
            r = await agent.execute(name, args)
        except asyncio.CancelledError:
            raise
        except Exception as e:   # the tool code itself broke; the model is told, as with any failed tool
            log.exception("tool %s of %s failed", name, agent.name)
            r = ToolResult(f"{type(e).__name__}: {e}", error=(type(e).__name__, str(e)), outcome="error")
        if r.error:   # what the model is told: a failure (5xx, timeout), or an answer such as "no such trade" (4xx; its outcome stays ok)
            telemetry.fail(sp, *r.error)
        content.set_value(sp, "gen_ai.tool.call.result", r.text, base)   # what the tool returned; the model may read less (after_tools)
        sp.set_attribute("app.tool.outcome", r.outcome)
        return r


async def run(agent, messages, base, *, system=None, stall=False, attrs=None, on_start=None):
    """One agent run for the newest message of `messages`, as the span `invoke_agent <Agent>`. base: what is known about the run (the conversation,
    the customer), for every span of the run; attrs: for the agent span only (the prompt version). on_start: called with the agent span, as soon as
    it starts."""
    system, agent = system or agent.system, _limited(agent)
    res, msgs, cycles = Result(), list(messages), 0
    with _span(f"invoke_agent {agent.name}", {"gen_ai.provider.name": config.PROVIDER, **base, **(attrs or {}), "gen_ai.operation.name": "invoke_agent",
                                               "gen_ai.agent.name": agent.name, "gen_ai.request.model": config.model_for(agent.name)}) as sp:
        res.span_context, res.started_at = sp.get_span_context(), time.time_ns()
        if on_start:
            on_start(sp)
        while not res.answer and cycles < MAX_CYCLES:
            cycles += 1
            try:
                reply = await model.create(agent.name, system, msgs, agent.tools, policies.POLICY[agent.name], stall=stall and cycles == 1, attrs=base)
            except model.ModelError as e:   # the provider rejected the request: the run fails, and says so in its answer
                overflow = e.error_type == "ContextWindowExceededError"
                res.error, res.outcome, res.cards = (e.error_type, str(e)), worst(res.outcome, "context_overflow" if overflow else "error"), []
                res.answer = policies.overflow_answer(msgs) if overflow and agent.name != "Concierge" else FAILED_ANSWER
                telemetry.fail(sp, e.error_type, str(e))
                break
            msgs.append({"role": "assistant", "content": reply["content"]})
            uses = [b for b in reply["content"] if b["type"] == "tool_use"]
            if not uses:
                res.answer = "\n".join(b["text"] for b in reply["content"] if b["type"] == "text")
                break
            results = await asyncio.gather(*(_tool(agent, u, base) for u in uses))
            for u, r in zip(uses, results):
                res.used.append(u["name"])
                res.calls.append({"agent": agent.name, "tool": u["name"], "arguments": u["input"], "result": r.text[:2000], "error": r.text[:500] if r.error else None})
                res.calls += r.calls
                res.outcome = worst(res.outcome, r.outcome)
            if agent.after_tools:
                try:
                    results = [r if r.error else agent.after_tools(u["name"], r) for u, r in zip(uses, results)]
                except Exception as e:
                    # a bug in the agent's own code. No further model call is made; the agent answers with the failure.
                    log.exception("the code of %s failed after its tools", agent.name)
                    res.outcome, res.cards = "agent_bug", []
                    res.answer = BUG_ANSWER.format(type=type(e).__name__, message=e)
                    telemetry.fail(sp, type(e).__name__, str(e))
                    break
            res.cards = [c for r in results if not r.error for c in r.cards]   # the cards of the newest tool results
            res.seen += [r.text for r in results]
            msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": u["id"], "content": r.text, **({"is_error": True} if r.error else {})}
                                                     for u, r in zip(uses, results)]})
        if not res.answer:
            res.answer, res.outcome = FAILED_ANSWER, worst(res.outcome, "error")
            telemetry.fail(sp, "MaxCyclesExceededError", f"no answer after {cycles} model calls")
        sp.set_attribute("app.agent.outcome", res.outcome)
        res.ended_at = time.time_ns()
    return res
