"""A whale's valuation: the portfolio specialist values every holding with one get_portfolio_breakdown call, however many assets the account holds,
and a model that asks for one valuation per asset is stopped at the limit and falls back to the breakdown. Also the markers of a flag change and the
service.version stamp. No database, no network, no waits."""
import asyncio, json

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from fakeco import api, config, db, faults, honeycomb, telemetry
from fakeco.agents import cards, loop, policies, tools
from fakeco.agents.loop import ToolResult
from fakeco.model import jd

ASSETS = [{"asset_id": f"AST-{i:06d}", "symbol": f"SYM{i}", "name": f"Symbol {i} Holdings"} for i in range(120)]
QUESTION = "Value every asset in account ACC-0058, one asset at a time, and report each valuation."
CASH = 250.0


async def fake_backend(name, args):
    """What portfolio-service answers: the shapes of backends/portfolio.py."""
    if name == "get_portfolio_breakdown":
        r = {"account_id": "ACC-0058", "positions": [{"symbol": a["symbol"], "asset_class": "Stocks", "quantity": 10, "price": 5.0, "market_value": 50.0} for a in ASSETS]
             + [{"symbol": "CASH", "asset_class": "Cash", "quantity": CASH, "price": 1.0, "market_value": CASH}]}
    elif name == "list_assets":
        r = {"account_id": args["account_id"], "assets": ASSETS}
    elif name == "get_asset_valuation":
        a = next(a for a in ASSETS if a["asset_id"] == args["asset_id"])
        r = {**a, "quantity": 10, "price": 5.0, "market_value": 50.0, "as_of": "2026-11-19", "closes": [{"date": f"2025-{d:05d}", "close": 5.0 + d / 1000} for d in range(300)]}
    elif name == "get_asset_positions":
        r = [{"asset": s, "position": 50.0} for s in args["assets"]]
    else:
        raise KeyError(name)
    return ToolResult(jd(r), data=r)


def whale_turn(monkeypatch, policy=None):
    """The result of a valuation run over 120 assets, and the tools the backend ran. policy: the scripted model of PortfolioSpecialist, when not its own."""
    monkeypatch.setenv("FAKECO_MODEL_SPEED", "0")
    ran = []

    async def backend(name, args):
        ran.append(name)
        return await fake_backend(name, args)
    monkeypatch.setattr(tools, "backend", backend)

    async def no_faults(name):
        return None
    monkeypatch.setattr(faults, "get", no_faults)
    if policy:
        monkeypatch.setitem(policies.POLICY, "PortfolioSpecialist", policy)
    quiet = TracerProvider()   # the run's spans go nowhere: test_loadgen reads every span of the global provider
    monkeypatch.setattr(telemetry, "tracer", lambda: quiet.get_tracer("test"))
    return asyncio.run(loop.run(tools.specialist("portfolio-specialist"), [{"role": "user", "content": QUESTION}], {})), ran


def test_a_whale_valuation_is_one_breakdown_call_even_when_asked_one_asset_at_a_time(monkeypatch):
    res, ran = whale_turn(monkeypatch)
    assert res.used == ran == ["get_portfolio_breakdown"] and res.outcome == "ok" and res.error is None
    assert res.answer == "All 120 assets are valued. Together they are worth $6,000.00, and your cash balance is $250.00."
    assert cards.from_answer(res.answer) == [{"type": "valuations", "count": 120, "total": 6000.0}]   # the tile of SPEC.md section 3.3


def per_asset(system, messages, tool_defs):
    """A model that ignores its prompt: it asks for a get_asset_valuation of every asset in one request, and then does what the specialist does."""
    done = policies.calls_made(messages)
    if not done:
        return [policies.call("list_assets", account_id="ACC-0058")]
    if len(done) == 1:
        return [policies.call("get_asset_valuation", account_id="ACC-0058", asset_id=a["asset_id"]) for a in json.loads(done[0]["result"])["assets"]]
    return policies.portfolio_specialist(system, messages, tool_defs)


def test_valuations_past_the_limit_do_not_run_and_the_specialist_falls_back_to_the_breakdown(monkeypatch):
    res, ran = whale_turn(monkeypatch, per_asset)
    assert ran == ["list_assets"] + ["get_asset_valuation"] * tools.VALUATION_LIMIT + ["get_portfolio_breakdown"]
    refused = [c for c in res.calls if c["error"] and c["error"].startswith("ToolLimitError")]
    assert len(refused) == len(ASSETS) - tools.VALUATION_LIMIT and all("get_portfolio_breakdown" in c["error"] for c in refused)
    assert res.outcome == "ok" and res.error is None   # no context overflow: the history holds 10 valuations, not 120
    assert res.answer == "All 120 assets are valued. Together they are worth $6,000.00, and your cash balance is $250.00."


def test_flag_changes_make_markers_that_name_nothing(monkeypatch):
    made = []

    async def marker(message, kind, start, end=None):
        made.append((message, kind))
    monkeypatch.setattr(honeycomb, "marker", marker)
    stored, was = [], telemetry.version()

    async def execute(sql, *args, **kw):
        stored.append(args[0].obj)
    monkeypatch.setattr(db, "execute", execute)
    for _ in range(2):   # on, then off
        asyncio.run(api.change_marker("venue_slow", 0))
    assert made == [("configuration change", "config")] * 2
    assert stored == [] and telemetry.version() == was


def test_spans_leave_with_the_current_service_version(monkeypatch):
    inner = InMemorySpanExporter()
    tp = TracerProvider(resource=telemetry.resource("svc"))
    tp.add_span_processor(SimpleSpanProcessor(telemetry.VersionStamp(inner)))
    monkeypatch.setattr(telemetry, "_version", config.VERSION)
    for v in (config.VERSION, "9c41ab0", "e07f3d2"):
        telemetry.set_version(v)
        with tp.get_tracer("t").start_as_current_span("x"):
            pass
    out = inner.get_finished_spans()
    assert [s.resource.attributes["service.version"] for s in out] == [config.VERSION, "9c41ab0", "e07f3d2"]
    assert {s.resource.attributes["service.name"] for s in out} == {"svc"}   # the rest of the resource stays
