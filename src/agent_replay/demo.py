"""Seeded demo: a 3-agent run that fails, replayed and bisected offline.

No API key, no network, no randomness — the same output every run.
The story: the planner hands off to the researcher but drops the budget
constraint; the researcher's search times out; it retries the identical
call three times; the writer then emits malformed JSON. The visible
failure is the writer. The first failure is the handoff.
"""
from __future__ import annotations

from .diff import diff_runs, format_diff
from .events import Run
from .recorder import Recorder
from .replay import RecordedError, ReplayEngine, bisect_failure, first_failure_seq
from .taxonomy import classify, one_line_summary

KNOWN_TOOLS = ["search", "fetch_page", "calculator"]


def failing_run() -> Run:
    rec = Recorder("demo-failing", task="summarise vendors under budget",
                   known_tools=KNOWN_TOOLS, budget_usd=0.50)
    rec.event("planner", "llm", "plan", input={"task": "vendors"},
              output={"steps": ["search", "summarise"], "budget_usd": 200},
              tokens=420, cost_usd=0.012)
    # The bug: budget_usd does not survive the handoff.
    rec.handoff("planner", "researcher", {"steps": ["search", "summarise"]},
                expected_fields=["steps", "budget_usd"])
    for _ in range(3):  # identical retry, no backoff, no new input
        rec.event("researcher", "tool", "search", status="error",
                  input={"query": "vendors under budget"},
                  error="TimeoutError: search timed out after 30s",
                  latency_ms=30000, cost_usd=0.002)
    rec.handoff("researcher", "writer", {"findings": []},
                expected_fields=["findings"])
    rec.event("writer", "llm", "draft", input={"findings": []},
              output="{summary: 'no vendors found',}",  # not JSON
              tokens=610, cost_usd=0.018,
              metadata={"schema_valid": False})
    rec.check("writer", "valid_json", passed=False)
    return rec.finish("failed")


def fixed_run() -> Run:
    rec = Recorder("demo-fixed", task="summarise vendors under budget",
                   known_tools=KNOWN_TOOLS, budget_usd=0.50)
    rec.event("planner", "llm", "plan", input={"task": "vendors"},
              output={"steps": ["search", "summarise"], "budget_usd": 200},
              tokens=420, cost_usd=0.012)
    rec.handoff("planner", "researcher",
                {"steps": ["search", "summarise"], "budget_usd": 200},
                expected_fields=["steps", "budget_usd"])
    rec.event("researcher", "tool", "search",
              input={"query": "vendors under $200"},
              output={"results": ["acme", "globex"]}, latency_ms=840, cost_usd=0.002)
    rec.handoff("researcher", "writer", {"findings": ["acme", "globex"]},
                expected_fields=["findings"])
    rec.event("writer", "llm", "draft", input={"findings": ["acme", "globex"]},
              output='{"summary": "acme and globex fit the budget"}',
              tokens=540, cost_usd=0.016, metadata={"schema_valid": True})
    rec.check("writer", "valid_json", passed=True)
    return rec.finish("success")


def replay_failing(run: Run) -> str:
    """Drive the recorded calls through the replay engine, as agent code would."""
    engine = ReplayEngine(run)
    reproduced: list[str] = []
    for event in list(run.events):
        try:
            engine.expect(event.agent, event.kind, event.name, input=event.input)
            reproduced.append(f"seq {event.seq} {event.agent}/{event.kind}/{event.name}: ok")
        except RecordedError as exc:
            reproduced.append(
                f"seq {event.seq} {event.agent}/{event.kind}/{event.name}: "
                f"recorded error reproduced ({exc})")
    engine.assert_exhausted()
    return "\n".join(reproduced)


def run_demo() -> str:
    bad, good = failing_run(), fixed_run()
    lines = [
        "== recorded run ==",
        f"{bad.run_id}: outcome={bad.outcome} events={len(bad.events)} "
        f"agents={', '.join(bad.agents)} cost=${bad.total_cost_usd:.4f}",
        "",
        "== one-line taxonomy (every finding, in order) ==",
    ]
    lines += [f"  [{f.category}] {f.one_line}" for f in classify(bad)]
    lines += ["", one_line_summary(bad), ""]
    seq, probes = bisect_failure(bad)
    lines += [
        "== bisect ==",
        f"first failure at seq {first_failure_seq(bad)} "
        f"(bisect found seq {seq} in {probes} probes) — the writer's malformed "
        f"JSON at seq 6 is the symptom; the dropped budget at seq 1 is the cause",
        "",
        "== deterministic replay (no API key, no network) ==",
        replay_failing(bad),
        "",
        "== diff: failing vs fixed ==",
        format_diff(bad, good, diff_runs(bad, good)),
        "",
        one_line_summary(good),
    ]
    return "\n".join(lines)
