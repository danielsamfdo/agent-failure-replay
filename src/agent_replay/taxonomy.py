"""One-line failure taxonomy: what broke, where, in a single sentence.

Rules are deterministic and inspect only the recording — no model call —
so the same recording always yields the same diagnosis, and the diagnosis
can be unit-tested like any other code.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .events import Run

CATEGORIES = (
    "handoff_loss", "unknown_tool", "timeout", "tool_error", "loop",
    "malformed_output", "context_overflow", "empty_response",
    "budget_exceeded", "check_failed", "goal_not_met",
)


@dataclass
class Finding:
    category: str
    seq: int
    agent: str
    one_line: str


def classify(run: Run) -> list[Finding]:
    findings: list[Finding] = []
    known_tools = set(run.metadata.get("known_tools", []))
    seen_calls: Counter[str] = Counter()
    loop_reported: set[str] = set()

    for e in run.events:
        error = (e.error or "").lower()
        dropped = e.metadata.get("dropped_fields") or []
        if e.kind == "handoff" and dropped:
            findings.append(Finding(
                "handoff_loss", e.seq, e.agent,
                f"seq {e.seq}: handoff {e.name} dropped {', '.join(dropped)} "
                f"— downstream agent never saw it"))
        if e.kind == "tool" and known_tools and e.name not in known_tools:
            findings.append(Finding(
                "unknown_tool", e.seq, e.agent,
                f"seq {e.seq}: {e.agent} called unknown tool {e.name!r} "
                f"(known: {', '.join(sorted(known_tools))})"))
        elif "unknown tool" in error or "no such tool" in error:
            findings.append(Finding(
                "unknown_tool", e.seq, e.agent,
                f"seq {e.seq}: {e.agent} called unknown tool {e.name!r}"))
        if "context" in error and ("overflow" in error or "too long" in error or "limit" in error):
            findings.append(Finding(
                "context_overflow", e.seq, e.agent,
                f"seq {e.seq}: {e.agent} exceeded the context window at {e.name}"))
        elif "timeout" in error or "timed out" in error:
            findings.append(Finding(
                "timeout", e.seq, e.agent,
                f"seq {e.seq}: {e.agent}'s {e.kind} {e.name} timed out"))
        elif e.kind == "tool" and e.status == "error":
            findings.append(Finding(
                "tool_error", e.seq, e.agent,
                f"seq {e.seq}: tool {e.name} failed for {e.agent}: {e.error}"))
        if e.metadata.get("schema_valid") is False or (
            e.kind == "llm" and e.status == "error"
            and ("json" in error or "schema" in error or "parse" in error)
        ):
            findings.append(Finding(
                "malformed_output", e.seq, e.agent,
                f"seq {e.seq}: {e.agent} produced malformed output at {e.name} "
                f"that failed schema/parse validation"))
        if e.kind == "llm" and e.status == "ok" and e.output in (None, "", [], {}):
            findings.append(Finding(
                "empty_response", e.seq, e.agent,
                f"seq {e.seq}: {e.agent} returned an empty response at {e.name}"))
        if e.kind == "check" and e.status == "error":
            findings.append(Finding(
                "check_failed", e.seq, e.agent,
                f"seq {e.seq}: check {e.name} failed for {e.agent}"))

        seen_calls[e.fingerprint] += 1
        if seen_calls[e.fingerprint] >= 3 and e.fingerprint not in loop_reported:
            loop_reported.add(e.fingerprint)
            findings.append(Finding(
                "loop", e.seq, e.agent,
                f"seq {e.seq}: {e.agent} made the identical {e.kind} call "
                f"{e.name} 3+ times with the same input — loop, not progress"))

    budget = run.metadata.get("budget_usd")
    if budget is not None and run.total_cost_usd > float(budget):
        findings.append(Finding(
            "budget_exceeded", run.events[-1].seq if run.events else 0, "-",
            f"run cost ${run.total_cost_usd:.4f} exceeded budget ${float(budget):.4f}"))
    token_budget = run.metadata.get("token_budget")
    if token_budget is not None and run.total_tokens > int(token_budget):
        findings.append(Finding(
            "budget_exceeded", run.events[-1].seq if run.events else 0, "-",
            f"run used {run.total_tokens} tokens, over the {int(token_budget)} token budget"))

    findings.sort(key=lambda f: f.seq)
    if run.outcome == "failed" and not findings:
        findings.append(Finding(
            "goal_not_met", run.events[-1].seq if run.events else 0, "-",
            "run failed with no recorded error — the goal simply was not met; "
            "add a check event where success is decided"))
    return findings


def one_line_summary(run: Run) -> str:
    findings = classify(run)
    if not findings:
        return f"{run.run_id}: {run.outcome}, {len(run.events)} events, no failure found"
    first = findings[0]
    extra = f" (+{len(findings) - 1} more)" if len(findings) > 1 else ""
    return f"{run.run_id}: {first.category} — {first.one_line}{extra}"


def category_counts(run: Run) -> dict[str, int]:
    return dict(Counter(f.category for f in classify(run)))
