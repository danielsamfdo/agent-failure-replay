"""Diff two recordings: the failing run vs the run after your fix."""
from __future__ import annotations

from dataclasses import dataclass, field

from .events import Event, Run


@dataclass
class Change:
    kind: str  # added | removed | changed
    key: str
    detail: str


@dataclass
class RunDiff:
    changes: list[Change] = field(default_factory=list)
    first_divergence_seq: int | None = None

    @property
    def identical(self) -> bool:
        return not self.changes


def _keyed(run: Run) -> dict[str, Event]:
    """Align by (agent, kind, name, occurrence) so retries line up."""
    counts: dict[tuple[str, str, str], int] = {}
    out: dict[str, Event] = {}
    for e in run.events:
        base = (e.agent, e.kind, e.name)
        counts[base] = counts.get(base, 0) + 1
        out[f"{e.agent}/{e.kind}/{e.name}#{counts[base]}"] = e
    return out


def diff_runs(before: Run, after: Run) -> RunDiff:
    a, b = _keyed(before), _keyed(after)
    diff = RunDiff()
    for key in sorted(set(a) | set(b), key=lambda k: (b.get(k) or a[k]).seq):
        if key not in a:
            diff.changes.append(Change("added", key, f"only in {after.run_id} (seq {b[key].seq})"))
        elif key not in b:
            diff.changes.append(Change("removed", key, f"only in {before.run_id} (seq {a[key].seq})"))
        else:
            ea, eb = a[key], b[key]
            diffs = []
            if ea.status != eb.status:
                diffs.append(f"status {ea.status} -> {eb.status}")
            if ea.input != eb.input:
                diffs.append(f"input {ea.input!r} -> {eb.input!r}")
            if ea.output != eb.output:
                diffs.append(f"output {ea.output!r} -> {eb.output!r}")
            if ea.error != eb.error:
                diffs.append(f"error {ea.error!r} -> {eb.error!r}")
            if diffs:
                diff.changes.append(Change("changed", key, "; ".join(diffs)))
    # First position where the two event streams stop agreeing.
    for ea, eb in zip(before.events, after.events):
        if (ea.agent, ea.kind, ea.name, ea.input, ea.status) != (
            eb.agent, eb.kind, eb.name, eb.input, eb.status
        ):
            diff.first_divergence_seq = eb.seq
            break
    else:
        if len(before.events) != len(after.events):
            diff.first_divergence_seq = min(len(before.events), len(after.events))
    return diff


def format_diff(before: Run, after: Run, diff: RunDiff) -> str:
    lines = [
        f"diff {before.run_id} ({before.outcome}, {len(before.events)} events) -> "
        f"{after.run_id} ({after.outcome}, {len(after.events)} events)",
        f"first divergence at seq: {diff.first_divergence_seq}",
    ]
    if diff.identical:
        lines.append("no differences")
    for c in diff.changes:
        lines.append(f"  {c.kind:7s} {c.key}: {c.detail}")
    return "\n".join(lines)
