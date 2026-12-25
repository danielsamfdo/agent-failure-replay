"""Deterministic replay and failure bisection.

Replay stubs every llm/tool call from the recording: your agent code runs
again, but the outside world answers exactly as it did the first time.
If the code now makes a *different* call than recorded, that is a
divergence — reported at the exact step, not discovered three agents later.
"""
from __future__ import annotations

from typing import Any, Callable

from .events import Event, Run
from .taxonomy import classify


class Divergence(Exception):
    """Replayed code departed from the recording."""

    def __init__(self, seq: int, expected: str, got: str) -> None:
        self.seq, self.expected, self.got = seq, expected, got
        super().__init__(f"divergence at seq {seq}: recorded {expected}, replay made {got}")


class RecordedError(Exception):
    """The recording says this call failed; replay reproduces that failure."""


class ReplayEngine:
    def __init__(self, run: Run) -> None:
        self.run = run
        self.cursor = 0
        self.replayed: list[Event] = []

    @property
    def remaining(self) -> int:
        return len(self.run.events) - self.cursor

    def expect(self, agent: str, kind: str, name: str, input: Any = None) -> Any:
        """Assert the next recorded event is this call; return its output.

        Raises Divergence on any mismatch, RecordedError if the recorded
        call failed (so retry/fallback logic replays faithfully).
        """
        if self.cursor >= len(self.run.events):
            raise Divergence(self.cursor, "<end of recording>", f"{agent}/{kind}/{name}")
        event = self.run.events[self.cursor]
        got = f"{agent}/{kind}/{name}"
        expected = f"{event.agent}/{event.kind}/{event.name}"
        if (agent, kind, name) != (event.agent, event.kind, event.name):
            raise Divergence(event.seq, expected, got)
        if input is not None and input != event.input:
            raise Divergence(event.seq, f"{expected} input={event.input!r}",
                             f"{got} input={input!r}")
        self.cursor += 1
        self.replayed.append(event)
        if event.status == "error":
            raise RecordedError(event.error or f"{expected} failed")
        return event.output

    def step(self) -> Event | None:
        """Walk the recording one event at a time (for inspection UIs)."""
        if self.cursor >= len(self.run.events):
            return None
        event = self.run.events[self.cursor]
        self.cursor += 1
        self.replayed.append(event)
        return event

    def assert_exhausted(self) -> None:
        if self.remaining:
            nxt = self.run.events[self.cursor]
            raise Divergence(nxt.seq, f"{nxt.agent}/{nxt.kind}/{nxt.name}",
                             "<replay ended early>")


def first_failure_seq(run: Run) -> int | None:
    findings = classify(run)
    if findings:
        return findings[0].seq
    for e in run.events:
        if e.status == "error":
            return e.seq
    return None


def bisect_failure(
    run: Run,
    predicate: Callable[[Run], bool] | None = None,
) -> tuple[int | None, int]:
    """Binary-search the earliest prefix that already contains the failure.

    ``predicate(prefix)`` must be monotonic (once true, stays true) — the
    default, "prefix contains a taxonomy finding", is. Returns
    (seq, probes); seq is None when no prefix fails.
    """
    if predicate is None:
        predicate = lambda prefix: bool(classify(prefix))  # noqa: E731
    if not run.events:
        return None, 0
    probes = 0
    probes += 1
    if not predicate(run):
        return None, probes
    lo, hi = 0, len(run.events) - 1  # invariant: prefix(hi) fails
    while lo < hi:
        mid = (lo + hi) // 2
        probes += 1
        if predicate(run.prefix(mid)):
            hi = mid
        else:
            lo = mid + 1
    return lo, probes
