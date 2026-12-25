"""Record a live multi-agent run with three lines of instrumentation."""
from __future__ import annotations

import time
from typing import Any, Callable, TypeVar

from .events import Event, Run

T = TypeVar("T")


class Recorder:
    """Wraps llm/tool calls and handoffs, appending events to a Run.

    The recorder never swallows exceptions by default: it records the
    failure, then re-raises, so recording cannot change program behaviour.
    """

    def __init__(self, run_id: str, task: str = "", **metadata: Any) -> None:
        self.run = Run(run_id=run_id, task=task, metadata=dict(metadata))

    def event(self, agent: str, kind: str, name: str, **kwargs: Any) -> Event:
        return self.run.add(agent, kind, name, **kwargs)

    def call(
        self,
        agent: str,
        kind: str,
        name: str,
        fn: Callable[..., T],
        *args: Any,
        record_input: Any = None,
        **fn_kwargs: Any,
    ) -> T:
        start = time.perf_counter()
        try:
            result = fn(*args, **fn_kwargs)
        except Exception as exc:  # record, then re-raise unchanged
            self.run.add(
                agent, kind, name, status="error", input=record_input,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=(time.perf_counter() - start) * 1000,
            )
            raise
        self.run.add(
            agent, kind, name, status="ok", input=record_input, output=result,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        return result

    def llm(self, agent: str, name: str, fn: Callable[..., T], *args: Any, **kw: Any) -> T:
        return self.call(agent, "llm", name, fn, *args, **kw)

    def tool(self, agent: str, name: str, fn: Callable[..., T], *args: Any, **kw: Any) -> T:
        return self.call(agent, "tool", name, fn, *args, **kw)

    def handoff(
        self,
        from_agent: str,
        to_agent: str,
        payload: Any,
        *,
        expected_fields: list[str] | None = None,
    ) -> Event:
        """Record an agent-to-agent handoff.

        If ``expected_fields`` names keys the receiver needs and the payload
        is a dict missing some of them, the loss is recorded on the event —
        that is what lets the taxonomy call it handoff_loss instead of
        blaming the downstream agent.
        """
        dropped: list[str] = []
        if expected_fields and isinstance(payload, dict):
            dropped = [f for f in expected_fields if f not in payload]
        return self.run.add(
            from_agent, "handoff", f"{from_agent}->{to_agent}",
            input=payload,
            metadata={"to": to_agent, "dropped_fields": dropped},
        )

    def check(self, agent: str, name: str, passed: bool, detail: Any = None) -> Event:
        return self.run.add(
            agent, "check", name,
            status="ok" if passed else "error",
            output=detail,
            error=None if passed else f"check failed: {name}",
        )

    def finish(self, outcome: str) -> Run:
        self.run.outcome = outcome
        return self.run
