"""Run/event model and JSONL persistence.

A recording is plain JSONL: one header line, then one event per line.
That format is deliberate — it diffs in git, greps in a terminal, and
survives being emailed to whoever has to debug the run.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

KINDS = {"llm", "tool", "handoff", "message", "check", "error"}
STATUSES = {"ok", "error", "skipped"}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


@dataclass
class Event:
    seq: int
    agent: str
    kind: str
    name: str
    status: str = "ok"
    input: Any = None
    output: Any = None
    error: str | None = None
    latency_ms: float | None = None
    tokens: int | None = None
    cost_usd: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown event kind {self.kind!r}; expected one of {sorted(KINDS)}")
        if self.status not in STATUSES:
            raise ValueError(f"unknown event status {self.status!r}; expected one of {sorted(STATUSES)}")
        if self.status == "error" and not self.error:
            self.error = "error (no message recorded)"

    @property
    def fingerprint(self) -> str:
        """Identity of the *call* (who/what/with-what), ignoring its result.

        Two events with the same fingerprint are the same call made twice —
        which is exactly what loop detection needs.
        """
        payload = _canonical([self.agent, self.kind, self.name, self.input])
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Event":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class Run:
    run_id: str
    task: str = ""
    outcome: str = "unknown"  # success | failed | unknown
    events: list[Event] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add(self, agent: str, kind: str, name: str, **kwargs: Any) -> Event:
        event = Event(seq=len(self.events), agent=agent, kind=kind, name=name, **kwargs)
        self.events.append(event)
        return event

    def validate(self) -> list[str]:
        problems: list[str] = []
        for i, event in enumerate(self.events):
            if event.seq != i:
                problems.append(f"event at position {i} has seq {event.seq}")
        if self.outcome not in {"success", "failed", "unknown"}:
            problems.append(f"unknown outcome {self.outcome!r}")
        return problems

    @property
    def total_cost_usd(self) -> float:
        return sum(e.cost_usd or 0.0 for e in self.events)

    @property
    def total_tokens(self) -> int:
        return sum(e.tokens or 0 for e in self.events)

    @property
    def total_latency_ms(self) -> float:
        return sum(e.latency_ms or 0.0 for e in self.events)

    @property
    def agents(self) -> list[str]:
        seen: list[str] = []
        for e in self.events:
            if e.agent not in seen:
                seen.append(e.agent)
        return seen

    def prefix(self, upto_seq: int) -> "Run":
        """The run as it looked after event ``upto_seq`` (inclusive)."""
        return Run(
            run_id=self.run_id,
            task=self.task,
            # A prefix has not finished, so it has no outcome yet — carrying
            # "failed" over would make every prefix look already-failed.
            outcome="unknown",
            events=list(self.events[: upto_seq + 1]),
            metadata=dict(self.metadata),
        )

    # -- persistence -----------------------------------------------------
    def to_jsonl(self) -> str:
        header = {
            "type": "run",
            "run_id": self.run_id,
            "task": self.task,
            "outcome": self.outcome,
            "metadata": self.metadata,
        }
        lines = [json.dumps(header, sort_keys=True)]
        lines += [json.dumps(e.to_dict(), sort_keys=True, default=str) for e in self.events]
        return "\n".join(lines) + "\n"

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_jsonl(), encoding="utf-8")
        return path

    @classmethod
    def from_lines(cls, lines: Iterable[str]) -> "Run":
        run: Run | None = None
        events: list[Event] = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            if data.get("type") == "run":
                run = cls(
                    run_id=data.get("run_id", "unknown"),
                    task=data.get("task", ""),
                    outcome=data.get("outcome", "unknown"),
                    metadata=data.get("metadata", {}),
                )
            else:
                events.append(Event.from_dict(data))
        if run is None:  # bare event stream, no header
            run = cls(run_id="unknown")
        run.events = events
        return run

    @classmethod
    def load(cls, path: str | Path) -> "Run":
        return cls.from_lines(Path(path).read_text(encoding="utf-8").splitlines())
