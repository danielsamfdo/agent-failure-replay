"""Agent Failure Replay: record multi-agent runs, replay exact failures,
classify them in one line."""
from .diff import RunDiff, diff_runs, format_diff
from .events import Event, Run
from .recorder import Recorder
from .replay import (
    Divergence,
    RecordedError,
    ReplayEngine,
    bisect_failure,
    first_failure_seq,
)
from .taxonomy import Finding, category_counts, classify, one_line_summary

__all__ = [
    "Event", "Run", "Recorder",
    "ReplayEngine", "Divergence", "RecordedError",
    "bisect_failure", "first_failure_seq",
    "Finding", "classify", "category_counts", "one_line_summary",
    "RunDiff", "diff_runs", "format_diff",
]
__version__ = "0.1.0"
