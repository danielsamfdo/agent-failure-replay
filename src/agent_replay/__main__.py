"""CLI: demo | inspect | taxonomy | replay | diff."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .demo import failing_run, fixed_run, replay_failing, run_demo
from .diff import diff_runs, format_diff
from .events import Run
from .replay import bisect_failure
from .taxonomy import category_counts, classify, one_line_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-replay",
                                     description="Record, replay, and classify multi-agent failures.")
    sub = parser.add_subparsers(dest="cmd")
    demo = sub.add_parser("demo", help="seeded failing run, replayed and bisected (default)")
    demo.add_argument("--write", metavar="DIR", help="also write demo JSONL recordings to DIR")
    for name, help_text in [
        ("inspect", "summarise a recording"),
        ("taxonomy", "one-line failure classification"),
        ("replay", "reproduce a recording step by step"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("file")
    p = sub.add_parser("diff", help="diff two recordings (before vs after a fix)")
    p.add_argument("before")
    p.add_argument("after")
    args = parser.parse_args(argv)

    if args.cmd in (None, "demo"):
        print(run_demo())
        if getattr(args, "write", None):
            out = Path(args.write)
            failing_run().save(out / "failing.jsonl")
            fixed_run().save(out / "fixed.jsonl")
            print(f"\nwrote {out / 'failing.jsonl'} and {out / 'fixed.jsonl'}")
        return 0

    if args.cmd == "diff":
        before, after = Run.load(args.before), Run.load(args.after)
        print(format_diff(before, after, diff_runs(before, after)))
        return 0

    run = Run.load(args.file)
    if args.cmd == "inspect":
        problems = run.validate()
        print(f"{run.run_id}: outcome={run.outcome} task={run.task!r}")
        print(f"events={len(run.events)} agents={', '.join(run.agents)} "
              f"tokens={run.total_tokens} cost=${run.total_cost_usd:.4f} "
              f"latency={run.total_latency_ms:.0f}ms")
        for e in run.events:
            mark = "ERR" if e.status == "error" else " ok"
            print(f"  seq {e.seq:>3} [{mark}] {e.agent}/{e.kind}/{e.name}"
                  + (f" — {e.error}" if e.error else ""))
        if problems:
            print("validation problems:", "; ".join(problems))
            return 1
        print(one_line_summary(run))
        return 0
    if args.cmd == "taxonomy":
        findings = classify(run)
        if not findings:
            print(one_line_summary(run))
            return 0
        for f in findings:
            print(f"[{f.category}] {f.one_line}")
        print("counts:", category_counts(run))
        seq, probes = bisect_failure(run)
        print(f"first failure seq {seq} (bisect, {probes} probes)")
        return 0
    if args.cmd == "replay":
        print(replay_failing(run))
        print(one_line_summary(run))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
