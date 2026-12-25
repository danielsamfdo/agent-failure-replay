import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_replay import (  # noqa: E402
    Divergence, RecordedError, ReplayEngine, Run,
    bisect_failure, diff_runs, first_failure_seq,
)
from agent_replay.__main__ import main  # noqa: E402
from agent_replay.demo import failing_run, fixed_run, run_demo  # noqa: E402


class TestReplay(unittest.TestCase):
    def test_expect_returns_recorded_output(self):
        engine = ReplayEngine(fixed_run())
        out = engine.expect("planner", "llm", "plan", input={"task": "vendors"})
        self.assertEqual(out["budget_usd"], 200)

    def test_recorded_error_reproduced(self):
        run = failing_run()
        engine = ReplayEngine(run)
        engine.expect("planner", "llm", "plan")
        engine.expect("planner", "handoff", "planner->researcher")
        with self.assertRaises(RecordedError):
            engine.expect("researcher", "tool", "search")

    def test_divergence_on_wrong_call(self):
        engine = ReplayEngine(fixed_run())
        with self.assertRaises(Divergence) as ctx:
            engine.expect("writer", "llm", "draft")
        self.assertEqual(ctx.exception.seq, 0)

    def test_divergence_on_wrong_input(self):
        engine = ReplayEngine(fixed_run())
        with self.assertRaises(Divergence):
            engine.expect("planner", "llm", "plan", input={"task": "other"})

    def test_divergence_past_end(self):
        engine = ReplayEngine(fixed_run())
        for e in list(fixed_run().events):
            try:
                engine.expect(e.agent, e.kind, e.name)
            except RecordedError:
                pass
        with self.assertRaises(Divergence):
            engine.expect("planner", "llm", "plan")

    def test_assert_exhausted(self):
        engine = ReplayEngine(fixed_run())
        with self.assertRaises(Divergence):
            engine.assert_exhausted()

    def test_step_walks_all(self):
        engine = ReplayEngine(fixed_run())
        seen = []
        while (e := engine.step()) is not None:
            seen.append(e.seq)
        self.assertEqual(seen, list(range(len(fixed_run().events))))


class TestBisect(unittest.TestCase):
    def test_first_failure_is_handoff(self):
        self.assertEqual(first_failure_seq(failing_run()), 1)

    def test_bisect_agrees_and_is_log(self):
        seq, probes = bisect_failure(failing_run())
        self.assertEqual(seq, 1)
        self.assertLessEqual(probes, 5)

    def test_bisect_clean_run(self):
        seq, _ = bisect_failure(fixed_run())
        self.assertIsNone(seq)

    def test_bisect_empty_run(self):
        self.assertEqual(bisect_failure(Run("empty")), (None, 0))


class TestDiff(unittest.TestCase):
    def test_identical(self):
        self.assertTrue(diff_runs(fixed_run(), fixed_run()).identical)

    def test_failing_vs_fixed_diverges_at_handoff(self):
        diff = diff_runs(failing_run(), fixed_run())
        self.assertFalse(diff.identical)
        self.assertEqual(diff.first_divergence_seq, 1)

    def test_diff_reports_status_change(self):
        diff = diff_runs(failing_run(), fixed_run())
        details = " ".join(c.detail for c in diff.changes)
        self.assertIn("status error -> ok", details)

    def test_diff_added_removed(self):
        a, b = Run("a"), Run("b")
        a.add("x", "llm", "one", output=1)
        b.add("x", "llm", "two", output=2)
        kinds = {c.kind for c in diff_runs(a, b).changes}
        self.assertEqual(kinds, {"added", "removed"})


class TestCliAndDemo(unittest.TestCase):
    def run_cli(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(argv)
        return code, buf.getvalue()

    def test_demo_runs_and_names_root_cause(self):
        out = run_demo()
        self.assertIn("handoff_loss", out)
        self.assertIn("budget_usd", out)
        self.assertIn("first failure at seq 1", out)

    def test_cli_demo_default(self):
        code, out = self.run_cli([])
        self.assertEqual(code, 0)
        self.assertIn("deterministic replay", out)

    def test_cli_write_inspect_taxonomy_replay_diff(self):
        with tempfile.TemporaryDirectory() as d:
            code, _ = self.run_cli(["demo", "--write", d])
            self.assertEqual(code, 0)
            failing = str(Path(d) / "failing.jsonl")
            fixed = str(Path(d) / "fixed.jsonl")
            for argv in (["inspect", failing], ["taxonomy", failing],
                         ["replay", failing], ["diff", failing, fixed]):
                code, out = self.run_cli(argv)
                self.assertEqual(code, 0, argv)
                self.assertTrue(out.strip(), argv)
            _, out = self.run_cli(["taxonomy", failing])
            self.assertIn("handoff_loss", out)


if __name__ == "__main__":
    unittest.main()
