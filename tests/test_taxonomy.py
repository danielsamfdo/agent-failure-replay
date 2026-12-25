import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_replay import Run, category_counts, classify, one_line_summary  # noqa: E402
from agent_replay.demo import failing_run, fixed_run  # noqa: E402


def cats(run):
    return [f.category for f in classify(run)]


class TestTaxonomy(unittest.TestCase):
    def test_demo_first_finding_is_handoff_loss(self):
        findings = classify(failing_run())
        self.assertEqual(findings[0].category, "handoff_loss")
        self.assertEqual(findings[0].seq, 1)
        self.assertIn("budget_usd", findings[0].one_line)

    def test_demo_categories(self):
        found = cats(failing_run())
        for expected in ("handoff_loss", "timeout", "loop", "malformed_output", "check_failed"):
            self.assertIn(expected, found)

    def test_fixed_run_clean(self):
        self.assertEqual(classify(fixed_run()), [])
        self.assertIn("no failure", one_line_summary(fixed_run()))

    def test_loop_needs_three_identical(self):
        run = Run("r", outcome="failed")
        for _ in range(2):
            run.add("a", "tool", "search", input={"q": 1}, output=[])
        self.assertNotIn("loop", cats(run))
        run.add("a", "tool", "search", input={"q": 1}, output=[])
        self.assertIn("loop", cats(run))

    def test_loop_not_triggered_by_different_inputs(self):
        run = Run("r", outcome="failed")
        for i in range(4):
            run.add("a", "tool", "search", input={"q": i}, output=[])
        self.assertNotIn("loop", cats(run))

    def test_unknown_tool_via_known_list(self):
        run = Run("r", outcome="failed", metadata={"known_tools": ["search"]})
        run.add("a", "tool", "teleport", input={})
        self.assertIn("unknown_tool", cats(run))

    def test_tool_error(self):
        run = Run("r", outcome="failed")
        run.add("a", "tool", "search", status="error", error="HTTP 500")
        self.assertEqual(cats(run), ["tool_error"])

    def test_context_overflow_beats_generic(self):
        run = Run("r", outcome="failed")
        run.add("a", "llm", "plan", status="error",
                error="context length limit exceeded")
        self.assertIn("context_overflow", cats(run))

    def test_empty_response(self):
        run = Run("r", outcome="failed")
        run.add("a", "llm", "draft", output="")
        self.assertIn("empty_response", cats(run))

    def test_budget_exceeded(self):
        run = Run("r", outcome="success", metadata={"budget_usd": 0.01})
        run.add("a", "llm", "x", output="y", cost_usd=0.02)
        self.assertIn("budget_exceeded", cats(run))

    def test_token_budget_exceeded(self):
        run = Run("r", outcome="success", metadata={"token_budget": 100})
        run.add("a", "llm", "x", output="y", tokens=101)
        self.assertIn("budget_exceeded", cats(run))

    def test_goal_not_met_when_silent_failure(self):
        run = Run("r", outcome="failed")
        run.add("a", "llm", "x", output="looks fine")
        self.assertEqual(cats(run), ["goal_not_met"])

    def test_one_line_summary_names_first_category(self):
        self.assertIn("handoff_loss", one_line_summary(failing_run()))

    def test_category_counts(self):
        counts = category_counts(failing_run())
        self.assertEqual(counts["timeout"], 3)
        self.assertEqual(counts["loop"], 1)


if __name__ == "__main__":
    unittest.main()
