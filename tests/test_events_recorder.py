import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_replay import Event, Recorder, Run  # noqa: E402


class TestEvents(unittest.TestCase):
    def test_fingerprint_same_call_same_hash(self):
        a = Event(0, "r", "tool", "search", input={"q": 1})
        b = Event(5, "r", "tool", "search", input={"q": 1}, status="error", error="x")
        self.assertEqual(a.fingerprint, b.fingerprint)

    def test_fingerprint_differs_on_input(self):
        a = Event(0, "r", "tool", "search", input={"q": 1})
        b = Event(0, "r", "tool", "search", input={"q": 2})
        self.assertNotEqual(a.fingerprint, b.fingerprint)

    def test_bad_kind_rejected(self):
        with self.assertRaises(ValueError):
            Event(0, "r", "telepathy", "x")

    def test_error_status_gets_message(self):
        self.assertTrue(Event(0, "r", "tool", "x", status="error").error)

    def test_roundtrip_jsonl(self):
        run = Run("r1", task="t", outcome="failed", metadata={"budget_usd": 1})
        run.add("a", "llm", "plan", output={"x": 1}, tokens=10, cost_usd=0.5)
        run.add("a", "tool", "search", status="error", error="boom")
        loaded = Run.from_lines(run.to_jsonl().splitlines())
        self.assertEqual(loaded.run_id, "r1")
        self.assertEqual(loaded.outcome, "failed")
        self.assertEqual(len(loaded.events), 2)
        self.assertEqual(loaded.events[1].error, "boom")
        self.assertEqual(loaded.total_tokens, 10)
        self.assertAlmostEqual(loaded.total_cost_usd, 0.5)

    def test_bare_event_stream_loads(self):
        lines = [json.dumps({"seq": 0, "agent": "a", "kind": "llm", "name": "x"})]
        self.assertEqual(len(Run.from_lines(lines).events), 1)

    def test_save_load_file(self):
        run = Run("r2")
        run.add("a", "llm", "x", output="hi")
        with tempfile.TemporaryDirectory() as d:
            path = run.save(Path(d) / "sub" / "run.jsonl")
            self.assertEqual(Run.load(path).events[0].output, "hi")

    def test_validate_flags_seq_gap(self):
        run = Run("r3")
        run.events.append(Event(7, "a", "llm", "x"))
        self.assertTrue(run.validate())

    def test_prefix(self):
        run = Run("r4")
        for i in range(4):
            run.add("a", "llm", f"s{i}")
        self.assertEqual(len(run.prefix(1).events), 2)

    def test_agents_in_order(self):
        run = Run("r5")
        run.add("planner", "llm", "p"); run.add("writer", "llm", "w"); run.add("planner", "llm", "p2")
        self.assertEqual(run.agents, ["planner", "writer"])


class TestRecorder(unittest.TestCase):
    def test_call_records_success_and_returns(self):
        rec = Recorder("r")
        self.assertEqual(rec.tool("a", "add", lambda x: x + 1, 1, record_input=1), 2)
        self.assertEqual(rec.run.events[0].status, "ok")
        self.assertEqual(rec.run.events[0].output, 2)

    def test_call_records_error_and_reraises(self):
        rec = Recorder("r")
        def boom():
            raise TimeoutError("slow")
        with self.assertRaises(TimeoutError):
            rec.tool("a", "search", boom)
        e = rec.run.events[0]
        self.assertEqual(e.status, "error")
        self.assertIn("TimeoutError", e.error)

    def test_handoff_records_dropped_fields(self):
        rec = Recorder("r")
        e = rec.handoff("planner", "researcher", {"steps": []},
                        expected_fields=["steps", "budget_usd"])
        self.assertEqual(e.metadata["dropped_fields"], ["budget_usd"])

    def test_handoff_complete_no_drop(self):
        rec = Recorder("r")
        e = rec.handoff("a", "b", {"x": 1}, expected_fields=["x"])
        self.assertEqual(e.metadata["dropped_fields"], [])

    def test_check_and_finish(self):
        rec = Recorder("r")
        rec.check("w", "valid_json", passed=False)
        run = rec.finish("failed")
        self.assertEqual(run.outcome, "failed")
        self.assertEqual(run.events[0].status, "error")


if __name__ == "__main__":
    unittest.main()
