"""Record a tiny 2-agent run, then classify and replay it. No API key.

    PYTHONPATH=src python3 examples/quickstart.py
"""
from agent_replay import Recorder, ReplayEngine, one_line_summary

rec = Recorder("quickstart", task="greet", known_tools=["lookup"])
rec.handoff("greeter", "lookup-agent", {"name": "Ada"},
            expected_fields=["name", "locale"])  # locale gets dropped
result = rec.tool("lookup-agent", "lookup", lambda name: f"hello {name}",
                  "Ada", record_input={"name": "Ada"})
run = rec.finish("failed")  # wrong locale downstream, say

print(one_line_summary(run))

engine = ReplayEngine(run)
engine.expect("greeter", "handoff", "greeter->lookup-agent")
print("replayed lookup ->", engine.expect("lookup-agent", "tool", "lookup"))
engine.assert_exhausted()
