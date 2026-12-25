# Agent Failure Replay

Your multi-agent run failed. The log says the writer emitted malformed
JSON. The actual bug was three agents earlier, when the planner's handoff
dropped the budget constraint and nobody noticed.

This records multi-agent runs as plain JSONL, replays them deterministically
with no API key and no network, bisects to the first failure, and classifies
what broke in one line.

No dependencies. Python ≥ 3.10, standard library only.

## Demo

```bash
pip install -e .
python -m agent_replay            # seeded failing run, replayed + bisected
# or without installing:
PYTHONPATH=src python3 -m agent_replay
```

```
== one-line taxonomy (every finding, in order) ==
  [handoff_loss] seq 1: handoff planner->researcher dropped budget_usd — downstream agent never saw it
  [timeout] seq 2: researcher's tool search timed out
  [timeout] seq 3: researcher's tool search timed out
  [timeout] seq 4: researcher's tool search timed out
  [loop] seq 4: researcher made the identical tool call search 3+ times with the same input — loop, not progress
  [malformed_output] seq 6: writer produced malformed output at draft that failed schema/parse validation
  [check_failed] seq 7: check valid_json failed for writer

== bisect ==
first failure at seq 1 (bisect found seq 1 in 4 probes) — the writer's malformed
JSON at seq 6 is the symptom; the dropped budget at seq 1 is the cause
```

The visible failure is the last event. The first failure is the handoff.
That gap — symptom at the end, cause at the start — is the whole reason
multi-agent debugging eats afternoons.

## Record your own run

Three lines of instrumentation. The recorder re-raises exceptions after
recording them, so it cannot change your program's behaviour.

```python
from agent_replay import Recorder

rec = Recorder("run-42", task="summarise vendors under budget",
               known_tools=["search", "fetch_page"], budget_usd=0.50)

plan = rec.llm("planner", "plan", call_model, prompt, record_input=prompt)
rec.handoff("planner", "researcher", plan,
            expected_fields=["steps", "budget_usd"])   # dropped keys get recorded
results = rec.tool("researcher", "search", search, query, record_input=query)
rec.check("writer", "valid_json", passed=is_valid_json(draft))

run = rec.finish("success")          # or "failed"
run.save("run-42.jsonl")             # header line + one event per line
```

## Replay it offline

Replay stubs every call from the recording: your agent code runs again,
the outside world answers exactly as it did the first time. If the code
now makes a different call than recorded, you get a `Divergence` at that
exact step instead of a mystery three agents later.

```python
from agent_replay import Run, ReplayEngine, RecordedError

engine = ReplayEngine(Run.load("run-42.jsonl"))
plan = engine.expect("planner", "llm", "plan")          # recorded output
try:
    results = engine.expect("researcher", "tool", "search")
except RecordedError:
    ...  # the recorded failure, reproduced — your retry logic replays too
engine.assert_exhausted()
```

Or from the CLI:

```bash
python -m agent_replay demo --write examples/     # write demo recordings
python -m agent_replay inspect  examples/failing.jsonl
python -m agent_replay taxonomy examples/failing.jsonl
python -m agent_replay replay   examples/failing.jsonl
python -m agent_replay diff     examples/failing.jsonl examples/fixed.jsonl
```

`diff` aligns two recordings by (agent, kind, name, occurrence) so retries
line up, and reports the first sequence where the streams diverge — the
failing run vs the run after your fix, in one screen.

## The taxonomy

Deterministic rules over the recording, no model call — the same recording
always yields the same diagnosis, and the diagnosis is unit-testable:

`handoff_loss` · `unknown_tool` · `timeout` · `tool_error` · `loop`
(3+ identical calls, same input) · `malformed_output` · `context_overflow` ·
`empty_response` · `budget_exceeded` (cost or tokens) · `check_failed` ·
`goal_not_met` (failed with no recorded error — add a `check` where success
is decided).

`bisect_failure(run)` binary-searches the earliest prefix that already
contains a finding, so a 500-event run localises in ~9 probes instead of
a scroll.

## Honest limits

Replay reproduces recorded inputs/outputs; it cannot reproduce a call your
code makes that was never recorded — that surfaces as a divergence, which
is the point, but it means unrecorded side effects (a file write inside a
tool) still happen for real. The taxonomy is rules, not judgement: it will
call three identical retries a loop even when the third one was the charm
you intended. And `handoff_loss` only fires for fields you declare in
`expected_fields` — undeclared contracts stay invisible, as they were
before.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests   # 47 tests
```

## License

MIT
