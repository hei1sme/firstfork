![firstfork: two agent versions share three steps, then part at the first fork](docs/cover.png)

# firstfork

[![Tests](https://github.com/hei1sme/firstfork/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hei1sme/firstfork/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-214CE8)
[![Code license: MIT](https://img.shields.io/badge/code-MIT-214CE8)](LICENSE)

You changed a prompt, a model or a tool. Is the agent worse now, and where did it start to behave differently?

One run of each version cannot tell you, because an agent varies from run to run. firstfork compares **repeated
runs** of version A and version B. It finds the first step where B departs from A by more than A's own variation,
and it says so when there are too few runs to conclude.

![The report page: B is worse, and the first fork is in the arguments of step 1](docs/report-page.png)

## Try it

Needs Python 3.12 or newer. No API key, no model, no database.

```bash
git clone https://github.com/hei1sme/firstfork && cd firstfork
python3 -m venv .venv && .venv/bin/pip install .
.venv/bin/firstfork demo --html report.html
```

If Python says that `ensurepip` is not available (Debian, Ubuntu, WSL), run `sudo apt install python3-venv` first.

The bundled example has 8 runs per version of a recipe agent on 10 requests. In version B the model often forgets the
time limit. The runs come from a scripted model, not a real one. The command exits with code 1, because B is worse.

## Result

With 5 runs per version, firstfork named the exact faulty step in **<!--live-heldout:exact-all5-->31.5%<!--/-->** of
<!--live-heldout:all-pairs-->82<!--/--> held-out fault and scenario pairs where the fault fired
(95% interval <!--live-heldout:exact-all5-range-->23.8% to 39.8%<!--/-->). When both versions were identical, it flagged
<!--live-heldout:false_alarm_scenario5-->0.7%<!--/--> of scenarios.

For faults that change a recorded step, it was exact on <!--live-heldout:exact_step5-->40%<!--/--> of
<!--live-heldout:pairs-->64<!--/--> pairs (95% interval <!--live-heldout:exact_step5-range-->31% to 49%<!--/-->).
The step comparison ignores reply text by design, so reply-only faults count as misses.
In the recorded-step subset, when it named a step, the step was right <!--live-heldout:exact_when_detected5-->98.9%<!--/--> of the time.
For the <!--live-heldout:steady-pairs-->16<!--/--> pairs in that subset where the fault happened in at least
90% of runs, it found the exact step <!--live-heldout:steady5-->96%<!--/--> of the time. A change in half of B's runs needs about
<!--plan50-->12<!--/--> trials (`firstfork plan --rate 0.5`).

For faults that change a recorded step, comparing just one run of each version names the right step more often
(<!--live-heldout:mismatch-exact-->61%<!--/-->), but it also reports a
difference in <!--live-heldout:mismatch-false-alarm-->31%<!--/--> of comparisons between identical versions.

These numbers come from 2,160 runs of a small recipe agent driven by a real local model, `google/gemma-4-e4b`, with
faults injected on purpose. With a scripted model at noise 0.2, firstfork was exact on
<!--scripted-heldout-noise0.2:exact-all5-->31.6%<!--/--> of <!--scripted-heldout-noise0.2:all-pairs-->97<!--/--> fired pairs
(95% interval <!--scripted-heldout-noise0.2:exact-all5-range-->24.7% to 39.2%<!--/-->), with
<!--scripted-heldout-noise0.2:false_alarm_scenario5-->1.1%<!--/--> false alarms per scenario. For faults that change a
recorded step, it was exact on <!--scripted-heldout-noise0.2:exact_step5-->37%<!--/--> of
<!--scripted-heldout-noise0.2:pairs-->82<!--/--> pairs.

| | |
|---|---|
| Method, all results, failures | [docs/report.md](docs/report.md) |
| Metrics and held-out split, fixed before the code | [docs/protocol.md](docs/protocol.md) |

## Compare your own runs

One JSON object per line, one line per run. Both files use the same scenario names.

```json
{"scenario": "refund", "trial": 1, "outcome": "pass", "tokens": 812, "duration_ms": 5120, "steps": [
  {"kind": "tool", "name": "find_order", "args": {"id": 7}, "result": {"status": "shipped"}, "status": "ok"},
  {"kind": "reply"}]}
```

(Shown on several lines here; keep it on one.) `outcome` is `"pass"`, `"fail"` or `null`: firstfork does not judge
answers, your checks do. `tokens`, `duration_ms` and `cost_usd` are optional.

```bash
firstfork compare a.jsonl b.jsonl --html report.html --json report.json
firstfork compare a.eval b.eval          # Inspect AI logs, after: pip install '.[inspect]'
```

Use `--ignore KEY` for values that change on every run, such as timestamps or random ids.

### In CI

| Exit code | Meaning |
|---:|---|
| 0 | Not worse: any drop in pass rate is within `--margin` (default 5 points) |
| 1 | Worse, or a limit you set was broken |
| 2 | Bad input |
| 3 | Not enough evidence. Run more trials, or accept it with `--allow-unclear` |

`--fail-on-step-change` also fails when steps changed but outcomes did not. `--max-token-ratio 1.2` fails when B clearly
uses over 1.2 times A's tokens. See [ci.yml](.github/workflows/ci.yml) for a working job.

### As a service

```bash
docker compose up --build        # then open http://localhost:8020
```

This stores runs and comparisons in PostgreSQL and shows the same page. There are no accounts, so the ports are open
on your machine only. Set `WEB_PORT` or `DB_PORT` if 8020 or 5432 is taken.

## How it works

1. **Align.** All runs of a scenario are lined up against the most typical one, so an extra step does not shift
   everything after it. The typical run is chosen without looking at the version labels.
2. **Test each step.** For every step, compare how often each tool, argument set and result appears in A and in B.
   Shuffle the labels to learn how large a gap chance alone produces, given how much that step varies.
3. **Name the first step** whose gap is too large for chance, corrected for the number of steps looked at.
4. **Judge outcomes separately.** B can take other steps and still be just as good.

| File | Lines up with |
|---|---|
| [`align.py`](src/firstfork/align.py) | step 1 |
| [`stats.py`](src/firstfork/stats.py) | steps 2 and 3, and the pass-rate tests |
| [`compare.py`](src/firstfork/compare.py) | puts the report together |
| [`server.py`](src/firstfork/server.py), [`page.html`](src/firstfork/page.html) | service and page |

## Limits

- **Reply text is not compared.** A wrong sentence after correct steps shows up only if your pass or fail check catches it.
- **At least 4 runs per version** are needed to flag a step in one scenario, even if the change is total. Noisy
  scenarios need more.
- "No change found" does not mean "the same".
- Two wordings of the same request, such as "under 20" and "at most 19", count as different arguments.
- Built for runs of up to about 100 steps. Aligning grows with the square of the length: ten all-different runs of
  100 steps took about 7 seconds on a busy laptop.
- Conclusions are about the scenarios you ran, not about ones you did not.
- Reading Inspect logs was checked with version 0.3.299 and logs made by its mock model, not with logs from real evaluations.
- The evaluation uses faults injected by the author into one small agent with one model. They are not natural regressions.

## Related work

Parts of this exist elsewhere, and this project does not claim to be the first at any of them.

- [Shadow](https://github.com/manav8498/Shadow) aligns two traces, reports their first divergence and gates pull requests.
- [AgentAssay](https://arxiv.org/abs/2603.02601) tests agents over repeated runs with pass, fail and inconclusive verdicts,
  which is where the third verdict here comes from.
- [agentdiff](https://github.com/tranhuuhuy297/agentdiff),
  [agent-trace-diff](https://github.com/Dileep2896/agent-trace-diff) and
  [agent-trajectory-alignment](https://github.com/pouya-rayca/agent-trajectory-alignment) align a pair of runs.
- [agent-eval](https://github.com/RudrenduPaul/agent-eval) compares score distributions of two versions.
- [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai) and [promptfoo](https://github.com/promptfoo/promptfoo) run evaluations;
  firstfork reads Inspect's logs.

In a search on 2026-12-30 we did not find a tool that locates the first departure across repeated trials, using the
baseline's own variation as the noise level, and publishes how often the step is right. The search was not exhaustive.

## Development

```bash
.venv/bin/pip install -e '.[server,inspect,dev]'
.venv/bin/ruff check . && .venv/bin/pytest
docker compose up -d db          # the server tests need a database they may write to
TEST_DATABASE_URL=postgresql://firstfork:firstfork@127.0.0.1:5432/firstfork .venv/bin/pytest tests/test_server.py
```

To repeat the evaluation, see [case_study/README.md](case_study/README.md).

Built by [Le Nguyen Gia Hung](https://heiisme.me) with Claude as a coding assistant. MIT license.
