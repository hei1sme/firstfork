# Case study

Runs [`nutritrack-agent-lab`](https://github.com/hei1sme/nutritrack-agent-lab), a small tool-calling recipe agent,
as version A and as faulty copies, then scores firstfork against the faults. The agent is not vendored here:

```bash
git clone https://github.com/hei1sme/nutritrack-agent-lab case_study/.agent
git -C case_study/.agent checkout 65c118d35f5cd2210cd1bdbe31148f2b0b96f906
pip install openai python-dotenv
```

| File | What it does |
|---|---|
| `scenarios.py` | 30 conversations with a pass or fail check and a script; 10 for development, 20 held out |
| `faults.py` | The injected faults. Each logs the step where it first changes something |
| `collect.py` | Runs the agent with a scripted or a live model and saves `traces/*.jsonl` |
| `score.py` | Compares saved traces, applies the metrics in `docs/protocol.md`, writes `results/*.json` |

## Live runs

`live-heldout-traces.tar.gz` holds the 2,160 live runs, so they can be scored again without a GPU:

```bash
mkdir -p traces && tar xzf live-heldout-traces.tar.gz -C traces
python score.py traces/live-heldout --out results/live-heldout.json --draws 40
```

Leave out `--shadow-python` to skip that baseline. The report needs it: use a Python that has `shadow-diff==3.2.5`.

To collect new ones, point `LLM_BASE_URL` and `LLM_MODEL` at any OpenAI-compatible server with tool calling. The same
command continues an unfinished collection:

```bash
python collect.py live --split held-out --clean-trials 24 --fault-trials 12 --workers 4 --minutes 9 --out traces/mine
```
