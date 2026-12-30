"""Run the agent and save its traces.

python collect.py scripted --noise 0.2     no model needed, about a minute
python collect.py live --temperature 0.7   a real model; reads LLM_BASE_URL and LLM_MODEL

Live runs are slow, so each finished one is appended to progress.ndjson. `--minutes 5` stops after about five
minutes; the same command then continues where it stopped, and writes the traces once every run is there.

The scripted model follows the script of each scenario and drives the real agent loop, tools and database.
Its noise is a stand-in for a real model's: with probability `noise` per call it words a limit or an
ingredient list differently, and with half that probability it opens a recipe nobody asked for.
"""

import argparse
import functools
import json
import os
import random
import tempfile
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import faults
import scenarios
from app import agent, db, tools
from app.provider import ProviderError
from evals import run as ev

from firstfork.traces import Run, Step, dump_jsonl

HERE = Path(__file__).resolve().parent
SPLITS = {"development": scenarios.DEVELOPMENT, "held-out": scenarios.HELD_OUT}
SCENARIOS = {s.id: s for group in SPLITS.values() for s in group}


class Scripted:
    def __init__(self, scenario, rng: random.Random, noise: float):
        self.scenario, self.rng, self.noise = scenario, rng, noise
        self.turn, self.queue, self.reply, self.ids = -1, [], "", 0

    def complete(self, messages: list[dict]) -> dict:
        turn = sum(m["role"] == "user" for m in messages) - 1
        if turn != self.turn:
            calls, self.reply = self.scenario.script[turn]
            self.turn, self.queue = turn, list(calls)
        results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        if messages[-1]["role"] == "tool" and "error" in results[-1]:
            return self.say("I could not read the recipe database. Please try again.")
        listed = next((r["recipes"] for r in reversed(results) if "recipes" in r), [])
        if messages[-1]["role"] == "tool" and "recipes" in results[-1] and listed:
            if self.rng.random() < self.noise / 2:
                self.queue.insert(0, scenarios.details(listed[0]["recipe_id"]))
        if not self.queue:
            if "{name}" in self.reply and not listed:
                return self.say(scenarios.NONE)
            first = listed[0] if listed else {}
            return self.say(
                self.reply.format(
                    name=first.get("name"), minutes=first.get("minutes"), kcal=first.get("kcal_per_serving")
                )
            )
        name, args = self.queue.pop(0)
        if args.get("recipe_id") == "$first":
            if not listed:
                return self.say(scenarios.NONE)
            args = {"recipe_id": listed[0]["recipe_id"]}
        elif name == "search_recipes":
            args = self.reword(args)
        self.ids += 1
        function = {"name": name, "arguments": json.dumps(args)}
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"c{self.ids}", "type": "function", "function": function}],
        }

    def say(self, text: str) -> dict:
        return {"role": "assistant", "content": text}

    def reword(self, args: dict) -> dict:
        """The same request in other words: "under 20" as "at most 19", or the ingredients in another order."""
        out = {}
        for key, value in args.items():
            if self.rng.random() < self.noise:
                if key.startswith("under_"):
                    key, value = key.replace("under_", "at_most_"), value - 1
                elif key.startswith("at_most_"):
                    key, value = key.replace("at_most_", "under_"), value + 1
                elif key == "ingredients":
                    value = self.rng.sample(value, len(value))
            out[key] = value
        return out


class Live:
    """The same request the agent sends, plus a temperature and a token count."""

    def __init__(self, temperature: float, seed: int):
        import openai

        self.client = openai.OpenAI(
            base_url=os.environ["LLM_BASE_URL"], api_key=os.environ.get("LLM_API_KEY") or "not-needed", timeout=180
        )
        self.temperature, self.seed, self.tokens = temperature, seed, 0

    def complete(self, messages: list[dict]) -> dict:
        import openai

        try:
            response = self.client.chat.completions.create(
                model=os.environ["LLM_MODEL"],
                messages=messages,
                tools=tools.SPECS,
                temperature=self.temperature,
                seed=self.seed,
                max_tokens=1024,
            )
        except (openai.APIConnectionError, openai.InternalServerError) as e:
            # Our server failed, not the agent. Stop: such a run must never count as agent behaviour.
            raise RuntimeError(f"model server problem: {type(e).__name__}") from e
        except openai.APIStatusError as e:
            raise ProviderError(f"The model provider returned HTTP {e.status_code}.") from e
        self.tokens += response.usage.total_tokens
        said = response.choices[0].message
        if response.choices[0].finish_reason == "length" and not said.tool_calls:
            raise ProviderError("The model's reply was cut off before it finished.")
        message = {"role": "assistant", "content": said.content or ""}
        if said.tool_calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.function.name, "arguments": c.function.arguments},
                }
                for c in said.tool_calls
            ]
        return message


class Faulty:
    """Sits between the model and the agent, and between the agent and its tools."""

    def __init__(self, model, fault: faults.Fault | None):
        self.model, self.fault, self.steps = model, fault, 0
        self.execute = tools.execute

    def complete(self, messages):
        message = self.model.complete(messages)
        return self.fault.on_message(message, self.steps + 1) if self.fault else message

    def run_tool(self, name, arguments, conversation_id):
        outcome = self.execute(name, arguments, conversation_id)
        self.steps += 1
        if self.fault:
            outcome = self.fault.on_result(
                name, outcome, self.steps, lambda args: self.execute(name, json.dumps(args), conversation_id)
            )
        return outcome


@functools.cache
def seeded_database() -> bytes:
    """A fresh agent database. Building it once and copying it is much faster than building it for every run."""
    with tempfile.TemporaryDirectory() as folder:
        os.environ["NUTRITRACK_DB"] = f"{folder}/seed.db"
        db.init()
        return Path(folder, "seed.db").read_bytes()


def run_once(job: tuple) -> tuple[dict, tuple | None, str | None]:
    scenario_id, trial, fault_name, kind, level, seed = job
    scenario = SCENARIOS[scenario_id]
    rng = random.Random(f"{seed}/{kind}/{fault_name}/{scenario_id}/{trial}")
    model = Live(level, rng.randrange(2**31)) if kind == "live" else Scripted(scenario, rng, level)
    fault = faults.ALL[fault_name](rng) if fault_name else None
    middle = Faulty(model, fault)
    steps, turns = [], []
    shm = "/dev/shm" if os.path.isdir("/dev/shm") else None
    with tempfile.TemporaryDirectory(dir=shm) as folder:
        path = Path(folder, "run.db")
        path.write_bytes(seeded_database())
        os.environ["NUTRITRACK_DB"] = str(path)
        agent.tools.execute = middle.run_tool
        try:
            started, conversation = time.perf_counter(), None
            for prompt in scenario.prompts:
                conversation, history = agent.open_conversation(conversation, "live")
                events = list(agent.run_turn(middle, conversation, history, prompt))
                for e in events:
                    if e["type"] == "tool":
                        steps.append(Step("tool", e["name"], e["arguments"], e["result"], e["status"]))
                    elif e["type"] == "reply":
                        steps.append(Step("reply", result=e["text"]))
                    elif e["type"] == "error":
                        steps.append(Step("error", result=e["message"]))
                middle.steps += 1
                turns.append(ev.Turn(events))
                if turns[-1].error:
                    break  # the user cannot continue this conversation
            elapsed = (time.perf_counter() - started) * 1000
            try:
                ev.expect(len(turns) == len(scenario.prompts), f"stopped early: {turns[-1].error}")
                scenario.check(turns)
                reason = None
            except (AssertionError, KeyError, IndexError) as e:
                reason = f"{type(e).__name__}: {e}"
        finally:
            agent.tools.execute = middle.execute
    live = kind == "live"
    run = Run(
        scenario_id,
        trial,
        "fail" if reason else "pass",
        steps,
        round(elapsed, 1) if live else None,  # a scripted model has no meaningful time or token count
        model.tokens if live else None,
    )
    return run.to_dict(), fault.fired if fault else None, reason


def group(jobs: list[tuple], results) -> dict:
    """Per version: its runs, and for each scenario and trial the step where the fault fired."""
    out = defaultdict(lambda: ([], defaultdict(dict)))
    for job, (run, fired, _reason) in zip(jobs, results, strict=True):
        runs, truth = out[job[2]]
        runs.append(Run(**{**run, "steps": [Step(**s) for s in run["steps"]]}))
        if fired:
            truth[job[0]][job[1]] = fired
    return out


def collect_live(jobs: list[tuple], workers: int, minutes: float, saved: Path) -> list | None:
    """Run what is missing until the time is up. Returns every result in job order, or None if some are missing."""
    done = {}
    if saved.exists():
        for line in saved.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[tuple(row["job"])] = row["result"]
    # All versions of trial 0 first, then trial 1, so that a slow drift of the machine reaches every version.
    todo = sorted((j for j in jobs if j not in done), key=lambda j: j[1])
    until = time.monotonic() + minutes * 60
    with ProcessPoolExecutor(workers) as pool, saved.open("a", encoding="utf-8") as file:
        waiting = {}
        while todo or waiting:
            while todo and len(waiting) < workers and time.monotonic() < until:
                job = todo.pop(0)
                waiting[pool.submit(run_once, job)] = job
            if not waiting:
                break
            for future in wait(waiting, return_when=FIRST_COMPLETED).done:
                job = waiting.pop(future)
                done[job] = future.result()
                file.write(json.dumps({"job": job, "result": done[job]}, ensure_ascii=False) + "\n")
                file.flush()
    print(f"{sum(j in done for j in jobs)}/{len(jobs)} live runs saved")
    return None if todo else [done[j] for j in jobs]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=["scripted", "live"])
    p.add_argument("--split", choices=list(SPLITS), required=True)
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--clean-trials", type=int, default=40)
    p.add_argument("--fault-trials", type=int, default=20)
    p.add_argument("--faults", nargs="*", default=None)
    p.add_argument("--scenarios", nargs="*", help="only these scenarios")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--minutes", type=float, default=float("inf"), help="live only: stop starting runs after this")
    p.add_argument("--out", type=Path, required=True)
    o = p.parse_args()
    level = o.temperature if o.kind == "live" else o.noise
    names = [s.id for s in SPLITS[o.split] if not o.scenarios or s.id in o.scenarios]
    of_split = faults.DEVELOPMENT if o.split == "development" else faults.HELD_OUT
    chosen = o.faults if o.faults is not None else [f.__name__ for f in of_split]
    versions = {None: [(s, t) for s in names for t in range(o.clean_trials)]}
    versions |= {f: [(s, t) for s in names for t in range(o.fault_trials)] for f in chosen}
    o.out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, t, fault, o.kind, level, o.seed) for fault, pairs in versions.items() for s, t in pairs]
    if o.kind == "live":
        results = collect_live(jobs, o.workers, o.minutes, o.out / "progress.ndjson")
        if results is None:
            return
    else:
        with ProcessPoolExecutor(o.workers) as pool:
            results = list(pool.map(run_once, jobs, chunksize=4))
    truths = {}
    for fault, (runs, truth) in group(jobs, results).items():
        (o.out / f"{fault or 'clean'}.jsonl").write_text(dump_jsonl(runs), encoding="utf-8")
        passed = sum(r.outcome == "pass" for r in runs)
        print(f"{fault or 'clean':18} {passed}/{len(runs)} passed, fault fired in {sum(map(len, truth.values()))} runs")
        if fault:
            truths[fault] = truth
    about = {"kind": o.kind, "level": level, "split": o.split, "seed": o.seed}
    if o.kind == "live":
        about["model"] = os.environ["LLM_MODEL"]
    (o.out / "truth.json").write_text(json.dumps({"about": about, "fired": truths}, indent=1) + "\n")


if __name__ == "__main__":
    main()
