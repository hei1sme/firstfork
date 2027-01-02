"""Score firstfork on collected traces: python score.py TRACES --out results/name.json

Applies the metrics in docs/protocol.md. Every draw takes n random trials per version and runs the same
`compare` the command line runs.
"""

import argparse
import json
import os
import random
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # we already use one process per core

import numpy as np

from firstfork.align import keys
from firstfork.compare import Settings, by_scenario, compare
from firstfork.traces import load

SIZES = (2, 3, 4, 5, 6, 8, 10)
CLEAN = "clean"
REPLY_TEXT = "reply text"  # the step comparison ignores this field
IN_MODEL_TURN = {"extra", "name", "args"}  # what a tool that only reads model turns can see
DATA: dict = {}


def read(folder: Path) -> None:
    DATA["runs"] = {p.stem: by_scenario(load(p)) for p in sorted(folder.glob("*.jsonl"))}


def draw_suite(job: tuple) -> dict:
    """One comparison of the whole suite: the clean agent against a fault, or against itself."""
    version, n, seed = job
    rng = random.Random(f"{version}/{n}/{seed}")
    clean, other = DATA["runs"][CLEAN], DATA["runs"][version]
    a, b = [], []
    for scenario in other:
        if version == CLEAN:
            both = rng.sample(clean[scenario], 2 * n)
            a += both[:n]
            b += both[n:]
        else:
            a += rng.sample(clean[scenario], n)
            b += rng.sample(other[scenario], n)
    report = compare(a, b, Settings(seed=seed))
    return {
        "suite_changed": report["steps"]["changed_somewhere"],
        "verdict": report["outcome"]["verdict"],
        "scenarios": {
            s["scenario"]: {
                "step": s["steps"]["first"] and s["steps"]["first"]["step"],
                "outcome_only": s["outcome"]["p_worse"] <= 0.05,
            }
            for s in report["scenarios"]
        },
    }


def first_mismatch(a, b) -> int | None:
    """Baseline: walk two runs side by side and stop at the first difference."""
    x, y = keys(a), keys(b)
    for i in range(max(len(x), len(y))):
        if i >= len(x) or i >= len(y) or x[i] != y[i]:
            return i + 1
    return None


def rate(values) -> float | None:
    values = list(values)
    return round(float(np.mean(values)), 4) if values else None


def with_interval(per_pair: list[float], seed: int = 0) -> dict:
    """Mean over (fault, scenario) pairs, with a 95% bootstrap interval that resamples whole pairs."""
    x = np.array(per_pair, dtype=float)
    means = np.random.default_rng(seed).choice(x, size=(4000, len(x))).mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"value": round(float(x.mean()), 4), "low": round(float(low), 4), "high": round(float(high), 4)}


def exact_step_all(each_pair: list[dict], n: int | str) -> dict:
    """Include every fired pair. A reply-only fault has no recorded step to locate."""
    return with_interval([0.0 if p["field"] == REPLY_TEXT else p["exact"][n] for p in each_pair])


def summarise(hits: dict[tuple, list], truth: dict[tuple, tuple]) -> dict:
    """hits: for each pair, the step reported in each draw (None when nothing was reported)."""
    exact = [np.mean([s == truth[p][0] for s in steps]) for p, steps in hits.items()]
    near = [np.mean([s is not None and abs(s - truth[p][0]) <= 1 for s in steps]) for p, steps in hits.items()]
    found = [np.mean([s is not None for s in steps]) for steps in hits.values()]
    right = [s == truth[p][0] for p, steps in hits.items() for s in steps if s is not None]
    return {
        "pairs": len(hits),
        "detection": with_interval(found),
        "exact_step": with_interval(exact),
        "within_one": with_interval(near),
        "exact_when_detected": rate(right),
    }


def score_single_pairs(pairs, truth, draws: int, shadow_python: str | None) -> dict:
    """The two baselines, on the same random single runs."""
    rng, runs = random.Random(7), DATA["runs"]
    sampled = {p: [(rng.choice(runs[CLEAN][p[1]]), rng.choice(runs[p[0]][p[1]])) for _ in range(draws)] for p in pairs}
    null = [rng.sample(runs[CLEAN][s], 2) for s in runs[CLEAN] for _ in range(draws)]
    visible = [p for p in pairs if truth[p][1] in IN_MODEL_TURN]
    out = {
        "first_mismatch": {
            **summarise({p: [first_mismatch(a, b) for a, b in sampled[p]] for p in pairs}, truth),
            "false_alarm": rate(first_mismatch(a, b) is not None for a, b in null),
        }
    }
    out["first_mismatch"]["visible_faults_only"] = summarise(
        {p: [first_mismatch(a, b) for a, b in sampled[p]] for p in visible}, truth
    )
    if shadow_python:
        flat = [ab for p in visible for ab in sampled[p]] + null
        request = json.dumps([[[k[:2] for k in keys(r)] for r in ab] for ab in flat])
        script = Path(__file__).with_name("baseline_shadow.py")
        done = subprocess.run([shadow_python, str(script)], input=request, capture_output=True, text=True, check=True)
        answers = json.loads(done.stdout)
        hits = {}
        for i, p in enumerate(visible):
            # Shadow names a turn on each side. Either one being right counts.
            mine = answers[i * draws : (i + 1) * draws]
            hits[p] = [None if not x else (truth[p][0] if truth[p][0] in x else x[1]) for x in mine]
        out["shadow"] = {
            **summarise(hits, truth),
            "false_alarm": rate(x is not None for x in answers[len(visible) * draws :]),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("traces", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--draws", type=int, default=100)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--sizes", type=int, nargs="*", default=SIZES)
    p.add_argument("--shadow-python", help="a Python that has shadow-diff installed; leave out to skip that baseline")
    o = p.parse_args()
    read(o.traces)
    saved = json.loads((o.traces / "truth.json").read_text())
    truth, silent = {}, set()
    for fault, scenarios in saved["fired"].items():
        for scenario in DATA["runs"][fault]:
            fired = [tuple(f) for f in scenarios.get(scenario, {}).values()]
            if fired:
                truth[fault, scenario] = Counter(fired).most_common(1)[0][0]
            else:
                silent.add((fault, scenario))
    hidden = [p for p in truth if truth[p][1] == REPLY_TEXT]
    pairs = [p for p in truth if p not in hidden]
    versions = [v for v in DATA["runs"] if v == CLEAN or any(f == v for f, _ in truth)]

    sizes = [n for n in o.sizes if 2 * n <= min(len(r) for r in DATA["runs"][CLEAN].values())]
    # False alarms are rare, so the clean agent gets five times as many draws to measure their rate.
    jobs = [(v, n, d) for v in versions for n in sizes for d in range(o.draws * (5 if v == CLEAN else 1))]
    with ProcessPoolExecutor(o.workers, initializer=read, initargs=(o.traces,)) as pool:
        results = defaultdict(list)
        for (v, n, _), r in zip(jobs, pool.map(draw_suite, jobs, chunksize=8), strict=True):
            results[v, n].append(r)

    by_n = {}
    for n in sizes:

        def steps(pair, n=n):
            return [r["scenarios"][pair[1]]["step"] for r in results[pair[0], n]]

        def outcome_only(pair, n=n):
            return np.mean([r["scenarios"][pair[1]]["outcome_only"] for r in results[pair[0], n]])

        null = results[CLEAN, n]
        by_n[n] = {
            **summarise({p: steps(p) for p in pairs}, truth),
            "visible_exact_step": summarise({p: steps(p) for p in pairs if truth[p][1] in IN_MODEL_TURN}, truth)[
                "exact_step"
            ],
            "outcome_only_detection": with_interval([outcome_only(p) for p in pairs]),
            "false_alarm_scenario": rate(s["step"] is not None for r in null for s in r["scenarios"].values()),
            "false_alarm_suite": rate(r["suite_changed"] for r in null),
            "false_alarm_where_fault_was_silent": rate(s is not None for p in silent for s in steps(p)),
            "false_worse_verdict": rate(r["verdict"] == "worse" for r in null),
            "by_fault": {
                f: {
                    **{k: v for k, v in summarise({p: steps(p) for p in mine}, truth).items() if k != "within_one"},
                    "outcome_only": rate(outcome_only(p) for p in mine),
                    "suite_step_detection": rate(r["suite_changed"] for r in results[f, n]),
                    "suite_verdicts": dict(Counter(r["verdict"] for r in results[f, n])),
                }
                for f in versions
                if f != CLEAN and (mine := [p for p in truth if p[0] == f])
            },
        }
    report = {
        "about": saved["about"],
        "draws": o.draws,
        "clean_draws": o.draws * 5,
        "pairs": len(pairs),
        "hidden_pairs": len(hidden),
        "scenarios": len(DATA["runs"][CLEAN]),
        "by_trials": by_n,
        "each_pair": [
            {
                "fault": f,
                "scenario": s,
                "true_step": truth[f, s][0],
                "field": truth[f, s][1],
                "fired_share": round(len(saved["fired"][f][s]) / len(DATA["runs"][f][s]), 3),
                "detected": {n: rate(r["scenarios"][s]["step"] is not None for r in results[f, n]) for n in sizes},
                "exact": {n: rate(r["scenarios"][s]["step"] == truth[f, s][0] for r in results[f, n]) for n in sizes},
                "pass_fail": {n: rate(r["scenarios"][s]["outcome_only"] for r in results[f, n]) for n in sizes},
            }
            for f, s in truth
        ],
        "single_pair_baselines": score_single_pairs(pairs, truth, o.draws, o.shadow_python),
    }
    for n, r in by_n.items():
        r["exact_step_all"] = exact_step_all(report["each_pair"], n)
    o.out.parent.mkdir(parents=True, exist_ok=True)
    o.out.write_text(json.dumps(report, indent=1) + "\n")
    print("n   exact (all)  exact (recorded step)  detect  exact|det  outcome-only  FA/scenario  FA/suite  false worse")
    for n, r in by_n.items():
        print(
            f"{n:<3} {r['exact_step_all']['value']:.3f}        {r['exact_step']['value']:.3f}                  "
            f"{r['detection']['value']:.3f}   "
            f"{r['exact_when_detected'] or 0:.3f}      {r['outcome_only_detection']['value']:.3f}         "
            f"{r['false_alarm_scenario']:.3f}        {r['false_alarm_suite']:.3f}     {r['false_worse_verdict']:.3f}"
        )
    for name, r in report["single_pair_baselines"].items():
        v = r.get("visible_faults_only", r)
        print(
            f"{name}: detect {r['detection']['value']:.3f} exact {r['exact_step']['value']:.3f} "
            f"FA {r['false_alarm']:.3f} | on model-turn faults: exact {v['exact_step']['value']:.3f}"
        )


if __name__ == "__main__":
    main()
