"""Fill the numbers in README.md and docs/report.md from the saved result files.

python case_study/make_report.py           rewrite the numbers
python case_study/make_report.py --check   fail if a document is out of date

A document marks each number as <!--name-->value<!--/-->, so no result is ever typed by hand.
"""

import json
import re
import sys
from pathlib import Path

from score import exact_step_all

from firstfork.stats import trials_for

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "case_study" / "results"
DOCUMENTS = [ROOT / "README.md", ROOT / "docs" / "report.md"]
FAULT_TEXT = {
    "SkipsCall": "Skips a lookup, 70% of runs",
    "WrongTool": "Calls the wrong tool",
    "ToolError": "Tool fails, 50% of runs",
    "WrongFigure": "Wrong figure in a result",
    "LosesIngredient": "Loses an ingredient, 50% of runs",
    "WrongDay": "Plans the wrong day",
    "WrongReply": "Wrong figure in the reply",
}


def pct(x: float | None, digits: int = 0) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def interval(m: dict, digits: int = 0) -> str:
    return f"{pct(m['low'], digits)} to {pct(m['high'], digits)}"


def ranged(m: dict, digits: int = 0) -> str:
    return f"{pct(m['value'], digits)} ({interval(m, digits)})"


def grid(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    return "\n" + "\n".join("| " + " | ".join(r) + " |" for r in lines) + "\n"


def by_trials(result: dict, all_exact: dict) -> str:
    return grid(
        [
            "Trials per version",
            "Exact step, all fired pairs",
            "Detected",
            "Exact step, faults that change a recorded step",
            "Pass/fail alone",
            "False alarm, scenario",
            "False alarm, suite",
        ],
        [
            [
                n,
                ranged(all_exact[n], 1),
                pct(r["detection"]["value"]),
                ranged(r["exact_step"]),
                pct(r["outcome_only_detection"]["value"]),
                pct(r["false_alarm_scenario"], 1),
                pct(r["false_alarm_suite"], 1),
            ]
            for n, r in result["by_trials"].items()
        ],
    )


def by_fault(result: dict, n: str = "5") -> str:
    rows = []
    for name, r in result["by_trials"][n]["by_fault"].items():
        rows.append(
            [
                FAULT_TEXT.get(name, name),
                str(r["pairs"]),
                pct(r["detection"]["value"]),
                pct(r["exact_step"]["value"]),
                pct(r["outcome_only"]),
                pct(r["suite_step_detection"]),
            ]
        )
    return grid(["Fault", "Scenarios", "Detected", "Exact step", "Pass/fail alone", "Suite test on steps"], rows)


BANDS = [("90% or more", 0.9, 1.01), ("50% to 89%", 0.5, 0.9), ("under 50%", 0.0, 0.5)]


def band(result: dict, low: float, high: float) -> list[dict]:
    return [p for p in result["each_pair"] if low <= p["fired_share"] < high and p["field"] != "reply text"]


def by_firing(result: dict) -> str:
    """How often the fault really happened in B's runs decides how many trials are needed."""
    rows = []
    for label, low, high in BANDS:
        mine = band(result, low, high)
        row = [label, str(len(mine))]
        for n in ("4", "5", "8", "10"):
            row.append(pct(sum(p["exact"][n] for p in mine) / len(mine)) if mine else "n/a")
        rows.append(row)
    return grid(["Fault happened in", "Pairs", "4 trials", "5 trials", "8 trials", "10 trials"], rows)


def suite_level(result: dict) -> str:
    """Suite-level detection per fault: the step test, then the share of WORSE verdicts from pass or fail."""
    sizes, rows = ("2", "3", "4", "5"), []
    for f in result["by_trials"]["5"]["by_fault"]:
        cells = [result["by_trials"][n]["by_fault"][f] for n in sizes]
        worse = [c["suite_verdicts"].get("worse", 0) / sum(c["suite_verdicts"].values()) for c in cells]
        steps = [pct(c["suite_step_detection"]) for c in cells]
        rows.append([FAULT_TEXT.get(f, f), *steps, *(pct(w) for w in worse)])
    none = [result["by_trials"][n] for n in sizes]
    rows.append(
        ["*No fault (false alarms)*", *(pct(r["false_alarm_suite"], 1) for r in none)]
        + [pct(r["false_worse_verdict"], 1) for r in none]
    )
    return grid(["Fault", *(f"Steps, n={n}" for n in sizes), *(f"Pass/fail, n={n}" for n in sizes)], rows)


def planning() -> str:
    rows = [[pct(r), str(trials_for(r))] for r in (1.0, 0.9, 0.7, 0.5, 0.3, 0.2, 0.1)]
    return grid(["B goes wrong in", "Trials per version for an 80% chance"], rows)


def baselines(result: dict, n: str = "5") -> str:
    ours, single = result["by_trials"][n], result["single_pair_baselines"]
    rows = [
        [
            f"firstfork, {n} runs per version",
            pct(ours["exact_step"]["value"]),
            pct(ours["visible_exact_step"]["value"]),
            pct(ours["false_alarm_scenario"], 1),
        ],
        [
            "First mismatch, 1 run per version",
            pct(single["first_mismatch"]["exact_step"]["value"]),
            pct(single["first_mismatch"]["visible_faults_only"]["exact_step"]["value"]),
            pct(single["first_mismatch"]["false_alarm"], 1),
        ],
    ]
    if "shadow" in single:
        rows.append(
            [
                "Shadow 3.2.5 first divergence, 1 run per version",
                "not scored",
                pct(single["shadow"]["exact_step"]["value"]),
                pct(single["shadow"]["false_alarm"], 1),
            ]
        )
    return grid(
        [
            "Method",
            "Exact step, faults that change a recorded step",
            "Exact step, faults in a model turn",
            "False alarm",
        ],
        rows,
    )


def values() -> dict[str, str]:
    out = {"planning": planning()} | {f"plan{round(r * 100)}": str(trials_for(r)) for r in (1.0, 0.7, 0.5, 0.3, 0.1)}
    for path in sorted(RESULTS.glob("*.json")):
        result, name = json.loads(path.read_text()), path.stem
        all_exact = {n: exact_step_all(result["each_pair"], n) for n in result["by_trials"]}
        out |= {f"{name}:trials": by_trials(result, all_exact), f"{name}:baselines": baselines(result)}
        out |= {f"{name}:firing": by_firing(result), f"{name}:suite": suite_level(result)}
        out |= {f"{name}:faults{n}": by_fault(result, n) for n in result["by_trials"]}
        out[f"{name}:pairs"] = str(result["pairs"])
        out[f"{name}:all-pairs"] = str(len(result["each_pair"]))
        out[f"{name}:mismatch-false-alarm"] = pct(result["single_pair_baselines"]["first_mismatch"]["false_alarm"])
        out[f"{name}:mismatch-exact"] = pct(result["single_pair_baselines"]["first_mismatch"]["exact_step"]["value"])
        steady = band(result, 0.9, 1.01)
        out[f"{name}:steady5"] = pct(sum(p["exact"]["5"] for p in steady) / len(steady))
        out[f"{name}:steady-pairs"] = str(len(steady))
        for n, r in result["by_trials"].items():
            out[f"{name}:exact-all{n}"] = pct(all_exact[n]["value"], 1)
            out[f"{name}:exact-all{n}-range"] = interval(all_exact[n], 1)
            for key in ("detection", "exact_step", "outcome_only_detection"):
                out[f"{name}:{key}{n}"] = pct(r[key]["value"])
                out[f"{name}:{key}{n}-range"] = interval(r[key])
            for key in ("false_alarm_scenario", "false_alarm_suite", "exact_when_detected"):
                out[f"{name}:{key}{n}"] = pct(r[key], 1)
    return out


def main() -> int:
    known, stale = values(), []
    for path in DOCUMENTS:
        text = path.read_text(encoding="utf-8")

        def fill(match: re.Match, document: str = path.name) -> str:
            if match[1] not in known:
                raise SystemExit(f"{document}: no result called {match[1]}")
            return f"<!--{match[1]}-->{known[match[1]]}<!--/-->"

        new = re.sub(r"<!--([\w.:-]+)-->.*?<!--/-->", fill, text, flags=re.S)
        if new != text:
            stale.append(path.name)
            if "--check" not in sys.argv:
                path.write_text(new, encoding="utf-8")
    if stale:
        print("out of date:" if "--check" in sys.argv else "updated:", ", ".join(stale))
    return int(bool(stale) and "--check" in sys.argv)


if __name__ == "__main__":
    sys.exit(main())
