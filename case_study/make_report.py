"""Fill the numbers in README.md and docs/report.md from the saved result files.

python case_study/make_report.py           rewrite the numbers
python case_study/make_report.py --check   fail if a document is out of date

A document marks each number as <!--name-->value<!--/-->, so no result is ever typed by hand.
"""

import json
import re
import sys
from pathlib import Path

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


def ranged(m: dict) -> str:
    return f"{pct(m['value'])} ({pct(m['low'])} to {pct(m['high'])})"


def grid(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    return "\n" + "\n".join("| " + " | ".join(r) + " |" for r in lines) + "\n"


def by_trials(result: dict) -> str:
    return grid(
        [
            "Trials per version",
            "Detected",
            "Exact step",
            "Pass/fail alone",
            "False alarm, scenario",
            "False alarm, suite",
        ],
        [
            [
                n,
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
    return grid(["Method", "Exact step, all faults", "Exact step, faults in a model turn", "False alarm"], rows)


def values() -> dict[str, str]:
    out = {}
    for path in sorted(RESULTS.glob("*.json")):
        result, name = json.loads(path.read_text()), path.stem
        out |= {f"{name}:trials": by_trials(result), f"{name}:baselines": baselines(result)}
        out |= {f"{name}:faults{n}": by_fault(result, n) for n in result["by_trials"]}
        out[f"{name}:pairs"] = str(result["pairs"])
        out[f"{name}:mismatch-false-alarm"] = pct(result["single_pair_baselines"]["first_mismatch"]["false_alarm"])
        for n, r in result["by_trials"].items():
            for key in ("detection", "exact_step", "outcome_only_detection"):
                out[f"{name}:{key}{n}"] = pct(r[key]["value"])
                out[f"{name}:{key}{n}-range"] = f"{pct(r[key]['low'])} to {pct(r[key]['high'])}"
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
