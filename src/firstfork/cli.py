"""Command line: `firstfork compare a.jsonl b.jsonl` and `firstfork demo`."""

import argparse
import json
import sys
from importlib.resources import files
from pathlib import Path

from . import __version__
from .compare import CHANGED, EXIT, TOO_FEW, Settings, compare
from .page import render
from .stats import trials_for, trials_needed
from .traces import TraceError, load, parse_jsonl

HEADLINE = {
    "worse": "WORSE: version B passes less often than A.",
    "not_worse": "NOT WORSE: any drop in B's pass rate is within the margin you accept.",
    "not_enough_evidence": "NOT ENOUGH EVIDENCE: these trials cannot say whether B is worse.",
    "no_outcomes": "NOT ENOUGH EVIDENCE: the runs carry no pass or fail outcome.",
}
FIELD = {
    "extra": "a step only one side has",
    "name": "a different tool or ending",
    "args": "different arguments",
    "result": "a different result",
}


def short(mix: list, width: int = 88) -> str:
    total = sum(n for _, n in mix)
    text = "; ".join(f"{n}/{total} {value}" for value, n in mix[:3])
    return text if len(text) <= width else text[: width - 1] + "…"


def describe(report: dict) -> str:
    o, s, out = report["outcome"], report["steps"], []
    out.append(HEADLINE[o["verdict"]])
    if "pass_a" in o:
        out.append(
            f"  Pass rate: A {o['pass_a']}/{o['n_a']}, B {o['pass_b']}/{o['n_b']}. "
            f"Change {o['change']:+.0%}, 90% interval {o['low']:+.0%} to {o['high']:+.0%}."
        )
    out.append("")
    if s["changed_somewhere"]:
        out.append(f"STEPS CHANGED: the versions do not behave alike (p = {s['p_any_change']:.4f}).")
    else:
        out.append(f"NO STEP CHANGE FOUND across the suite (p = {s['p_any_change']:.4f}). This is not proof of none.")
    total = len(report["scenarios"])
    out.append(
        f"  {s['scenarios_flagged']} of {total} scenarios flagged, "
        f"{s['scenarios_confirmed']} still after correcting for {total} looks. "
        f"About {s['flags_expected_by_chance']} would be flagged by chance."
    )
    for item in report["scenarios"]:
        first = item["steps"]["first"]
        if item["steps"]["status"] == CHANGED:
            sure = "" if item["steps"]["p_adjusted"] <= report["settings"]["alpha"] else " (could be chance)"
            out.append(f"\n  {item['scenario']}: step {first['step']}, {FIELD[first['field']]}{sure}")
            out.append(f"    A: {short(first['a'])}")
            out.append(f"    B: {short(first['b'])}")
    few = [i for i in report["scenarios"] if i["steps"]["status"] == TOO_FEW]
    if few:
        need = trials_needed(report["settings"]["alpha"])
        out.append(f"\n  {len(few)} scenarios have too few trials to flag any change. Use at least {need} per version.")
    lines = []
    for key, label in (("duration_ms", "Duration"), ("tokens", "Tokens"), ("cost_usd", "Cost")):
        c = report["cost"][key]
        if c:
            lines.append(f"  {label}: B/A = {c['ratio']:.2f}, 90% interval {c['low']:.2f} to {c['high']:.2f}")
    if lines:
        out += ["", "COST SIGNALS (typical ratio per scenario)", *lines]
    for side in ("a", "b"):
        if report[f"only_in_{side}"]:
            out.append(f"\nSkipped, only in {side.upper()}: {', '.join(report[f'only_in_{side}'])}")
    return "\n".join(out)


def exit_code(report: dict, options: argparse.Namespace) -> int:
    code = EXIT[report["outcome"]["verdict"]]
    if options.fail_on_step_change and report["steps"]["changed_somewhere"]:
        code = 1
    if options.max_token_ratio is not None:
        tokens = report["cost"]["tokens"]
        if tokens is None:
            code = code or 3
        elif tokens["low"] > options.max_token_ratio:
            code = 1
    if code == 3 and options.allow_unclear:
        code = 0
    return code


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="firstfork",
        description="Compare repeated runs of two agent versions.",
        epilog="Exit codes: 0 not worse, 1 worse or a limit you set was broken, 2 bad input, 3 not enough evidence.",
    )
    p.add_argument("--version", action="version", version=__version__)
    commands = p.add_subparsers(dest="command", required=True)
    one = commands.add_parser("compare", help="compare two files of runs", epilog=p.epilog)
    one.add_argument("a", type=Path, help="runs of version A (JSONL, or an Inspect AI log)")
    one.add_argument("b", type=Path, help="runs of version B")
    demo = commands.add_parser("demo", help="compare the bundled example runs", epilog=p.epilog)
    plan = commands.add_parser("plan", help="how many trials do you need?")
    plan.add_argument("--rate", type=float, required=True, help="share of B's runs the change affects, such as 0.5")
    plan.add_argument("--power", type=float, default=0.8, help="chance of catching it (default 0.8)")
    plan.add_argument("--alpha", type=float, default=0.05)
    for c in (one, demo):
        c.add_argument("--alpha", type=float, default=0.05, help="error level of each test (default 0.05)")
        c.add_argument("--margin", type=float, default=0.05, help="accepted drop in pass rate (default 0.05)")
        c.add_argument(
            "--ignore", action="append", default=[], metavar="KEY", help="ignore this key in arguments/results"
        )
        c.add_argument("--json", type=Path, metavar="FILE", help="write the full report as JSON")
        c.add_argument("--html", type=Path, metavar="FILE", help="write a page you can open in a browser")
        c.add_argument(
            "--fail-on-step-change", action="store_true", help="exit 1 if steps changed, even if outcomes hold"
        )
        c.add_argument(
            "--max-token-ratio", type=float, metavar="R", help="exit 1 if B clearly uses more than R times A's tokens"
        )
        c.add_argument(
            "--allow-unclear", action="store_true", help="exit 0 instead of 3 when there is not enough evidence"
        )
    return p


def plan_trials(o: argparse.Namespace) -> int:
    if not (0 < o.rate <= 1 and 0 < o.power < 1 and 0 < o.alpha < 0.5):
        print("firstfork: rate and power must be between 0 and 1, alpha between 0 and 0.5", file=sys.stderr)
        return 2
    n = trials_for(o.rate, o.power, o.alpha)
    print(f"{n or 'More than 300'} trials per version, for one scenario where version A never varies.")
    print("Treat this as a minimum: noise in A, or a correction for many scenarios, needs more.")
    return 0


def main(argv: list[str] | None = None) -> int:
    options = parser().parse_args(argv)
    if options.command == "plan":
        return plan_trials(options)
    try:
        if options.command == "demo":
            data = files("firstfork") / "demo"
            a, b = (parse_jsonl((data / f"{v}.jsonl").read_text(encoding="utf-8"), f"{v}.jsonl") for v in "ab")
        else:
            a, b = load(options.a), load(options.b)
        settings = Settings(options.alpha, options.margin, tuple(options.ignore))
        report = compare(a, b, settings)
        if options.json:
            options.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if options.html:
            options.html.write_text(render(report), encoding="utf-8")
    except (TraceError, OSError) as e:
        print(f"firstfork: {e}", file=sys.stderr)
        return 2
    print(describe(report))
    return exit_code(report, options)


if __name__ == "__main__":
    sys.exit(main())
