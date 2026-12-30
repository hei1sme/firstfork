"""Turn two sets of runs into a report: where do they first depart, and is B worse?"""

import functools
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from . import __version__, stats
from .align import table
from .traces import Run, TraceError

CHANGED, NO_CHANGE, TOO_FEW = "changed", "no_change_found", "too_few_trials"
WORSE, NOT_WORSE, UNCLEAR, UNJUDGED = "worse", "not_worse", "not_enough_evidence", "no_outcomes"
EXIT = {NOT_WORSE: 0, WORSE: 1, UNCLEAR: 3, UNJUDGED: 3}  # 2 is taken by command-line errors


@dataclass(frozen=True)
class Settings:
    alpha: float = 0.05
    margin: float = 0.05  # the drop in pass rate you are willing to accept
    ignore: tuple[str, ...] = ()  # argument or result keys that change on every run, such as timestamps
    seed: int = 0

    def __post_init__(self):
        if not 0 < self.alpha < 0.5:
            raise TraceError("alpha must be between 0 and 0.5")
        if not 0 < self.margin < 1:
            raise TraceError("margin must be between 0 and 1")


def by_scenario(runs: list[Run]) -> dict[str, list[Run]]:
    groups = defaultdict(list)
    for r in runs:
        groups[r.scenario].append(r)
    return dict(groups)


def first_departure(a: list[Run], b: list[Run], settings: Settings, labels: np.ndarray) -> tuple[dict, np.ndarray]:
    """Compare the steps of one scenario. Also returns the null spread needed for the suite-level test."""
    runs = [*a, *b]
    columns = table(runs, frozenset(settings.ignore))
    gaps = stats.gap_sizes([c["values"] for c in columns], labels)
    p, null = stats.column_p_values(gaps)
    shown = []
    for i, c in enumerate(columns):
        mix_a, mix_b = Counter(c["values"][: len(a)]), Counter(c["values"][len(a) :])
        if c["field"] == "extra" and len(mix_a | mix_b) == 1:
            continue  # nobody has an extra step here
        shown.append(
            {
                "step": c["step"],
                "field": c["field"],
                "gap": round(float(gaps[0][i]), 4),
                "p": round(float(p[i]), 5),
                "a": mix_a.most_common(),
                "b": mix_b.most_common(),
            }
        )
    first = next((c for c in shown if c["p"] <= settings.alpha), None)
    if first:
        status = CHANGED
    elif stats.smallest_possible_p(len(a), len(b)) > settings.alpha:
        status = TOO_FEW
    else:
        status = NO_CHANGE
    p_any = float((null >= null[0] - 1e-9).mean())
    return {"status": status, "p": round(p_any, 5), "first": first, "columns": shown}, null


def compare(runs_a: list[Run], runs_b: list[Run], settings: Settings | None = None) -> dict:
    settings = settings or Settings()
    rng = np.random.default_rng(settings.seed)
    relabellings = functools.cache(lambda n_a, n_b: stats.relabellings(n_a, n_b, rng))
    groups_a, groups_b = by_scenario(runs_a), by_scenario(runs_b)
    shared = [s for s in groups_a if s in groups_b]
    if not shared:
        raise TraceError("the two versions have no scenario in common")

    scenarios, nulls, cells = [], [], []
    for name in shared:
        a, b = groups_a[name], groups_b[name]
        steps, null = first_departure(a, b, settings, relabellings(len(a), len(b)))
        nulls.append(null)
        judged_a, judged_b = ([r.outcome for r in side if r.outcome] for side in (a, b))
        outcome = None
        if judged_a and judged_b:
            cell = (judged_a.count("pass"), len(judged_a), judged_b.count("pass"), len(judged_b))
            cells.append(cell)
            outcome = {
                "pass_a": cell[0],
                "n_a": cell[1],
                "pass_b": cell[2],
                "n_b": cell[3],
                "p_worse": round(stats.fisher_worse(*cell), 5),
            }
        scenarios.append({"scenario": name, "trials_a": len(a), "trials_b": len(b), "steps": steps, "outcome": outcome})
    for s, adjusted in zip(scenarios, stats.holm([s["steps"]["p"] for s in scenarios]), strict=True):
        s["steps"]["p_adjusted"] = round(adjusted, 5)

    p_suite = stats.suite_p(nulls, rng)
    changed = [s for s in scenarios if s["steps"]["status"] == CHANGED]
    return {
        "firstfork": __version__,
        "settings": asdict(settings),
        "outcome": judge_outcomes(cells, settings, rng),
        "steps": {
            "p_any_change": round(p_suite, 5),
            "changed_somewhere": p_suite <= settings.alpha,
            "scenarios_flagged": len(changed),
            # With no real change, about alpha of the scenarios are flagged anyway.
            "flags_expected_by_chance": round(settings.alpha * len(shared), 1),
            "scenarios_confirmed": sum(s["steps"]["p_adjusted"] <= settings.alpha for s in changed),
        },
        "cost": {
            key: stats.ratio_interval([(_numbers(groups_a[s], key), _numbers(groups_b[s], key)) for s in shared])
            for key in ("duration_ms", "tokens", "cost_usd")
        },
        "scenarios": scenarios,
        "only_in_a": sorted(set(groups_a) - set(groups_b)),
        "only_in_b": sorted(set(groups_b) - set(groups_a)),
    }


def judge_outcomes(cells: list[tuple[int, int, int, int]], settings: Settings, rng) -> dict:
    if not cells:
        return {"verdict": UNJUDGED}
    pass_a, n_a, pass_b, n_b = (sum(c[i] for c in cells) for i in range(4))
    low, high = stats.pass_change_interval(pass_a, n_a, pass_b, n_b)
    p_worse = stats.pass_drop_p(cells, 1, rng)
    if p_worse <= settings.alpha:
        verdict = WORSE
    elif low > -settings.margin:
        verdict = NOT_WORSE
    else:
        verdict = UNCLEAR
    return {
        "verdict": verdict,
        "pass_a": pass_a,
        "n_a": n_a,
        "pass_b": pass_b,
        "n_b": n_b,
        "change": round(pass_b / n_b - pass_a / n_a, 4),
        "low": round(low, 4),
        "high": round(high, 4),
        "p_worse": round(p_worse, 5),
        "p_better": round(stats.pass_drop_p(cells, -1, rng), 5),
    }


def _numbers(runs: list[Run], key: str) -> list[float]:
    return [v for r in runs if (v := getattr(r, key)) is not None]
