"""The statistics. Every function here can be checked by hand on a small example."""

import functools
import itertools
import math

import numpy as np
from scipy import stats as sps

MAX_EXACT = 5000  # enumerate every relabelling up to this many, otherwise sample
SAMPLES = 4999


@functools.cache
def _every_relabelling(n_a: int, n_b: int) -> np.ndarray:
    rows = np.zeros((math.comb(n_a + n_b, n_a), n_a + n_b), dtype=bool)
    for k, chosen in enumerate(itertools.combinations(range(n_a + n_b), n_a)):
        rows[k, list(chosen)] = True  # the first combination is 0..n_a-1, the real one
    rows.setflags(write=False)  # shared between calls
    return rows


def relabellings(n_a: int, n_b: int, rng: np.random.Generator) -> np.ndarray:
    """Boolean rows, True where a run is called "A". Row 0 is always the real labelling."""
    if math.comb(n_a + n_b, n_a) <= MAX_EXACT:
        return _every_relabelling(n_a, n_b)
    order = rng.permuted(np.tile(np.arange(n_a + n_b), (SAMPLES, 1)), axis=1)
    return np.vstack([np.arange(n_a + n_b) < n_a, order < n_a])


def gap_sizes(columns: list[list[str]], labels: np.ndarray) -> np.ndarray:
    """How differently A and B behave in each column: 0 is the same mix of values, 1 is no value in common.

    This is the total variation distance. Shape of the result: relabellings x columns.
    """
    a, b = labels.astype(float), (~labels).astype(float)
    a /= a.sum(axis=1, keepdims=True)
    b /= b.sum(axis=1, keepdims=True)
    out = np.zeros((len(labels), len(columns)))
    for c, values in enumerate(columns):
        kinds = sorted(set(values))
        if len(kinds) == 1:
            continue
        member = np.array([[v == k for k in kinds] for v in values], dtype=float)
        out[:, c] = np.abs((a - b) @ member).sum(axis=1) / 2
    return out


def column_p_values(gaps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """p per column, corrected for looking at many columns, and the null spread of the best score.

    First, each column gets its own p: how often does a random relabelling give a gap at least this large
    *in this column*? A step that already varies within a version needs a bigger gap to stand out.
    Then the columns are compared together: how often does a random relabelling give *any* column a p this
    small? (This is the Westfall-Young min-p method.) Scores are 1 - p, so larger means more surprising.
    """
    rows = len(gaps)
    scores = np.zeros_like(gaps)
    for c in np.flatnonzero(gaps.any(axis=0)):  # a column without any gap stays at 0
        g = np.round(gaps[:, c], 9)  # equal gaps must compare as equal
        scores[:, c] = np.searchsorted(np.sort(g), g, side="left") / rows
    best = scores.max(axis=1)
    return np.array([(best >= s - 1e-12).mean() for s in scores[0]]), best


def smallest_possible_p(n_a: int, n_b: int) -> float:
    """The best p this many trials can ever give, when A and B never behave alike."""
    ways = math.comb(n_a + n_b, n_a)
    return (2 if n_a == n_b else 1) / ways


def trials_needed(alpha: float) -> int:
    """Trials per version below which one scenario can never reach alpha."""
    n = 2
    while smallest_possible_p(n, n) > alpha:
        n += 1
    return n


def chance_to_detect(rate: float, n: int, alpha: float = 0.05) -> float:
    """Chance of flagging a step that never varies in A and goes wrong in this share of B's runs.

    This is the best case. Any other variation in the scenario lowers it.
    """
    for k in range(1, n + 1):
        # With k odd runs, all in B, the gap is matched only when a relabelling puts all k on one side.
        if 2 * math.comb(n, k) <= alpha * math.comb(2 * n, k):
            return float(sps.binom.sf(k - 1, n, rate))  # chance of k or more odd runs
    return 0.0


def trials_for(rate: float, power: float = 0.8, alpha: float = 0.05, limit: int = 300) -> int | None:
    """Trials per version from which the chance to detect stays at or above `power`. None if over the limit."""
    enough = None
    for n in range(limit, 1, -1):
        if chance_to_detect(rate, n, alpha) < power:
            break
        enough = n
    return enough


def holm(p_values: list[float]) -> list[float]:
    """Holm's correction for testing several scenarios at once."""
    order = np.argsort(p_values, kind="stable")
    out, running, m = [0.0] * len(p_values), 0.0, len(p_values)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        out[i] = running
    return out


def suite_p(nulls: list[np.ndarray], rng: np.random.Generator, draws: int = 9999) -> float:
    """Did anything change anywhere? Each scenario gives its best scores, the real one first.

    Fisher's method: turn each score into that scenario's p, add up -log(p), and compare the total with
    totals from relabelling inside every scenario. A few very surprising scenarios are enough to stand out.
    """
    real, total = 0.0, np.zeros(draws)
    for scores in nulls:
        s = np.round(scores, 9)
        p = 1 - np.searchsorted(np.sort(s), s, side="left") / len(s)
        surprise = -np.log(p)
        real += surprise[0]
        total += rng.choice(surprise, size=draws)
    return float((1 + (total >= real - 1e-9).sum()) / (draws + 1))


def fisher_worse(pass_a: int, n_a: int, pass_b: int, n_b: int) -> float:
    """One-sided Fisher exact test: how surprising is B passing this rarely if it is no worse than A?"""
    return float(sps.fisher_exact([[pass_a, n_a - pass_a], [pass_b, n_b - pass_b]], alternative="greater").pvalue)


def pass_drop_p(cells: list[tuple[int, int, int, int]], direction: int, rng, draws: int = 9999) -> float:
    """Pooled one-sided test over scenarios. Each cell is (pass_a, n_a, pass_b, n_b).

    direction 1 asks whether B passes less often, -1 whether it passes more often. Results are only
    shuffled inside a scenario, so a hard scenario cannot be mistaken for a bad version.
    """
    real, total = 0.0, np.zeros(draws)
    for pass_a, n_a, pass_b, n_b in cells:
        real += pass_a / n_a - pass_b / n_b
        a = rng.hypergeometric(pass_a + pass_b, n_a + n_b - pass_a - pass_b, n_a, size=draws)
        total += a / n_a - (pass_a + pass_b - a) / n_b
    return float((1 + (direction * total >= direction * real - 1e-9).sum()) / (draws + 1))


def wilson(passed: int, n: int, z: float) -> tuple[float, float]:
    p, d = passed / n, 1 + z * z / n
    middle, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, middle - half), min(1.0, middle + half)


def pass_change_interval(pass_a: int, n_a: int, pass_b: int, n_b: int, level: float = 0.9) -> tuple[float, float]:
    """Newcombe's interval for (B's pass rate - A's). Stays wide on few trials even when all of them pass."""
    z = float(sps.norm.ppf(0.5 + level / 2))
    (la, ua), (lb, ub) = wilson(pass_a, n_a, z), wilson(pass_b, n_b, z)
    a, b = pass_a / n_a, pass_b / n_b
    low = b - a - math.sqrt((b - lb) ** 2 + (ua - a) ** 2)
    high = b - a + math.sqrt((ub - b) ** 2 + (a - la) ** 2)
    return low, high


def ratio_interval(pairs: list[tuple[list[float], list[float]]], level: float = 0.9) -> dict | None:
    """Typical B/A ratio of a cost signal, averaged over scenarios, with a Welch interval on the log scale."""
    diffs, variances, weights = [], [], []
    for a, b in pairs:
        if len(a) < 2 or len(b) < 2 or min(*a, *b) <= 0:
            continue
        la, lb = np.log(a), np.log(b)
        diffs.append(lb.mean() - la.mean())
        for x in (la, lb):
            variances.append(x.var(ddof=1) / len(x))
            weights.append(len(x) - 1)
    if not diffs:
        return None
    k, middle, v = len(diffs), float(np.mean(diffs)), np.array(variances)
    half = 0.0
    if v.sum() > 0:
        df = v.sum() ** 2 / (v**2 / np.array(weights)).sum()
        half = float(sps.t.ppf(0.5 + level / 2, df)) * math.sqrt(v.sum()) / k
    return {
        "ratio": math.exp(middle),
        "low": math.exp(middle - half),
        "high": math.exp(middle + half),
        "scenarios": k,
    }
