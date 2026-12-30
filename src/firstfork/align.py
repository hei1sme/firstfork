"""Line up all runs of one scenario so that the same step sits in the same column.

One run is chosen as the reference: the one closest to all others, from both versions together.
Choosing it without looking at the version labels matters. It is what keeps the permutation test
in stats.py fair, because swapping labels cannot change the columns.
"""

import json
from collections import Counter

from .traces import Run

GAP = "—"
SAME, NEW_RESULT, NEW_ARGS, NEW_NAME, SKIP = 0.0, 0.1, 0.3, 1.0, 0.6
FIELDS = ("name", "args", "result")


def canonical(value: object, ignore: frozenset[str] = frozenset()) -> str:
    """JSON text that does not depend on key order. Keys in `ignore` are removed at any depth."""

    def clean(v):
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items() if k not in ignore}
        if isinstance(v, list | tuple):
            return [clean(x) for x in v]
        return v

    return json.dumps(clean(value), sort_keys=True, ensure_ascii=False, default=str)


def keys(run: Run, ignore: frozenset[str] = frozenset()) -> list[tuple[str, str, str]]:
    """(name, args, result) for each step. Reply text is left out: its wording changes on every run."""
    out = []
    for s in run.steps:
        if s.kind == "tool":
            out.append((s.name, canonical(s.args, ignore), f"{s.status}: {canonical(s.result, ignore)}"))
        else:
            out.append((f"({s.kind})", "", ""))
    return out


def step_cost(a: tuple, b: tuple) -> float:
    if a[0] != b[0]:
        return NEW_NAME
    if a[1] != b[1]:
        return NEW_ARGS
    return SAME if a[2] == b[2] else NEW_RESULT


def align(ref: list[tuple], other: list[tuple]) -> tuple[float, list[tuple[int | None, int | None]]]:
    """Needleman-Wunsch. Returns the cost and pairs of indexes, with None for a step only one side has.

    On ties the earliest steps are matched, so an extra repeat counts as the later one.
    """
    n, m = len(ref), len(other)
    # best[i][j]: cheapest way to align ref[i:] with other[j:]
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n, -1, -1):
        for j in range(m, -1, -1):
            options = []
            if i < n and j < m:
                options.append(best[i + 1][j + 1] + step_cost(ref[i], other[j]))
            if i < n:
                options.append(best[i + 1][j] + SKIP)
            if j < m:
                options.append(best[i][j + 1] + SKIP)
            best[i][j] = min(options, default=0.0)
    pairs, i, j = [], 0, 0
    while i < n or j < m:
        here = best[i][j]
        if i < n and j < m and abs(here - best[i + 1][j + 1] - step_cost(ref[i], other[j])) < 1e-9:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif j < m and abs(here - best[i][j + 1] - SKIP) < 1e-9:
            pairs.append((None, j))
            j += 1
        else:
            pairs.append((i, None))
            i += 1
    return best[0][0], pairs


def table(runs: list[Run], ignore: frozenset[str] = frozenset()) -> list[dict]:
    """One dict per column, in order: {"field", "values": [one per run], "step": usual step number}.

    Columns for reference step i are: extra steps before it, then its name, args and result.
    """
    sequences = [keys(r, ignore) for r in runs]
    groups = Counter(map(tuple, sequences))
    distance = {s: sum(align(list(s), list(t))[0] * count for t, count in groups.items()) for s in groups}
    # Break ties by content, never by position in the input, which would leak the labels.
    ref = list(min(groups, key=lambda s: (round(distance[s], 9), s)))
    paths = {s: align(ref, list(s))[1] for s in groups}

    size = len(ref)
    extra = [[[] for _ in runs] for _ in range(size + 1)]
    matched: list[list[int | None]] = [[None] * len(runs) for _ in range(size)]
    before = [[0] * len(runs) for _ in range(size + 1)]  # steps this run took before slot i
    for r, sequence in enumerate(sequences):
        slot = 0
        for i, j in paths[tuple(sequence)]:
            if i is None:
                extra[slot][r].append(sequence[j][0])
            else:
                matched[i][r] = j
                before[i + 1][r] = before[i][r] + len(extra[i][r]) + (j is not None)
                slot = i + 1

    columns = []
    for i in range(size + 1):
        columns.append(
            {
                "field": "extra",
                "values": [" + ".join(names) or GAP for names in extra[i]],
                "step": _usual(before[i]) + 1,
            }
        )
        if i == size:
            break
        position = _usual([b + len(e) for b, e in zip(before[i], extra[i], strict=True)]) + 1
        for f, name in enumerate(FIELDS):
            values = []
            for r, sequence in enumerate(sequences):
                j = matched[i][r]
                if j is None:
                    values.append(GAP)
                elif f == 0:
                    values.append(sequence[j][0])
                else:
                    values.append(f"{sequence[j][0]} {sequence[j][f]}")
            columns.append({"field": name, "values": values, "step": position})
    return columns


def _usual(numbers: list[int]) -> int:
    """The most common value, the smaller one on ties."""
    counts = Counter(numbers)
    return min(counts, key=lambda k: (-counts[k], k))
