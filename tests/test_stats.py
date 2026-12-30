import math

import numpy as np
import pytest

from firstfork import stats

RNG = np.random.default_rng(0)


def p_of(columns, n_a, n_b):
    return stats.column_p_values(stats.gap_sizes(columns, stats.relabellings(n_a, n_b, RNG)))[0]


def test_every_relabelling_once_with_the_real_one_first():
    rows = stats.relabellings(3, 2, RNG)
    assert rows[0].tolist() == [True, True, True, False, False]
    assert len({tuple(r) for r in rows}) == len(rows) == math.comb(5, 3)


@pytest.mark.parametrize(("n", "p"), [(2, 2 / 6), (3, 2 / 20), (4, 2 / 70), (5, 2 / 252)])
def test_total_change_reaches_exactly_the_smallest_possible_p(n, p):
    assert p_of([["x"] * n + ["y"] * n], n, n)[0] == pytest.approx(p)
    assert stats.smallest_possible_p(n, n) == pytest.approx(p)


def test_four_trials_are_the_least_that_can_reach_five_percent():
    assert stats.trials_needed(0.05) == 4


def test_a_noisy_column_needs_more_than_a_quiet_one():
    noisy = ["x", "y", "x", "y", "x", "x", "z", "x", "z", "x"]
    quiet = ["k"] * 5 + ["m"] * 5
    p = p_of([noisy, quiet], 5, 5)
    assert p[0] > 0.05 > p[1]


def test_noise_in_one_column_raises_the_bar_for_all():
    """The price of looking at many columns: a total change at 4 trials no longer passes beside a noisy column."""
    noisy = ["x", "y", "x", "y", "x", "z", "x", "z"]
    quiet = ["k"] * 4 + ["m"] * 4
    assert p_of([quiet], 4, 4)[0] < 0.05 < p_of([noisy, quiet], 4, 4)[1]


def test_same_mix_is_never_a_change():
    assert p_of([["x", "y", "y", "x"]], 2, 2)[0] == 1.0


def test_sampled_relabellings_agree_with_exact_ones():
    values = ["x"] * 9 + ["y"] + ["x"] * 4 + ["y"] * 6  # 20 runs is past the exact limit
    p = p_of([values], 10, 10)[0]
    exact = 2 * stats.fisher_worse(9, 10, 4, 10)
    assert p == pytest.approx(exact, abs=0.02)


def test_holm_by_hand():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_fisher_by_hand():
    assert stats.fisher_worse(3, 3, 0, 3) == pytest.approx(1 / 20)


def test_pass_drop_is_one_sided_and_compares_within_scenarios():
    drop = [(5, 5, 0, 5)] * 3
    assert stats.pass_drop_p(drop, 1, RNG) < 0.001
    assert stats.pass_drop_p(drop, -1, RNG) > 0.99
    # One hard and one easy scenario, no difference between versions.
    assert stats.pass_drop_p([(5, 5, 5, 5), (0, 5, 0, 5)], 1, RNG) == 1.0


def test_interval_stays_wide_when_few_trials_all_pass():
    low, high = stats.pass_change_interval(3, 3, 3, 3)
    assert low < -0.4 and high > 0.4
    low, _ = stats.pass_change_interval(150, 150, 150, 150)
    assert low > -0.05


def test_cost_ratio():
    out = stats.ratio_interval([([100, 110, 90], [200, 220, 180]), ([10, 11, 9], [20, 22, 18])])
    assert out["ratio"] == pytest.approx(2)
    assert 1.5 < out["low"] < 2 < out["high"] < 2.6
    assert stats.ratio_interval([([1], [2])]) is None


def test_suite_test_sees_a_few_changed_scenarios_among_quiet_ones():
    """Three complete changes at 5 trials, next to seven scenarios that vary the same way in both versions."""
    labels = stats.relabellings(5, 5, RNG)
    noisy = ["x", "y", "x", "x", "x", "x", "y", "x", "x", "x"]

    def null(values):
        return stats.column_p_values(stats.gap_sizes([values, noisy], labels))[1]

    changed, quiet = null(["k"] * 5 + ["m"] * 5), null(["k"] * 10)
    assert stats.suite_p([changed] * 3 + [quiet] * 7, RNG) < 0.01
    assert stats.suite_p([quiet] * 10, RNG) > 0.05


def test_chance_to_detect_matches_a_simulation_with_the_real_test():
    n, rate, rng = 6, 0.6, np.random.default_rng(1)
    labels = stats.relabellings(n, n, rng)
    hits = 0
    for _ in range(1500):
        b = ["bad" if x else "ok" for x in rng.random(n) < rate]
        hits += stats.column_p_values(stats.gap_sizes([["ok"] * n + b], labels))[0][0] <= 0.05
    assert stats.chance_to_detect(rate, n) == pytest.approx(hits / 1500, abs=0.04)


def test_planning_more_trials_for_rarer_faults():
    assert stats.trials_for(1.0) == 4
    needed = [stats.trials_for(r) for r in (0.9, 0.7, 0.5, 0.3)]
    assert needed == sorted(needed) and needed[0] > 4
    n = needed[2]
    assert stats.chance_to_detect(0.5, n) >= 0.8 > stats.chance_to_detect(0.5, n - 1)
    assert stats.trials_for(0.001) is None
