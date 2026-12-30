import numpy as np
import pytest

from firstfork.compare import CHANGED, NO_CHANGE, TOO_FEW, Settings, compare
from firstfork.traces import Run, Step, TraceError


def runs(n, scenario="s", outcome="pass", names=("search", "plan"), args=None, tokens=100):
    steps = [Step("tool", name, (args or {}).get(name, {"q": 1}), {"found": 1}) for name in names]
    return [Run(scenario, t, outcome, [*steps, Step("reply")], 10.0 + t, tokens + t) for t in range(n)]


def first(a, b, **settings):
    return compare(a, b, Settings(**settings))["scenarios"][0]["steps"]


@pytest.mark.parametrize(
    ("changed", "step", "field"),
    [
        ({"names": ("search", "search", "plan")}, 2, "extra"),
        ({"names": ("search", "details")}, 2, "name"),
        ({"args": {"plan": {"q": 2}}}, 2, "args"),
        ({"names": ("details", "plan")}, 1, "name"),
    ],
)
def test_finds_the_step_and_field(changed, step, field):
    out = first(runs(5), runs(5, **changed))
    assert out["status"] == CHANGED
    assert (out["first"]["step"], out["first"]["field"]) == (step, field)


def test_a_missing_step_is_found_where_it_should_have_been():
    out = first(runs(5), runs(5, names=("search",)))
    assert out["first"]["step"] == 2


def test_two_trials_are_too_few_to_flag_anything():
    out = first(runs(2), runs(2, names=("other",)))
    assert out["status"] == TOO_FEW and out["first"] is None


def test_identical_runs_show_no_change_but_say_how_little_is_known():
    report = compare(runs(4), runs(4))
    assert report["scenarios"][0]["steps"]["status"] == NO_CHANGE
    assert report["outcome"]["verdict"] == "not_enough_evidence"


def test_noise_inside_a_is_not_a_change():
    mixed = [*runs(3), *runs(6, args={"plan": {"q": 2}})[3:]]
    assert first(mixed, mixed)["status"] == NO_CHANGE


def test_ignored_keys():
    b = runs(5, args={"search": {"q": 1, "time": 5}})
    assert first(runs(5), b)["status"] == CHANGED
    assert first(runs(5), b, ignore=("time",))["status"] == NO_CHANGE


def test_verdicts():
    many = [r for i in range(30) for r in runs(5, f"s{i}")]
    bad = [r for i in range(30) for r in runs(5, f"s{i}", outcome="fail" if i < 6 else "pass")]
    assert compare(many, many)["outcome"]["verdict"] == "not_worse"
    assert compare(many, bad)["outcome"]["verdict"] == "worse"
    assert compare(bad, many)["outcome"]["p_better"] < 0.05
    assert compare(runs(5, outcome=None), runs(5))["outcome"]["verdict"] == "no_outcomes"


def test_scenarios_only_one_side_has_are_listed_not_compared():
    report = compare([*runs(4), *runs(4, "only-a")], runs(4))
    assert report["only_in_a"] == ["only-a"] and len(report["scenarios"]) == 1
    with pytest.raises(TraceError, match="no scenario in common"):
        compare(runs(4), runs(4, "other"))


def test_false_alarms_stay_near_the_level_when_nothing_changed():
    """Two draws from the same noisy agent, 400 times. At level 0.05 about 20 alarms, never far more."""
    rng = np.random.default_rng(3)

    def draw(n):
        out = []
        for t in range(n):
            steps = [Step("tool", "search", {"limit": int(rng.integers(3))}, int(rng.integers(2)))]
            if rng.random() < 0.4:
                steps.append(Step("tool", "details"))
            out.append(Run("s", t, "pass", [*steps, Step("reply")]))
        return out

    alarms = sum(first(draw(5), draw(5), seed=i)["status"] == CHANGED for i in range(400))
    assert alarms <= 32  # 99.5% of the time a true rate of 0.05 gives at most 32
