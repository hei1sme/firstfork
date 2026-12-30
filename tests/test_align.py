from firstfork.align import GAP, align, canonical, table
from firstfork.traces import Run, Step


def run(*names, trial=1, results=None):
    steps = [Step("tool", n, {"q": 1}, (results or {}).get(n, "ok")) for n in names]
    return Run("s", trial, "pass", [*steps, Step("reply")])


def columns(runs, field):
    return [(c["step"], c["values"]) for c in table(runs) if c["field"] == field]


def test_key_order_and_ignored_keys_do_not_matter():
    a, b = {"x": 1, "deep": [{"id": 7, "y": 2}]}, {"deep": [{"y": 2, "id": 8}], "x": 1}
    assert canonical(a) != canonical(b)
    assert canonical(a, frozenset({"id"})) == canonical(b, frozenset({"id"}))


def test_alignment_survives_an_inserted_step():
    a, b = [("s", "", ""), ("p", "", "")], [("s", "", ""), ("x", "", ""), ("p", "", "")]
    cost, pairs = align(a, b)
    assert pairs == [(0, 0), (None, 1), (1, 2)]
    assert cost == 0.6


def test_repeat_counts_as_the_later_step():
    one, two = [("s", "", "")], [("s", "", ""), ("s", "", "")]
    assert align(one, two)[1] == [(0, 0), (None, 1)]
    assert align(two, one)[1] == [(0, 0), (1, None)]


def test_extra_step_gets_its_own_column_and_number():
    runs = [run("s", "p"), run("s", "p"), run("s", "p"), run("s", "x", "p")]
    extra = [c for c in columns(runs, "extra") if set(c[1]) != {GAP}]
    assert extra == [(2, [GAP, GAP, GAP, "x"])]
    assert columns(runs, "name")[1] == (2, ["p"] * 4)


def test_columns_do_not_depend_on_the_order_of_the_runs():
    runs = [run("s", "p"), run("s", "x", "p"), run("p"), run("s", "p", results={"p": "other"})]
    order = [2, 0, 3, 1]
    forward, shuffled = table(runs), table([runs[i] for i in order])
    assert [c["field"] for c in forward] == [c["field"] for c in shuffled]
    for f, s in zip(forward, shuffled, strict=True):
        assert [f["values"][i] for i in order] == s["values"]


def test_run_without_steps():
    assert columns([Run("s", 1, None), Run("s", 2, None)], "name") == []
