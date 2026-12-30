import json

import pytest

from firstfork.traces import TraceError, dump_jsonl, load, parse_jsonl

GOOD = {"scenario": "s", "trial": 1, "outcome": "pass", "steps": [{"kind": "tool", "name": "search", "args": {"q": 1}}]}


def test_round_trip():
    runs = parse_jsonl(json.dumps(GOOD))
    assert parse_jsonl(dump_jsonl(runs)) == runs
    assert runs[0].steps[0].status == "ok" and runs[0].tokens is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"scenario": ""}, "'scenario'"),
        ({"trial": "1"}, "'trial'"),
        ({"outcome": "passed"}, "'outcome'"),
        ({"steps": None}, "'steps'"),
        ({"steps": [{"kind": "thought"}]}, "step 1: 'kind'"),
        ({"steps": [{"kind": "tool"}]}, "needs a 'name'"),
        ({"tokens": -1}, "'tokens'"),
        ({"duration_ms": True}, "'duration_ms'"),
    ],
)
def test_bad_runs_say_what_is_wrong_and_where(change, message):
    with pytest.raises(TraceError, match="line 2.*" + message):
        parse_jsonl(json.dumps(GOOD | {"trial": 0}) + "\n" + json.dumps(GOOD | change))


@pytest.mark.parametrize("text", ["", "{", "[1]", '{"scenario": NaN}', json.dumps(GOOD) + "\n" + json.dumps(GOOD)])
def test_unusable_files(text):
    with pytest.raises(TraceError):
        parse_jsonl(text)


def test_missing_file(tmp_path):
    with pytest.raises(TraceError, match="no such file"):
        load(tmp_path / "none.jsonl")
