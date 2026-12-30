"""Uses a real log written by Inspect AI with its built-in mock model."""

import pytest

pytest.importorskip("inspect_ai", reason="needs firstfork[inspect]")

from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import includes
from inspect_ai.solver import generate, use_tools
from inspect_ai.tool import tool

from firstfork.compare import compare
from firstfork.traces import TraceError, load


@tool
def add():
    async def execute(x: int, y: int):
        """Add two numbers.

        Args:
            x: first number
            y: second number
        """
        return x + y

    return execute


def make_log(folder, y, fmt):
    outputs = []
    for _ in range(4):
        outputs.append(ModelOutput.for_tool_call("mockllm/model", "add", {"x": 1, "y": y}))
        outputs.append(ModelOutput.from_content("mockllm/model", "The answer is 3"))
    task = Task(
        dataset=[Sample("1+2?", target="3", id="sum")],
        solver=[use_tools(add()), generate()],
        scorer=includes(),
        epochs=4,
    )
    model = get_model("mockllm/model", custom_outputs=outputs)
    log = eval(task, model=model, log_dir=str(folder), log_format=fmt, display="none", max_samples=1)[0]
    assert log.status == "success"
    return log.location.removeprefix("file://")


@pytest.mark.parametrize("fmt", ["eval", "json"])
def test_reads_tool_calls_epochs_and_scores(tmp_path, fmt):
    runs = load(make_log(tmp_path, 2, fmt))
    assert [(r.scenario, r.trial, r.outcome) for r in runs] == [("sum", t, "pass") for t in (1, 2, 3, 4)]
    first, last = runs[0].steps
    assert (first.kind, first.name, first.args, first.result) == ("tool", "add", {"x": 1, "y": 2}, "3")
    assert last.kind == "reply"


def test_two_logs_can_be_compared(tmp_path):
    a, b = load(make_log(tmp_path / "a", 2, "eval")), load(make_log(tmp_path / "b", 5, "eval"))
    first = compare(a, b)["scenarios"][0]["steps"]["first"]
    assert (first["step"], first["field"]) == (1, "args")


def test_a_foreign_json_file_is_refused(tmp_path):
    path = tmp_path / "x.json"
    path.write_text('{"hello": 1}')
    with pytest.raises(TraceError, match="could not read"):
        load(path)
