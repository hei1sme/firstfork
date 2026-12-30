import json

import pytest

from firstfork.cli import main
from firstfork.traces import Run, Step, dump_jsonl


def write(path, trials=5, scenarios=30, failing=0, tokens=100, tool="search"):
    runs = [
        Run(f"s{s}", t, "fail" if s < failing else "pass", [Step("tool", tool), Step("reply")], tokens=tokens + t)
        for s in range(scenarios)
        for t in range(trials)
    ]
    path.write_text(dump_jsonl(runs), encoding="utf-8")
    return str(path)


def test_exit_codes(tmp_path, capsys):
    a, same = write(tmp_path / "a"), write(tmp_path / "same")
    worse, few = write(tmp_path / "worse", failing=8), write(tmp_path / "few", trials=1, scenarios=2)
    assert main(["compare", a, same]) == 0
    assert main(["compare", a, worse]) == 1
    assert main(["compare", few, few]) == 3
    assert main(["compare", few, few, "--allow-unclear"]) == 0
    assert "NOT ENOUGH EVIDENCE" in capsys.readouterr().out
    assert main(["compare", a, str(tmp_path / "missing")]) == 2
    assert "no such file" in capsys.readouterr().err


def test_optional_limits(tmp_path):
    a = write(tmp_path / "a")
    moved, costly = write(tmp_path / "m", tool="browse"), write(tmp_path / "c", tokens=200)
    assert main(["compare", a, moved]) == 0
    assert main(["compare", a, moved, "--fail-on-step-change"]) == 1
    assert main(["compare", a, costly]) == 0
    assert main(["compare", a, costly, "--max-token-ratio", "1.2"]) == 1


def test_bad_settings_are_an_input_error(tmp_path):
    a = write(tmp_path / "a")
    assert main(["compare", a, a, "--alpha", "2"]) == 2


def test_demo_writes_reports(tmp_path, capsys):
    page, data = tmp_path / "r.html", tmp_path / "r.json"
    assert main(["demo", "--html", str(page), "--json", str(data)]) == 1
    assert "STEPS CHANGED" in capsys.readouterr().out
    assert json.loads(data.read_text())["outcome"]["verdict"] == "worse"
    assert "/*REPORT*/null" not in page.read_text()


def test_trace_text_cannot_break_out_of_the_page(tmp_path):
    evil = "</script><script>alert(1)</script>"
    a, page = write(tmp_path / "a", tool=evil, scenarios=1), tmp_path / "r.html"
    main(["compare", a, a, "--html", str(page)])
    assert evil not in page.read_text()


@pytest.mark.parametrize("args", [[], ["compare", "one"]])
def test_usage_errors_exit_2(args):
    with pytest.raises(SystemExit) as e:
        main(args)
    assert e.value.code == 2


def test_plan(capsys):
    assert main(["plan", "--rate", "1"]) == 0
    assert capsys.readouterr().out.startswith("4 trials per version")
    assert main(["plan", "--rate", "2"]) == 2
