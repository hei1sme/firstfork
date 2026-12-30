"""Runs and steps, and how to read them from a file."""

import json
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

OUTCOMES = ("pass", "fail", None)
KINDS = ("tool", "reply", "error")


class TraceError(ValueError):
    """The input is not usable. The message says where and why."""


@dataclass
class Step:
    kind: str  # "tool", "reply" or "error"
    name: str = ""  # tool name; empty for a reply or an error
    args: object = None
    result: object = None
    status: str = "ok"


@dataclass
class Run:
    scenario: str
    trial: int
    outcome: str | None  # "pass", "fail", or None when nobody judged the run
    steps: list[Step] = field(default_factory=list)
    duration_ms: float | None = None
    tokens: int | None = None
    cost_usd: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def run_from_dict(data: dict, where: str = "run") -> Run:
    if not isinstance(data, dict):
        raise TraceError(f"{where}: expected an object")
    scenario, trial, steps = data.get("scenario"), data.get("trial"), data.get("steps")
    if not isinstance(scenario, str) or not scenario:
        raise TraceError(f"{where}: 'scenario' must be a non-empty string")
    if not isinstance(trial, int) or isinstance(trial, bool):
        raise TraceError(f"{where}: 'trial' must be an integer")
    if data.get("outcome") not in OUTCOMES:
        raise TraceError(f'{where}: \'outcome\' must be "pass", "fail" or null')
    if not isinstance(steps, list):
        raise TraceError(f"{where}: 'steps' must be a list")
    parsed = []
    for i, s in enumerate(steps, 1):
        if not isinstance(s, dict) or s.get("kind") not in KINDS:
            raise TraceError(f"{where}, step {i}: 'kind' must be one of {', '.join(KINDS)}")
        if s["kind"] == "tool" and not s.get("name"):
            raise TraceError(f"{where}, step {i}: a tool step needs a 'name'")
        parsed.append(Step(s["kind"], s.get("name") or "", s.get("args"), s.get("result"), s.get("status") or "ok"))
    numbers = {}
    for key in ("duration_ms", "tokens", "cost_usd"):
        value = data.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int | float) or not value >= 0):
            raise TraceError(f"{where}: '{key}' must be a number of 0 or more, or null")
        numbers[key] = value
    return Run(scenario, trial, data.get("outcome"), parsed, **numbers)


def _no_constants(name: str):
    raise ValueError(f"{name} is not JSON")  # Python would accept NaN and Infinity


def parse_jsonl(text: str, source: str = "input") -> list[Run]:
    runs, seen = [], set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        where = f"{source} line {number}"
        try:
            data = json.loads(line, parse_constant=_no_constants)
        except (ValueError, RecursionError) as e:
            raise TraceError(f"{where}: not valid JSON") from e
        run = run_from_dict(data, where)
        if (run.scenario, run.trial) in seen:
            raise TraceError(f"{where}: scenario '{run.scenario}' trial {run.trial} appears twice")
        seen.add((run.scenario, run.trial))
        runs.append(run)
    if not runs:
        raise TraceError(f"{source}: no runs found")
    return runs


def dump_jsonl(runs: list[Run]) -> str:
    return "".join(json.dumps(r.to_dict(), ensure_ascii=False) + "\n" for r in runs)


def load(path: str | Path) -> list[Run]:
    """Read our JSONL format, or an Inspect AI log (.eval, or .json written by Inspect)."""
    path = Path(path)
    if not path.is_file():
        raise TraceError(f"{path}: no such file")
    if path.suffix == ".eval" or zipfile.is_zipfile(path) or path.suffix == ".json":
        from .inspect_log import load_inspect

        return load_inspect(path)
    try:
        return parse_jsonl(path.read_text(encoding="utf-8"), path.name)
    except UnicodeDecodeError as e:
        raise TraceError(f"{path.name}: not a UTF-8 text file") from e
