"""Shadow's own first divergence, for score.py. Runs in a separate environment with `shadow-diff` installed.

Reads pairs of runs from stdin, each run a list of [tool name, arguments as JSON]. Writes, for each pair,
the 1-based turn Shadow names on each side, or null.
"""

import json
import sys

from shadow import _core
from shadow.align import first_divergence


def records(run: list[list[str]]) -> list[dict]:
    """One request and response per step. Reply text is a constant, so wording never counts against Shadow."""
    out = []

    def add(kind: str, payload: dict) -> None:
        out.append(
            {
                "version": "0.1",
                "id": _core.content_id(payload),
                "kind": kind,
                "ts": "2026-01-01T00:00:00.000Z",
                "parent": out[-1]["id"] if out else None,
                "payload": payload,
            }
        )

    add("metadata", {"sdk": {"name": "firstfork-baseline"}})
    for i, (name, args) in enumerate(run):
        tool = not name.startswith("(")
        block = (
            {"type": "tool_use", "id": f"t{i}", "name": name, "input": json.loads(args)}
            if tool
            else {"type": "text", "text": name}
        )
        add("chat_request", {"model": "m", "messages": [{"role": "user", "content": f"step {i}"}], "params": {}})
        add(
            "chat_response",
            {
                "model": "m",
                "content": [block],
                "stop_reason": "tool_use" if tool else "end_turn",
                "latency_ms": 1,
                "usage": {"input_tokens": 1, "output_tokens": 1, "thinking_tokens": 0},
            },
        )
    return out


answers = []
for a, b in json.load(sys.stdin):
    d = first_divergence(records(a), records(b))
    answers.append(None if d is None else [d.baseline_turn + 1, d.candidate_turn + 1])
json.dump(answers, sys.stdout)
