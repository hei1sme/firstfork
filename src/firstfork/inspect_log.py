"""Import Inspect AI logs through Inspect's own reader. Needs `pip install firstfork[inspect]`."""

from pathlib import Path

from .traces import Run, Step, TraceError


def outcome_of(sample) -> str | None:
    """Pass or fail from the sample's score. Anything that is not clearly one of them stays unjudged."""
    if sample.error:
        return "fail"
    values = [s.value for s in (sample.scores or {}).values()]
    if len(values) != 1:  # none, or several scorers: we cannot know which one decides
        return None
    value = values[0]
    if value in ("C", True, 1):
        return "pass"
    if value in ("I", "N", False, 0):
        return "fail"
    return None


def load_inspect(path: Path) -> list[Run]:
    try:
        from inspect_ai.log import read_eval_log
    except ImportError as e:
        raise TraceError("Reading Inspect logs needs an extra package: pip install 'firstfork[inspect]'") from e
    try:
        log = read_eval_log(str(path), resolve_attachments=True)
    except Exception as e:  # Inspect raises several unrelated types for a damaged or foreign file
        raise TraceError(f"{path.name}: Inspect could not read this log ({type(e).__name__})") from e
    runs = []
    for sample in log.samples or []:
        steps = [
            Step("tool", e.function, e.arguments, str(e.result), "error" if e.error else "ok")
            for e in sample.events
            if e.event == "tool"
        ]
        steps.append(Step("error") if sample.error else Step("reply", result=sample.output.completion))
        usage = [u.total_tokens for u in (sample.model_usage or {}).values()]
        runs.append(
            Run(
                scenario=str(sample.id),
                trial=sample.epoch,
                outcome=outcome_of(sample),
                steps=steps,
                duration_ms=sample.total_time * 1000 if sample.total_time is not None else None,
                tokens=sum(usage) if usage else None,
            )
        )
    if not runs:
        raise TraceError(f"{path.name}: the log has no samples")
    return runs
