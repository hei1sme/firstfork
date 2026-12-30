"""The report page. The same HTML serves the command line (data built in) and the server (data fetched)."""

import json
from importlib.resources import files


def render(report: dict | None = None) -> str:
    html = (files("firstfork") / "page.html").read_text(encoding="utf-8")
    # Trace text is untrusted: "<" must not be able to close the script element.
    data = json.dumps(report, ensure_ascii=False).replace("<", "\\u003c")
    return html.replace("/*REPORT*/null", data)
