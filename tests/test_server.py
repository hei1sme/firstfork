"""Needs a PostgreSQL it may write to: set TEST_DATABASE_URL. Skipped without it; CI always sets it."""

import os
import threading
import time

import pytest

URL = os.environ.get("TEST_DATABASE_URL")
if not URL:
    pytest.skip("TEST_DATABASE_URL is not set", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from firstfork.traces import Run, Step, dump_jsonl  # noqa: E402


@pytest.fixture(scope="module")
def client():
    os.environ["DATABASE_URL"] = URL
    from firstfork.server import app

    with TestClient(app) as c:
        yield c


def upload(client, tool, name="runs"):
    runs = [Run("s", t, "pass", [Step("tool", tool, {"q": "phở"}), Step("reply")], 5.5, 10 + t) for t in range(5)]
    return client.post("/api/run-sets", json={"name": name, "jsonl": dump_jsonl(runs)})


def test_upload_compare_and_read_back(client):
    a, b = upload(client, "search", "a").json(), upload(client, "browse", "b").json()
    assert a["runs"] == 5
    made = client.post("/api/comparisons", json={"name": "x", "a": a["id"], "b": b["id"]})
    assert made.status_code == 201
    saved = client.get(f"/api/comparisons/{made.json()['id']}").json()
    assert saved["report"] == made.json()["report"]
    first = saved["report"]["scenarios"][0]["steps"]["first"]
    assert (first["step"], first["field"]) == (1, "name")
    newest = client.get("/api/comparisons").json()[0]
    assert (newest["a"], newest["b"], newest["verdict"]) == ("a", "b", "not_enough_evidence")


def test_bad_uploads_leave_nothing_behind(client):
    good = dump_jsonl([Run("s", 1, None, [])])
    assert client.post("/api/run-sets", json={"name": "x", "jsonl": "{"}).status_code == 422
    nul = good.replace('"s"', '"s\\u0000"')
    assert client.post("/api/run-sets", json={"name": "nul-test", "jsonl": nul}).status_code == 422
    import psycopg

    with psycopg.connect(URL) as con:
        assert con.execute("SELECT count(*) FROM run_sets WHERE name = 'nul-test'").fetchone()[0] == 0


def test_unknown_ids_and_bad_settings(client):
    assert client.get("/api/comparisons/999999").status_code == 404
    assert client.post("/api/comparisons", json={"name": "x", "a": 999999, "b": 999999}).status_code == 404
    a = upload(client, "search").json()["id"]
    assert client.post("/api/comparisons", json={"name": "x", "a": a, "b": a, "alpha": 3}).status_code == 422


def test_page_and_health(client):
    assert "firstfork" in client.get("/").text
    assert client.get("/healthz").json() == {"ok": True}


def test_a_new_comparison_can_be_read_at_once(client):
    """Over a real socket. The test client waits for the whole request, which once hid a late commit."""
    import httpx
    import uvicorn

    from firstfork.server import app

    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    a = upload(client, "search").json()["id"]
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}") as http:
            for _ in range(15):
                made = http.post("/api/comparisons", json={"name": "x", "a": a, "b": a})
                assert http.get(f"/api/comparisons/{made.json()['id']}").status_code == 200
    finally:
        server.should_exit = True
        thread.join(5)
