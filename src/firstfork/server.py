"""HTTP service: stores runs and comparisons in PostgreSQL and serves the report page.

There are no accounts. Anyone who can reach the port can read and add data, so keep it on localhost.
"""

import json
import os
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from psycopg.rows import dict_row
from psycopg.types.json import Json
from pydantic import BaseModel, Field

from .compare import Settings, compare
from .page import render
from .traces import TraceError, parse_jsonl, run_from_dict

MAX_TEXT = 20_000_000
SCHEMA = """
CREATE TABLE IF NOT EXISTS run_sets (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY, name TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS runs (
  run_set_id BIGINT NOT NULL REFERENCES run_sets(id) ON DELETE CASCADE,
  scenario TEXT NOT NULL, trial INTEGER NOT NULL, outcome TEXT CHECK (outcome IN ('pass', 'fail')),
  duration_ms DOUBLE PRECISION, tokens BIGINT, cost_usd DOUBLE PRECISION, steps JSONB NOT NULL,
  PRIMARY KEY (run_set_id, scenario, trial));
CREATE TABLE IF NOT EXISTS comparisons (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY, name TEXT NOT NULL,
  a BIGINT NOT NULL REFERENCES run_sets(id), b BIGINT NOT NULL REFERENCES run_sets(id),
  report JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now());
"""
COLUMNS = "scenario, trial, outcome, duration_ms, tokens, cost_usd, steps"


def connect() -> psycopg.Connection:
    url = os.environ.get("DATABASE_URL", "postgresql://firstfork:firstfork@127.0.0.1:5432/firstfork")
    return psycopg.connect(url, row_factory=dict_row, connect_timeout=5)


def database() -> Iterator[psycopg.Connection]:
    """One connection and one transaction per request, undone on error.

    FastAPI runs the code after `yield` only when the response is already on its way. So handlers that write
    must commit themselves, or a client could ask for a new row before it is saved.
    """
    with connect() as con:
        yield con


Database = Annotated[psycopg.Connection, Depends(database)]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    for attempt in range(10):  # the database container may still be starting
        try:
            with connect() as con:
                con.execute(SCHEMA)
            break
        except psycopg.OperationalError:
            if attempt == 9:
                raise
            time.sleep(1)
    yield


app = FastAPI(title="firstfork", lifespan=lifespan)


class NewRunSet(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    jsonl: str = Field(max_length=MAX_TEXT)


class NewComparison(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    a: int
    b: int
    alpha: float = 0.05
    margin: float = 0.05
    ignore: list[str] = []


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return render()


@app.get("/healthz")
def healthz(con: Database) -> dict:
    con.execute("SELECT 1")
    return {"ok": True}


@app.post("/api/run-sets", status_code=201)
def add_run_set(new: NewRunSet, con: Database) -> dict:
    try:
        runs = parse_jsonl(new.jsonl, new.name)
    except TraceError as e:
        raise HTTPException(422, str(e)) from e
    try:
        set_id = con.execute("INSERT INTO run_sets (name) VALUES (%s) RETURNING id", (new.name,)).fetchone()["id"]
        rows = []
        for r in runs:
            d = r.to_dict()
            values = (d["scenario"], d["trial"], d["outcome"], d["duration_ms"], d["tokens"], d["cost_usd"])
            rows.append((set_id, *values, Json(d["steps"])))
        with con.cursor() as cur:
            cur.executemany(f"INSERT INTO runs (run_set_id, {COLUMNS}) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)", rows)
    except psycopg.DataError as e:  # for example a NUL character or a number that does not fit
        raise HTTPException(422, "PostgreSQL cannot store a value in this file") from e
    con.commit()
    return {"id": set_id, "runs": len(runs)}


def load_runs(con: psycopg.Connection, set_id: int) -> list:
    rows = con.execute(f"SELECT {COLUMNS} FROM runs WHERE run_set_id = %s ORDER BY scenario, trial", (set_id,))
    runs = [run_from_dict(r) for r in rows]
    if not runs:
        raise HTTPException(404, f"There is no run set {set_id}")
    return runs


@app.post("/api/comparisons", status_code=201)
def add_comparison(new: NewComparison, con: Database) -> dict:
    a, b = load_runs(con, new.a), load_runs(con, new.b)
    try:
        report = compare(a, b, Settings(new.alpha, new.margin, tuple(new.ignore)))
    except TraceError as e:
        raise HTTPException(422, str(e)) from e
    row = con.execute(
        "INSERT INTO comparisons (name, a, b, report) VALUES (%s, %s, %s, %s) RETURNING id",
        (new.name, new.a, new.b, Json(report)),
    ).fetchone()
    con.commit()
    return {"id": row["id"], "report": report}


@app.get("/api/comparisons")
def list_comparisons(con: Database) -> list[dict]:
    return con.execute(
        "SELECT c.id, c.name, a.name AS a, b.name AS b, c.report->'outcome'->>'verdict' AS verdict "
        "FROM comparisons c JOIN run_sets a ON a.id = c.a JOIN run_sets b ON b.id = c.b ORDER BY c.id DESC LIMIT 100"
    ).fetchall()


@app.get("/api/comparisons/{comparison_id}")
def get_comparison(comparison_id: int, con: Database) -> Response:
    row = con.execute("SELECT id, name, report FROM comparisons WHERE id = %s", (comparison_id,)).fetchone()
    if row is None:
        raise HTTPException(404, f"There is no comparison {comparison_id}")
    return Response(json.dumps(row), media_type="application/json")
