"""SQLite run store.

The schema version lives in `PRAGMA user_version` (an integer SQLite keeps in
the file header). On open we apply any newer migration scripts in order, and
refuse files written by a newer llmlens, so old code never corrupts new data.

All values go through `?` placeholders. Building SQL with f-strings would
break on a model name containing a quote, and is how SQL injection happens.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

MIGRATIONS: dict[int, str] = {
    1: """
CREATE TABLE runs (
  id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL,
  model TEXT NOT NULL,
  backend TEXT NOT NULL,
  backend_url TEXT NOT NULL,
  backend_version TEXT,
  llmlens_version TEXT NOT NULL,
  started_at TEXT NOT NULL,
  finished_at TEXT,
  status TEXT NOT NULL,
  hardware_json TEXT NOT NULL,
  settings_json TEXT NOT NULL,
  model_details_json TEXT,
  gguf_json TEXT,
  baseline_json TEXT,
  cliff_json TEXT,
  warnings_json TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE profile_steps (
  id INTEGER PRIMARY KEY,
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  context_length INTEGER NOT NULL,
  repeat INTEGER NOT NULL,
  status TEXT NOT NULL,
  prompt_tokens INTEGER, cached_tokens INTEGER, eval_tokens INTEGER,
  ttft_ms REAL, prompt_tps REAL, decode_tps REAL, wall_decode_tps REAL,
  load_ms REAL, total_ms REAL, done_reason TEXT,
  size_bytes INTEGER, size_vram_bytes INTEGER, ollama_context_length INTEGER,
  peak_vram_mib INTEGER, peak_ram_mib INTEGER, peak_swap_mib INTEGER,
  peak_gpu_temp_c INTEGER, mean_gpu_util_pct REAL,
  predicted_mib REAL,
  low_confidence INTEGER NOT NULL DEFAULT 0,
  error TEXT,
  warnings_json TEXT NOT NULL DEFAULT '[]',
  UNIQUE (run_id, context_length, repeat)
);
CREATE TABLE samples (
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  t_ms INTEGER NOT NULL,
  context_length INTEGER,
  phase TEXT NOT NULL,
  vram_used_mib INTEGER, vram_total_mib INTEGER,
  gpu_util_pct INTEGER, gpu_temp_c INTEGER,
  ram_used_mib INTEGER, swap_used_mib INTEGER
);
CREATE INDEX samples_run ON samples(run_id, t_ms);
CREATE INDEX steps_run ON profile_steps(run_id, context_length);
""",
}

STEP_COLUMNS = (
    "context_length", "repeat", "status", "prompt_tokens", "cached_tokens", "eval_tokens",
    "ttft_ms", "prompt_tps", "decode_tps", "wall_decode_tps", "load_ms", "total_ms",
    "done_reason", "size_bytes", "size_vram_bytes", "ollama_context_length",
    "peak_vram_mib", "peak_ram_mib", "peak_swap_mib", "peak_gpu_temp_c",
    "mean_gpu_util_pct", "predicted_mib", "low_confidence", "error", "warnings_json",
)
SAMPLE_COLUMNS = ("t_ms", "context_length", "phase", "vram_used_mib", "vram_total_mib",
                  "gpu_util_pct", "gpu_temp_c", "ram_used_mib", "swap_used_mib")


class SchemaTooNew(Exception):
    pass


def default_db_path(env: Mapping[str, str] = os.environ) -> Path:
    if env.get("LLMLENS_DB"):
        return Path(env["LLMLENS_DB"]).expanduser()
    return Path.home() / ".llmlens" / "results.db"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dumps(v: Any) -> str | None:
    return None if v is None else json.dumps(v, sort_keys=True)


def open_db(path: Path | str) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if str(path) != ":memory:":
        # WAL: readers (e.g. a report) don't block the profiler's writes.
        conn.execute("PRAGMA journal_mode = WAL")
    try:
        migrate(conn)
    except Exception:
        conn.close()
        raise
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    if current > SCHEMA_VERSION:
        raise SchemaTooNew(
            f"database schema version {current} is newer than this llmlens supports "
            f"({SCHEMA_VERSION}); upgrade llmlens or use another --db")
    for version in range(current + 1, SCHEMA_VERSION + 1):
        # executescript commits first, so wrap the script in its own transaction.
        conn.executescript(f"BEGIN;\n{MIGRATIONS[version]}\nPRAGMA user_version = {int(version)};\nCOMMIT;")


def create_run(conn, *, kind: str, model: str, backend: str, backend_url: str,
               backend_version: str | None, llmlens_version: str, hardware: dict,
               settings: dict, model_details: dict | None, gguf: dict | None,
               baseline: dict | None, warnings: list[str]) -> int:
    cur = conn.execute(
        "INSERT INTO runs (kind, model, backend, backend_url, backend_version, llmlens_version,"
        " started_at, status, hardware_json, settings_json, model_details_json, gguf_json,"
        " baseline_json, warnings_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (kind, model, backend, backend_url, backend_version, llmlens_version, now_iso(),
         "running", _dumps(hardware), _dumps(settings), _dumps(model_details), _dumps(gguf),
         _dumps(baseline), _dumps(warnings)))
    conn.commit()
    return int(cur.lastrowid)


def finish_run(conn, run_id: int, *, status: str, cliff: dict | None,
               warnings: list[str]) -> None:
    conn.execute("UPDATE runs SET status=?, finished_at=?, cliff_json=?, warnings_json=? WHERE id=?",
                 (status, now_iso(), _dumps(cliff), _dumps(warnings), run_id))
    conn.commit()


def insert_step(conn, run_id: int, row: Mapping[str, Any]) -> None:
    values = [row.get(c) for c in STEP_COLUMNS]
    values[STEP_COLUMNS.index("warnings_json")] = json.dumps(row.get("warnings") or [])
    values[STEP_COLUMNS.index("low_confidence")] = 1 if row.get("low_confidence") else 0
    placeholders = ",".join("?" * (len(STEP_COLUMNS) + 1))
    conn.execute(f"INSERT INTO profile_steps (run_id,{','.join(STEP_COLUMNS)}) VALUES ({placeholders})",
                 [run_id, *values])
    conn.commit()


def insert_samples(conn, run_id: int, samples: Iterable[Any]) -> int:
    rows = [(run_id, s.t_ms, s.context, s.phase, s.vram_used_mib, s.vram_total_mib,
             s.gpu_util_pct, s.gpu_temp_c, s.ram_used_mib, s.swap_used_mib) for s in samples]
    if rows:
        placeholders = ",".join("?" * (len(SAMPLE_COLUMNS) + 1))
        conn.executemany(f"INSERT INTO samples (run_id,{','.join(SAMPLE_COLUMNS)}) VALUES ({placeholders})", rows)
        conn.commit()
    return len(rows)


def get_run(conn, run_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    for k in list(d):
        if k.endswith("_json"):
            d[k[:-5]] = json.loads(d.pop(k)) if d[k] is not None else None
    return d


def get_steps(conn, run_id: int) -> list[dict]:
    rows = conn.execute("SELECT * FROM profile_steps WHERE run_id=? ORDER BY context_length, repeat",
                        (run_id,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["warnings"] = json.loads(d.pop("warnings_json"))
        out.append(d)
    return out
