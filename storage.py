"""Transactional replay persistence and run-scoped BI exports."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

import pandas as pd

from engine.data import ROOT, SYNTHETIC
from engine.replay import Incident

DB_PATH = Path(os.environ.get("RAILPULSE_DB", ROOT / "data" / "railpulse.sqlite3"))
EXPORTS = ("incident_summary", "asset_kpis", "feature_timeseries")

SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    asset_id TEXT PRIMARY KEY, source_mode TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, asset_id TEXT NOT NULL REFERENCES assets,
    started_utc TEXT NOT NULL, settings_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS telemetry (
    run_id TEXT NOT NULL REFERENCES runs, event_time TEXT NOT NULL,
    pressure_bar REAL, motor_current_a REAL, oil_temp_c REAL, reservoir_bar REAL,
    regime TEXT NOT NULL, observed_s REAL NOT NULL, loaded_s REAL NOT NULL,
    gap INTEGER NOT NULL, valid INTEGER NOT NULL, PRIMARY KEY (run_id, event_time)
);
CREATE TABLE IF NOT EXISTS feature_windows (
    run_id TEXT NOT NULL REFERENCES runs, event_time TEXT NOT NULL,
    duty_fraction REAL, off_decay_bar_min REAL, recovery_bar_min REAL,
    starts_per_hour REAL, workload_ah REAL, anomaly_score REAL,
    PRIMARY KEY (run_id, event_time)
);
CREATE TABLE IF NOT EXISTS incidents (
    run_id TEXT NOT NULL REFERENCES runs, opened_at TEXT NOT NULL,
    peak_at TEXT NOT NULL, closed_at TEXT, status TEXT NOT NULL, close_reason TEXT,
    score REAL NOT NULL, hypothesis TEXT NOT NULL, evidence_json TEXT NOT NULL,
    PRIMARY KEY (run_id, opened_at)
);
CREATE VIEW IF NOT EXISTS incident_summary AS
SELECT i.*, a.asset_id, a.source_mode
FROM incidents i JOIN runs r USING (run_id) JOIN assets a USING (asset_id);
CREATE VIEW IF NOT EXISTS asset_kpis AS
WITH counts AS (
    SELECT run_id, count(*) AS incident_count FROM incidents GROUP BY run_id
)
SELECT t.run_id, a.asset_id, a.source_mode, count(*) AS samples,
       min(t.event_time) AS first_event_time, max(t.event_time) AS last_event_time,
       sum(t.observed_s) / 3600.0 AS observed_hours,
       sum(t.loaded_s) / nullif(sum(t.observed_s), 0) AS loaded_duty_fraction,
       sum(max(t.motor_current_a, 0) * t.observed_s) / 3600.0 AS current_workload_ah,
       sum(t.gap) AS gap_boundaries, sum(1 - t.valid) AS invalid_rows,
       coalesce(c.incident_count, 0) AS incident_count
FROM telemetry t JOIN runs r USING (run_id) JOIN assets a USING (asset_id)
LEFT JOIN counts c USING (run_id)
GROUP BY t.run_id, a.asset_id, a.source_mode, c.incident_count;
CREATE VIEW IF NOT EXISTS feature_timeseries AS
SELECT w.*, a.asset_id, a.source_mode, t.pressure_bar, t.motor_current_a, t.regime,
       t.oil_temp_c, t.reservoir_bar, t.observed_s, t.gap, t.valid,
       CASE WHEN t.gap = 0
            THEN w.anomaly_score - lag(w.anomaly_score) OVER (
                 PARTITION BY w.run_id ORDER BY w.event_time
            )
       END AS anomaly_change
FROM feature_windows w JOIN telemetry t USING (run_id, event_time)
JOIN runs r USING (run_id) JOIN assets a USING (asset_id);
"""


@contextmanager
def connect(path: Path):
    connection = sqlite3.connect(path, timeout=10)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            yield connection
    finally:
        connection.close()


def start_run(source_mode: str, settings: dict, path: Path = DB_PATH) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    run = uuid4().hex
    asset = "synthetic-apu" if source_mode == SYNTHETIC else "metropt-apu"
    with connect(path) as db:
        db.executescript(SCHEMA)
        db.execute("INSERT OR IGNORE INTO assets VALUES (?, ?)", (asset, source_mode))
        db.execute("INSERT INTO runs VALUES (?, ?, ?, ?)",
                   (run, asset, pd.Timestamp.now(tz="UTC").isoformat(), json.dumps(settings, allow_nan=False)))
    return run


def persist(
    run: str, rows: pd.DataFrame, windows: pd.DataFrame, incidents: list[Incident], path: Path = DB_PATH,
) -> None:
    times = rows.index.strftime("%Y-%m-%d %H:%M:%S.%f")
    telemetry = rows.reindex(columns=["tp3", "motor_current", "oil_temperature", "reservoirs"]).join(
        windows[["regime", "observed_s", "loaded_s", "gap", "valid"]]
    )
    metrics = windows.reindex(columns=[
        "duty_fraction", "off_decay", "load_recovery", "starts_per_hour", "workload_ah", "anomaly_score",
    ])

    def records(frame: pd.DataFrame):
        values = frame.astype(object).where(frame.notna(), None)
        return ((run, stamp, *row) for stamp, row in zip(times, values.itertuples(index=False, name=None)))

    with connect(path) as db:
        db.executemany("INSERT OR REPLACE INTO telemetry VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       records(telemetry))
        db.executemany("INSERT OR REPLACE INTO feature_windows VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       records(metrics))
        db.executemany("INSERT OR REPLACE INTO incidents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (
            (run, item.opened_at.isoformat(sep=" "), item.peak_at.isoformat(sep=" "),
             item.closed_at.isoformat(sep=" ") if item.closed_at is not None else None,
             "Closed" if item.closed_at is not None else "Open", item.close_reason, item.score,
             item.diagnosis.get("outcome", "Unknown / insufficient evidence"),
             json.dumps(item.diagnosis, allow_nan=False))
            for item in incidents
        ))


def read_export(view: str, run: str, path: Path = DB_PATH) -> pd.DataFrame:
    if view not in EXPORTS:
        raise ValueError(f"Unknown export: {view}")
    order = {"feature_timeseries": "event_time", "incident_summary": "opened_at", "asset_kpis": "asset_id"}[view]
    with connect(path) as db:
        return pd.read_sql_query(f"SELECT * FROM {view} WHERE run_id = ? ORDER BY {order}", db, params=(run,))


def recent(run: str, since: pd.Timestamp, path: Path = DB_PATH) -> pd.DataFrame:
    with connect(path) as db:
        frame = pd.read_sql_query("""
            SELECT t.event_time, t.pressure_bar, t.motor_current_a, t.gap,
                   w.anomaly_score, w.duty_fraction
            FROM telemetry t JOIN feature_windows w USING (run_id, event_time)
            WHERE t.run_id = ? AND t.event_time >= ? ORDER BY t.event_time
        """, db, params=(run, since.strftime("%Y-%m-%d %H:%M:%S.%f")))
    return frame.set_index(pd.to_datetime(frame.pop("event_time"), format="ISO8601"))


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")
