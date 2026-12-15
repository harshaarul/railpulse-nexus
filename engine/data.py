"""MetroPT-3 import and timestamp-based data quality."""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METROPT_PATH = ROOT / "data" / "metropt3.csv"
REQUIRED = {"timestamp", "tp3", "motor_current"}
OPTIONAL = {
    "reservoirs", "oil_temperature", "tp2", "h1", "dv_pressure", "comp",
    "dv_electric", "mpg", "lps", "towers", "pressure_switch", "oil_level",
    "caudal_impulses",
}
HISTORICAL = "Historical · MetroPT-3"
SYNTHETIC = "Synthetic · APU simulation"


@dataclass(frozen=True)
class Quality:
    input_rows: int
    bad_timestamps: int
    duplicates: int
    invalid_required_rows: int
    cadence_s: float
    gap_limit_s: float
    gaps: int


def canonical(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def load_metropt(path: Path = METROPT_PATH) -> tuple[pd.DataFrame, Quality]:
    headers = pd.read_csv(path, nrows=0).columns
    names = {canonical(name): name for name in sorted(REQUIRED | OPTIONAL)}
    names["dveletric"] = "dv_electric"  # Spelling in the original UCI CSV.
    rename = {column: names[canonical(column)] for column in headers if canonical(column) in names}
    missing = REQUIRED - set(rename.values())
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
    if len(set(rename.values())) != len(rename):
        raise ValueError("CSV contains duplicate names after column normalization.")

    rows = pd.read_csv(path, usecols=list(rename), low_memory=False).rename(columns=rename)
    input_rows = len(rows)
    rows["timestamp"] = pd.to_datetime(rows["timestamp"], format="mixed", errors="coerce")
    if not pd.api.types.is_datetime64_dtype(rows["timestamp"]):
        raise ValueError("Use timezone-naive source timestamps, as published by UCI.")
    bad_timestamps = int(rows["timestamp"].isna().sum())
    rows = rows.dropna(subset=["timestamp"])
    duplicates = int(rows["timestamp"].duplicated().sum())
    rows = rows.drop_duplicates("timestamp", keep="last").set_index("timestamp").sort_index()
    if len(rows) < 2:
        raise ValueError("At least two distinct, valid timestamps are required.")

    for column in rows.columns:
        values = pd.to_numeric(rows[column], errors="coerce")
        valid = np.isfinite(values)
        if column in {"tp3", "reservoirs"}:
            valid &= values >= 0
        rows[column] = values.where(valid).astype("float32")

    intervals = rows.index.to_series().diff().dt.total_seconds()
    cadence = float(intervals.median())
    gap_limit = max(15.0, 4 * cadence)
    invalid = int(rows[["tp3", "motor_current"]].isna().any(axis=1).sum())
    rows["source_mode"] = HISTORICAL
    return rows, Quality(input_rows, bad_timestamps, duplicates, invalid, cadence, gap_limit,
                         int(intervals.gt(gap_limit).sum()))


def reference_end(index: pd.DatetimeIndex) -> pd.Timestamp:
    """Calendar month from the first observation, exclusive."""
    return index[0] + pd.DateOffset(months=1)


def timestamp_seconds(index: pd.DatetimeIndex) -> np.ndarray:
    return index.as_unit("ns").asi8 / 1e9
