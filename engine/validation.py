"""Outcome matching. Reported failure intervals never enter the detector."""
from dataclasses import asdict

import numpy as np
import pandas as pd

from engine.analytics import Settings, calibrate
from engine.data import load_metropt, reference_end, timestamp_seconds
from engine.replay import Incident, Replay
from engine.simulation import Apu, DT_S, FAULT_MIN, ORIGIN, Scenario, compare_repairs

FAILURES = {
    "F1": ("2020-04-18 00:00", "2020-04-18 23:59"),
    "F2": ("2020-05-29 23:30", "2020-05-30 06:00"),
    "F3": ("2020-06-05 10:00", "2020-06-07 14:30"),
    "F4": ("2020-07-15 14:30", "2020-07-15 19:00"),
}
RESULT_PATH = "outputs/validation.json"
LEAD_HOURS = 24


def synthetic_reference():
    settings = Settings(gap_limit_s=40, cadence_s=DT_S)
    reference_rows = Apu(Scenario(leak_per_s=0), seed=7).batch(24 * 3600 // DT_S)
    return calibrate(reference_rows, settings), settings


def observed_seconds(seconds: np.ndarray, durations: np.ndarray, start: pd.Timestamp, end: pd.Timestamp) -> float:
    interval_left = np.maximum(seconds - durations, start.timestamp())
    interval_right = np.minimum(seconds, end.timestamp())
    return float(np.maximum(0, interval_right - interval_left).sum())


def match_events(
    incidents: list[Incident], index: pd.DatetimeIndex, durations: np.ndarray,
    reports: dict[str, tuple[str, str]], lead_hours: float,
) -> dict:
    seconds = timestamp_seconds(index)
    bounds = [(name, pd.Timestamp(start), pd.Timestamp(end)) for name, (start, end) in reports.items()]
    events = []
    for name, start, end in bounds:
        lead_start = start - pd.Timedelta(hours=lead_hours)
        observed_h = observed_seconds(seconds, durations, start, end) / 3600
        warning_coverage_h = observed_seconds(seconds, durations, lead_start, start) / 3600
        first = next((item for item in incidents if lead_start <= item.opened_at <= end), None)
        if first and observed_h > 0:
            status = "Early warning" if first.opened_at < start else "Detected during event"
            lead_min = (start - first.opened_at).total_seconds() / 60 if first.opened_at < start else None
        else:
            status = "Missed" if observed_h > 0 else "No event coverage"
            lead_min = None
        events.append({
            "event": name, "start": str(start), "end": str(end), "observed_h": round(observed_h, 2),
            "pre_event_observed_h": round(warning_coverage_h, 2),
            "result": status, "opened_at": str(first.opened_at) if first else None,
            "lead_minutes": round(lead_min, 1) if lead_min is not None else None,
        })
    exclusion = []
    for _, start, end in sorted(bounds, key=lambda item: item[1]):
        start -= pd.Timedelta(hours=lead_hours)
        if exclusion and start <= exclusion[-1][1]:
            exclusion[-1] = (exclusion[-1][0], max(exclusion[-1][1], end))
        else:
            exclusion.append((start, end))
    unmatched_count = sum(
        not any(start <= item.opened_at <= end for start, end in exclusion)
        for item in incidents
    )
    outside_secs = float(durations.sum()) - sum(
        observed_seconds(seconds, durations, start, end) for start, end in exclusion
    )
    outside_days = max(0.0, outside_secs) / 86400
    return {
        "events": events, "alert_episodes": len(incidents),
        "unmatched_alerts": unmatched_count, "outside_observed_days": round(outside_days, 3),
        "unmatched_per_observed_day": round(unmatched_count / outside_days, 3) if outside_days else None,
    }


def synthetic_validation() -> dict:
    reference, settings = synthetic_reference()
    settings_scenario = Scenario(onset_min=FAULT_MIN)
    rows = Apu(settings_scenario, seed=42).batch(240 * 60 // DT_S + 1)
    healthy = Apu(Scenario(leak_per_s=0), seed=42).batch(len(rows))
    pipeline = Replay(reference, settings)
    windows, _ = pipeline.process(rows)
    onset = ORIGIN + pd.Timedelta(minutes=FAULT_MIN)
    reports = {"Seeded leak": (str(onset), str(rows.index[-1]))}
    observed = windows["observed_s"].to_numpy()
    _, comparisons = compare_repairs(settings_scenario, 100, 240, 7.0)
    comparison_values = comparisons.astype(object).where(comparisons.notna(), None).to_dict("records")
    return {
        "seed": 42, "reference_seed": 7, "alarm_threshold": reference.alarm,
        "clear_threshold": reference.clear, "fault_ramp_starts_min": FAULT_MIN,
        "healthy_duty_pct": round(100 * healthy["loaded"].mean(), 2),
        "leaking_duty_pct": round(100 * rows["loaded"].mean(), 2),
        "degradation": match_events(pipeline.detector.incidents, rows.index, observed, reports, 0),
        "pressure_only": match_events(pipeline.pressure_only.incidents, rows.index, observed, reports, 0),
        "repair_scenarios": comparison_values,
    }


def historical_validation(path) -> dict:
    rows, quality = load_metropt(path)
    boundary = reference_end(rows.index)
    start = rows.index.searchsorted(boundary)
    settings = Settings(gap_limit_s=quality.gap_limit_s, cadence_s=quality.cadence_s)
    reference = calibrate(rows.iloc[:start], settings)
    measurements = {
        "quality": asdict(quality), "first_timestamp": str(rows.index[0]),
        "last_timestamp": str(rows.index[-1]), "reference_end_exclusive": str(boundary),
        "reference_scored_rows": reference.scored_rows,
        "calibrated_features": sorted(reference.centers), "lead_window_h": LEAD_HOURS,
    }
    if start >= len(rows) or not reference.scored_rows:
        return {"status": "Insufficient reference or holdout telemetry", **measurements}
    replay = Replay(reference, settings)
    durations = []
    for position in range(start, len(rows), 40_000):
        windows, _ = replay.process(rows.iloc[position:position + 40_000])
        durations.append(windows["observed_s"].to_numpy())
    durations = np.concatenate(durations)
    return {
        "status": "Evaluated", **measurements,
        "alarm_threshold": reference.alarm, "clear_threshold": reference.clear,
        "degradation": match_events(replay.detector.incidents, rows.index[start:], durations, FAILURES, LEAD_HOURS),
        "pressure_only": match_events(replay.pressure_only.incidents, rows.index[start:], durations, FAILURES, LEAD_HOURS),
    }
