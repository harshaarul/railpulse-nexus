from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.analytics import Settings, features
from engine.data import HISTORICAL, SYNTHETIC, load_metropt
from engine.diagnostics import diagnose
from engine.replay import Replay
from engine.simulation import Apu, DT_S, FAULT_MIN, Scenario, compare_repairs
from engine.validation import synthetic_reference, synthetic_validation
from storage import EXPORTS, csv_bytes, persist, read_export, start_run


def test_loader_sorts_and_keeps_last_duplicate(tmp_path: Path):
    path = tmp_path / "input.csv"
    path.write_text(
        "Time stamp,TP3,Motor Current,Reservoirs\n"
        "2020-01-01 00:01:40,7.1,7,7.0\n"
        "2020-01-01 00:00:10,8.5,bad,8.4\n"
        "broken,8.5,0,8.4\n"
        "2020-01-01 00:00:00,8.6,0,8.5\n"
        "2020-01-01 00:00:10,8.4,4,8.3\n"
        "2020-01-01 00:01:50,7.2,inf,7.1\n"
    )
    rows, quality = load_metropt(path)
    assert rows.index.is_monotonic_increasing
    assert rows.index.is_unique
    assert rows["motor_current"].iloc[1] == 4
    assert rows["motor_current"].isna().iloc[-1]
    assert (quality.bad_timestamps, quality.duplicates, quality.invalid_required_rows, quality.gaps) == (1, 1, 1, 1)
    assert rows["source_mode"].eq(HISTORICAL).all()
    frame = features(rows, Settings(quality.gap_limit_s, quality.cadence_s))
    assert frame["observed_s"].tolist() == [0, 10, 0, 0]


def test_features_are_causal_and_restart_after_gap():
    rows = Apu(Scenario(onset_min=FAULT_MIN)).batch(720)
    settings = Settings(40, DT_S)
    partial = features(rows.iloc[:450], settings)
    changed = rows.copy()
    changed.iloc[450:, changed.columns.get_loc("tp3")] = 0
    pd.testing.assert_frame_equal(partial, features(changed, settings).iloc[:450])
    gap_rows = pd.concat([rows.iloc[:450], rows.iloc[460:]])
    gap_window = features(gap_rows, settings)
    assert gap_window["gap"].iloc[450]
    assert pd.isna(gap_window["off_decay"].iloc[450])
    assert gap_window["duty_fraction"].iloc[450:450 + 180].isna().all()


def test_incremental_replay_matches_batch():
    reference, settings = synthetic_reference()
    rows = Apu(Scenario(onset_min=FAULT_MIN)).batch(1450)
    rows = rows.drop(rows.index[490:522])
    rows.iloc[670, rows.columns.get_loc("tp3")] = np.nan
    batch = Replay(reference, settings)
    expected, expected_incidents = batch.process(rows)
    stream = Replay(reference, settings)
    actual = pd.concat([stream.process(rows.iloc[i:i + 73])[0] for i in range(0, len(rows), 73)])
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-8, atol=1e-8)
    assert len(stream.detector.incidents) == len(expected_incidents)
    for streamed, completed in zip(stream.detector.incidents, expected_incidents):
        assert streamed.score == pytest.approx(completed.score)
        assert replace(streamed, score=completed.score) == completed


def test_seeded_leak_increases_duty_and_triggers_earlier():
    result = synthetic_validation()
    assert result["leaking_duty_pct"] > result["healthy_duty_pct"]
    proposed = result["degradation"]["events"][0]["opened_at"]
    pressure = result["pressure_only"]["events"][0]["opened_at"]
    assert pd.Timestamp(proposed) < pd.Timestamp(pressure)


def test_completed_repair_improves_trajectory_under_shared_noise():
    trajectories, summary = compare_repairs(Scenario(), 90, 180, 7.0)
    curves = trajectories.pivot(index="elapsed_min", columns="scenario", values="true_pressure")
    np.testing.assert_allclose(curves.loc[:20, "Immediate repair"], curves.loc[:20, "No repair"])
    np.testing.assert_allclose(curves.loc[:110, "Next window"], curves.loc[:110, "No repair"])
    assert curves["Immediate repair"].iloc[-1] > curves["No repair"].iloc[-1]
    by_name = summary.set_index("scenario")
    assert by_name.loc["Immediate repair", "workload_ah"] < by_name.loc["No repair", "workload_ah"]
    assert pd.isna(by_name.loc["Immediate repair", "crossing_min"])


def test_diagnosis_abstains_when_evidence_missing():
    result = diagnose({})
    assert result["outcome"] == "Unknown / insufficient evidence"
    assert all(item["score"] == 0 for item in result["ranking"])


def test_sql_persists_incidents_and_exports_isolated_runs(tmp_path: Path):
    database = tmp_path / "test.sqlite3"
    reference, settings = synthetic_reference()
    rows = Apu(Scenario(onset_min=FAULT_MIN)).batch(1000)
    flow = Replay(reference, settings)
    windows, incidents = flow.process(rows)
    assert incidents
    run = start_run(SYNTHETIC, {}, database)
    second = start_run(HISTORICAL, {}, database)
    persist(run, rows, windows, incidents, database)
    persist(run, rows, windows, incidents, database)
    assert len(read_export("feature_timeseries", run, database)) == len(rows)
    assert len(read_export("incident_summary", run, database)) == len(incidents)
    assert read_export("asset_kpis", run, database)["observed_hours"].iloc[0] == (len(rows) - 1) * DT_S / 3600
    assert read_export("feature_timeseries", second, database).empty
    for export in EXPORTS:
        frame = read_export(export, run, database)
        assert frame["source_mode"].eq(SYNTHETIC).all()
        assert b"run_id" in csv_bytes(frame).splitlines()[0]
