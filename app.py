"""RailPulse Nexus local operator demo."""
from copy import deepcopy
from dataclasses import dataclass, replace
import json
import math
import sqlite3
from pathlib import Path
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from engine.analytics import PRESSURE_ONLY_BAR, Reference, Settings, calibrate
from engine.data import HISTORICAL, METROPT_PATH, ROOT, SYNTHETIC, load_metropt, reference_end
from engine.replay import Replay
from engine.simulation import Apu, DT_S, FAULT_MIN, Scenario, compare_repairs
from engine.validation import FAILURES, RESULT_PATH, synthetic_reference
from storage import EXPORTS, csv_bytes, persist, read_export, recent, start_run

MINT, SKY, AMBER, MUTED = "#55D8C1", "#85B9F2", "#F6BB70", "#A3B6BF"
TICK_S = 2
MAX_BATCH = 5_000
PRESETS = {
    "Gradual leak": Scenario(onset_min=FAULT_MIN),
    "Pressure sensor bias": Scenario(leak_per_s=0, sensor_bias=-0.7, onset_min=FAULT_MIN),
    "Higher demand": Scenario(leak_per_s=0, extra_demand=0.005, onset_min=FAULT_MIN),
    "Compressor inefficiency": Scenario(leak_per_s=0, efficiency_loss=0.55, onset_min=FAULT_MIN),
    "Healthy cycles": Scenario(leak_per_s=0),
}


@dataclass
class Run:
    config: tuple
    run_id: str
    pipeline: Replay
    simulator: Apu | None
    cursor: int = 0
    last_event: pd.Timestamp | None = None
    last_write: pd.Timestamp | None = None
    last_score: float | None = None


@st.cache_resource(show_spinner="Reading and calibrating MetroPT-3…")
def historical(path: Path, modified_ns: int, size: int):
    rows, quality = load_metropt(path)
    settings = Settings(gap_limit_s=quality.gap_limit_s, cadence_s=quality.cadence_s)
    split = reference_end(rows.index)
    return rows, quality, settings, calibrate(rows.loc[rows.index < split], settings), split


@st.cache_resource
def live_reference():
    return synthetic_reference()


def begin(config: tuple, reference: Reference, settings: Settings, preset: str | None, cursor: int) -> Run:
    source = config[0]
    run_id = start_run(source, {
        "selection": [str(value) for value in config[1:]],
        "cadence_s": settings.cadence_s, "gap_limit_s": settings.gap_limit_s,
        "alarm_threshold": reference.alarm if math.isfinite(reference.alarm) else None,
        "clear_threshold": reference.clear if math.isfinite(reference.clear) else None,
    })
    simulator = Apu(PRESETS[preset]) if preset is not None else None
    return Run(config, run_id, Replay(reference, settings), simulator, cursor)


def advance(run: Run, rows: pd.DataFrame | None, stop: int, seconds: int, limit: int = MAX_BATCH) -> Run:
    if run.simulator is not None:
        simulator = deepcopy(run.simulator)
        count = min(limit, max(1, seconds // DT_S))
        chunk = simulator.batch(count)
    else:
        simulator = None
        if run.cursor >= stop or rows is None:
            return run
        start = rows.index[run.cursor]
        end = start + pd.Timedelta(seconds=seconds)
        next_cursor = min(stop, run.cursor + limit, rows.index.searchsorted(end, side="right"))
        chunk = rows.iloc[run.cursor:next_cursor]
    pipeline = deepcopy(run.pipeline)
    windows, changed = pipeline.process(chunk)
    persist(run.run_id, chunk, windows, changed)
    score = windows["anomaly_score"].iloc[-1]
    return replace(run, pipeline=pipeline, simulator=simulator, cursor=run.cursor + len(chunk),
                   last_event=chunk.index[-1], last_write=pd.Timestamp.now(tz="UTC"),
                   last_score=float(score) if pd.notna(score) else None)


def install_run(config: tuple, reference: Reference, settings: Settings,
                preset: str | None = None, cursor: int = 0, reset: bool = False) -> Run:
    active = st.session_state.get("active_run")
    if active is None or active.config != config or reset:
        active = begin(config, reference, settings, preset, cursor)
        if preset is not None:
            # Fill a first view using newly generated healthy telemetry, then pause.
            active = advance(active, None, 0, 40 * 60)
        st.session_state.active_run = active
        st.session_state.playing = False
        st.session_state.pop("replay_error", None)
    return active


def process_step(run: Run, rows: pd.DataFrame | None, stop: int, speed: int) -> None:
    try:
        updated = advance(run, rows, stop, speed * TICK_S)
    except (OSError, sqlite3.Error, RuntimeError, ValueError) as exc:
        st.session_state.playing = False
        st.session_state.replay_error = str(exc)
        return
    st.session_state.pop("replay_error", None)
    st.session_state.active_run = updated
    st.session_state.next_tick = time.monotonic() + TICK_S
    if updated.simulator is None and updated.cursor >= stop:
        st.session_state.playing = False


def selected_history(rows: pd.DataFrame, split: pd.Timestamp):
    has_holdout = split <= rows.index[-1]
    first = max(rows.index[0], split) if has_holdout else rows.index[0]
    last = rows.index[-1]
    reports = {
        f"{event} · {start[:10]}": (max(first, pd.Timestamp(start) - pd.Timedelta(hours=6)),
                                  min(last, pd.Timestamp(end) + pd.Timedelta(hours=2)))
        for event, (start, end) in FAILURES.items()
        if pd.Timestamp(end) >= first and pd.Timestamp(start) <= last
    }
    reports = {label: interval for label, interval in reports.items() if interval[0] < interval[1]}
    selection = st.selectbox("Historical interval", [*reports, "Custom dates"])
    if selection in reports:
        begin_at, end_at = reports[selection]
    else:
        date_from, date_to = st.columns(2)
        begin_date = date_from.date_input("Start date", first.date(), min_value=first.date(), max_value=last.date())
        end_date = date_to.date_input("Through date", min(first + pd.Timedelta(days=2), last).date(),
                                      min_value=first.date(), max_value=last.date())
        begin_at = max(first, pd.Timestamp(begin_date))
        end_at = min(last, pd.Timestamp(end_date) + pd.Timedelta(days=1, microseconds=-1))
    if begin_at > end_at:
        st.error("Choose an end date on or after the start date.")
        return None
    return begin_at, end_at, has_holdout


def chart_style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, margin={"t": 24, "l": 10, "r": 15, "b": 12},
        paper_bgcolor="#10191F", plot_bgcolor="#10191F", font_color="#DFEAED",
        hovermode="x unified", legend={"orientation": "h", "y": 1.05, "x": 0},
    )
    fig.update_xaxes(gridcolor="#263940", zeroline=False)
    fig.update_yaxes(gridcolor="#263940", zeroline=False)
    return fig


def replay_chart(frame: pd.DataFrame, pipeline: Replay, synthetic: bool) -> go.Figure:
    group = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.055,
                          row_heights=[0.29, 0.21, 0.28, 0.22])
    variables = [
        ("pressure_bar", "TP3 · bar", MINT), ("motor_current_a", "Current · A", SKY),
        ("anomaly_score", "EWMA index", AMBER), ("duty_fraction", "Loaded duty · %", MINT),
    ]
    for row, (key, label, color) in enumerate(variables, start=1):
        value = frame[key].where(frame["gap"].eq(0))
        if key == "duty_fraction":
            value = 100 * value
        group.add_trace(go.Scattergl(x=frame.index, y=value, mode="lines", name=label, showlegend=False,
                                     line={"color": color, "width": 2}, connectgaps=False), row=row, col=1)
        group.update_yaxes(title_text=label, row=row, col=1)
    group.add_hline(y=PRESSURE_ONLY_BAR, line_dash="dot", line_color=MUTED,
                    annotation_text="Pressure comparator", row=1, col=1)
    if math.isfinite(pipeline.reference.alarm):
        group.add_hline(y=pipeline.reference.alarm, line_dash="dot", line_color=AMBER,
                        annotation_text="Incident threshold", row=3, col=1)
    openings = [incident.opened_at for incident in pipeline.detector.incidents if incident.opened_at in frame.index]
    if openings:
        group.add_trace(go.Scatter(x=openings, y=frame.loc[openings, "anomaly_score"], mode="markers",
                                   name="Incident opened", showlegend=False,
                                   marker={"color": AMBER, "size": 9, "symbol": "diamond"}), row=3, col=1)
    group.update_xaxes(title_text="Synthetic event time" if synthetic else "Original sensor time", row=4, col=1)
    return chart_style(group, 610)


def overview(mode: str) -> Run | None:
    st.subheader("Telemetry replay")
    rows, stop = None, 0
    quality = None
    if mode == SYNTHETIC:
        preset = st.selectbox("Synthetic telemetry scenario", list(PRESETS))
        reference, settings = live_reference()
        run = install_run((mode, preset), reference, settings, preset)
    else:
        if not METROPT_PATH.is_file():
            st.info("MetroPT-3 is unavailable. Place the CSV at data/metropt3.csv to enable historical replay.")
            return None
        try:
            file = METROPT_PATH.stat()
            rows, quality, settings, reference, split = historical(METROPT_PATH, file.st_mtime_ns, file.st_size)
        except (OSError, ValueError) as exc:
            st.error(f"MetroPT-3 could not be loaded. {exc}")
            return None
        selection = selected_history(rows, split)
        if selection is None:
            return None
        begin_at, end_at, has_holdout = selection
        if not has_holdout:
            reference = Reference({}, {}, float("nan"), float("nan"), 0)
            st.info("This input ends within the reference month. Replay and SQL export are available. Scoring requires a holdout interval.")
        elif not reference.scored_rows:
            st.info("The reference interval has insufficient usable observations to calibrate a detector.")
        cursor = int(rows.index.searchsorted(begin_at))
        stop = int(rows.index.searchsorted(end_at, side="right"))
        run = install_run((mode, file.st_mtime_ns, file.st_size, begin_at, end_at), reference, settings, cursor=cursor)

    finished = run.simulator is None and run.cursor >= stop
    control, step, reset, rate, view_range = st.columns([1, 1, 1, 1.6, 1.6], vertical_alignment="bottom")
    speed = rate.selectbox("Replay speed", [60, 300, 900, 1800, 3600],
                           index=1 if mode == SYNTHETIC else 3, format_func=lambda n: f"{n:,}×", key=f"speed-{mode}")
    history_h = view_range.selectbox("Chart history", [2, 6, 12, 24], index=1,
                                    format_func=lambda n: f"{n} h")
    if control.button("Pause" if st.session_state.playing else "Play", disabled=finished,
                      type="primary", width="stretch"):
        st.session_state.playing = not st.session_state.playing
        st.session_state.next_tick = time.monotonic() + TICK_S
        st.rerun()
    if step.button("Step", disabled=finished or st.session_state.playing, width="stretch"):
        process_step(run, rows, stop, speed)
        run = st.session_state.active_run
        finished = run.simulator is None and run.cursor >= stop
    if reset.button("Reset", width="stretch"):
        preset = run.config[1] if run.simulator is not None else None
        cursor = int(rows.index.searchsorted(run.config[3])) if rows is not None else 0
        install_run(run.config, reference, settings, preset, cursor, reset=True)
        st.rerun()

    @st.fragment(run_every=TICK_S if st.session_state.playing else None)
    def clock_tick():
        if st.session_state.playing and time.monotonic() >= st.session_state.next_tick:
            process_step(st.session_state.active_run, rows, stop, speed)
            st.rerun()

    clock_tick()
    if error := st.session_state.get("replay_error"):
        st.error(f"Replay paused. {error}")
    metric = st.columns(4)
    metric[0].metric("Replay", "Complete" if finished else "Playing" if st.session_state.playing else "Paused")
    metric[1].metric("Rows processed", f"{run.cursor:,}" if rows is None
                     else f"{run.cursor - int(rows.index.searchsorted(run.config[3])):,}")
    metric[2].metric("Degradation index", "—" if run.last_score is None else f"{run.last_score:.2f}")
    metric[3].metric("Incidents", len(run.pipeline.detector.incidents))
    if run.last_event is not None:
        source_clock = "Synthetic event time" if run.simulator is not None else "Original sensor time"
        st.caption(f"{source_clock}  {run.last_event:%Y-%m-%d %H:%M:%S}  ·  Last processed at  {run.last_write:%H:%M:%S} UTC")
        frame = recent(run.run_id, run.last_event - pd.Timedelta(hours=history_h))
        st.plotly_chart(replay_chart(frame, run.pipeline, run.simulator is not None), width="stretch", key="replay-chart")
    else:
        st.info("Play or step through the selected interval to populate the charts.")
    if quality:
        st.caption(
            f"CSV quality  ·  {quality.cadence_s:g} s median cadence  ·  {quality.gaps:,} long gaps  ·  "
            f"{quality.duplicates:,} duplicate timestamps removed  ·  {quality.bad_timestamps:,} invalid timestamps removed  ·  "
            f"{quality.invalid_required_rows:,} rows missing a required reading"
        )
    else:
        st.caption("Seeded synthetic telemetry · 10 s simulated cadence")
    return run


def investigate(run: Run | None) -> None:
    st.subheader("Fault investigation")
    if run is None or not run.pipeline.detector.incidents:
        st.info("An incident appears here once the degradation index stays above the reference threshold.")
        return
    incidents = list(reversed(run.pipeline.detector.incidents))
    stamp = st.selectbox("Incident opened at", [item.opened_at for item in incidents],
                         format_func=lambda value: value.strftime("%Y-%m-%d %H:%M:%S"),
                         key=f"incident-{run.run_id}")
    current = next(item for item in incidents if item.opened_at == stamp)
    diagnosis = current.diagnosis
    stats = st.columns(3)
    stats[0].metric("Status", "Open" if current.closed_at is None else "Closed")
    stats[1].metric("Peak index", f"{current.score:.2f}")
    stats[2].metric("Peak event time", current.peak_at.strftime("%H:%M:%S"))
    st.markdown(f"#### {diagnosis['outcome']}")
    st.write(diagnosis["explanation"])
    st.caption(f"{run.config[0]}  ·  Evidence recorded at the incident peak")
    st.dataframe(pd.DataFrame(diagnosis["ranking"])[["hypothesis", "score"]], hide_index=True,
                 column_config={"hypothesis": "Fault hypothesis", "score": "Relative signature score"}, width="stretch")
    for item in diagnosis["ranking"]:
        if not item["evidence"]:
            continue
        with st.expander(item["hypothesis"], expanded=item == diagnosis["ranking"][0]):
            cols = ["measurement", "observed", "reference", "units", "regime", "reading", "contribution"]
            st.dataframe(pd.DataFrame(item["evidence"])[cols], hide_index=True, width="stretch",
                         column_config={"contribution": "Score contribution"})
    st.markdown("**Next inspection**")
    st.write(diagnosis["inspection"])
    st.caption("Leakage and higher air demand can produce similar pressure and duty patterns. Relative scores express signature support.")


@st.cache_data(show_spinner=False, max_entries=32)
def lab_results(scenario: Scenario, delayed: int, horizon: int, threshold: float):
    return compare_repairs(scenario, delayed, horizon, threshold)


def lab() -> None:
    st.subheader("What-if lab")
    st.caption("Synthetic · seeded APU pressure balance · illustrative threshold")
    inputs, results = st.columns([1, 2.65], gap="large")
    with inputs:
        leak = st.slider("Added leakage rate · 10⁻³/s", 0.0, 2.0, 1.25, 0.05)
        demand = st.slider("Added demand · 10⁻³ bar/s", 0.0, 5.0, 0.0, 0.1)
        efficiency = st.slider("Compressor efficiency loss · %", 0, 70, 0, 5)
        sensor_bias = st.slider("TP3 sensor offset · bar", -1.5, 1.5, 0.0, 0.1)
        threshold = st.slider("Illustrative minimum · bar", 4.0, 8.0, 7.0, 0.1)
        action = st.selectbox("Repair action", ["Seal leak", "Restore efficiency", "Recalibrate sensor"])
        delayed = st.select_slider("Next maintenance starts · min", [30, 60, 90, 120, 150], value=90)
        st.caption("Each repair takes 20 simulated minutes. Scenarios share the same demand variation and noise.")
    horizon = 180
    scenario = Scenario(leak_per_s=leak / 1000, extra_demand=demand / 1000,
                        efficiency_loss=efficiency / 100, sensor_bias=sensor_bias, repair_action=action)
    trajectories, summary = lab_results(scenario, delayed, horizon, threshold)
    with results:
        trace = st.radio("Pressure trace", ["Surrogate pressure", "TP3 sensor reading"], horizontal=True)
        vertical = "true_pressure" if trace == "Surrogate pressure" else "tp3"
        fig = px.line(trajectories, x="elapsed_min", y=vertical, color="scenario",
                      color_discrete_sequence=[MINT, SKY, AMBER],
                      labels={"elapsed_min": "Simulated minutes", vertical: f"{trace} · bar", "scenario": "Intervention"})
        fig.add_hline(y=threshold, line_color=MUTED, line_dash="dot", annotation_text="Illustrative minimum")
        fig.update_traces(line={"width": 2}, hovertemplate="%{y:.2f} bar")
        st.plotly_chart(chart_style(fig, 415), width="stretch", key="lab-chart")
        summary["crossing"] = summary["crossing_min"].map(
            lambda t: f"{t:.1f} min" if pd.notna(t) else "Not reached within horizon"
        )
        summary["repair_complete"] = summary["repair_complete_min"].map(
            lambda t: f"{t:.0f} min" if pd.notna(t) else "—"
        )
        cols = ["scenario", "repair_complete", "crossing", "lowest_bar", "duty_pct", "workload_ah"]
        st.dataframe(summary[cols], width="stretch", hide_index=True, column_config={
            "scenario": "Intervention", "repair_complete": "Repair complete", "crossing": "First crossing",
            "lowest_bar": st.column_config.NumberColumn("Lowest · bar", format="%.2f"),
            "duty_pct": st.column_config.NumberColumn("Loaded duty · %", format="%.1f"),
            "workload_ah": st.column_config.NumberColumn("Current workload · A·h", format="%.2f"),
        })
        st.caption(f"Crossings use surrogate pressure over {horizon} simulated minutes. Current workload is an electrical-current proxy.")


def metrics_table(results: dict) -> pd.DataFrame:
    rows = []
    for model, name in (("degradation", "Degradation index"), ("pressure_only", "Pressure only")):
        for event in results[model]["events"]:
            rows.append({
                "Detector": name, "Event": event["event"], "Result": event["result"],
                "Observed event hours": event["observed_h"],
                "Alert opened": event["opened_at"], "Lead minutes": event["lead_minutes"],
            })
    return pd.DataFrame(rows)


def validation() -> None:
    st.subheader("Backtest results")
    path = ROOT / RESULT_PATH
    if not path.is_file():
        st.info("Run python -m scripts.backtest to generate the validation report.")
        return
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        st.warning(f"Validation report unavailable. {exc}")
        return
    historical_result = report["historical"]
    st.markdown("#### MetroPT-3 · historical")
    if "degradation" in historical_result:
        st.dataframe(metrics_table(historical_result), hide_index=True, width="stretch")
        counters = st.columns(2)
        for column, key, name in zip(counters, ("degradation", "pressure_only"),
                                     ("Degradation index", "Pressure only")):
            result = historical_result[key]
            rate = result["unmatched_per_observed_day"]
            column.metric(f"{name} · unmatched alerts / observed day", "—" if rate is None else f"{rate:.2f}")
        st.caption(
            f"Reference ends {historical_result['reference_end_exclusive']}. "
            f"The warning window is {historical_result['lead_window_h']} hours before each report. "
            "Unmatched alerts opened outside reported events and their warning windows."
        )
    else:
        st.info(historical_result["status"])
    st.markdown("#### Seeded APU · synthetic")
    synthetic = report["synthetic"]
    st.dataframe(metrics_table(synthetic), hide_index=True, width="stretch")
    st.caption(
        f"Seed {synthetic['seed']}  ·  Leak ramps from simulated minute {synthetic['fault_ramp_starts_min']}  ·  "
        f"Loaded duty {synthetic['healthy_duty_pct']:.1f}% healthy and {synthetic['leaking_duty_pct']:.1f}% with a leak"
    )
    st.caption("MetroPT-3 covers one observed APU and four reported leak intervals. The scenario model uses illustrative parameters.")


def sql_exports(run: Run | None) -> None:
    st.subheader("SQL coverage and exports")
    if run is None or not run.cursor or run.last_event is None:
        st.info("Process telemetry to populate the run-scoped summaries and CSVs.")
        return
    kpi = read_export("asset_kpis", run.run_id)
    if not kpi.empty:
        summary = kpi.iloc[0]
        cards = st.columns(3)
        cards[0].metric("Observed hours", f"{summary['observed_hours']:.2f}")
        duty = summary["loaded_duty_fraction"]
        workload = summary["current_workload_ah"]
        cards[1].metric("Loaded duty", "—" if pd.isna(duty) else f"{100 * duty:.1f}%")
        cards[2].metric("Current workload", "—" if pd.isna(workload) else f"{workload:.2f} A·h")
    st.caption(f"{run.config[0]}  ·  Active run only")
    if st.button("Prepare CSV exports"):
        st.session_state.csv_snapshot = (
            run.run_id, run.last_event, {name: csv_bytes(read_export(name, run.run_id)) for name in EXPORTS}
        )
    snapshot = st.session_state.get("csv_snapshot")
    if snapshot and snapshot[0] == run.run_id:
        st.caption(f"CSV snapshot through {snapshot[1]:%Y-%m-%d %H:%M:%S}")
        for column, name in zip(st.columns(3), EXPORTS):
            column.download_button(f"{name}.csv", snapshot[2][name], f"{name}.csv", mime="text/csv",
                                   on_click="ignore", width="stretch")
    st.caption("Use the CSVs as text-file data sources in Tableau. Filter by source mode and run ID.")


def main() -> None:
    st.set_page_config(page_title="RailPulse Nexus", page_icon="🚆", layout="wide")
    st.html("""
        <style>
        .block-container {max-width: 1230px; padding-top: 2.5rem;}
        [data-testid="stMetric"] {border: 1px solid #263b43; border-radius: 12px;
                                  background: #142129; padding: .75rem 1rem;}
        [data-testid="stRadio"] {margin-bottom: .25rem;}
        </style>
    """)
    st.title("RailPulse Nexus")
    st.caption("Air production unit telemetry and maintenance scenarios")
    mode = st.radio("Telemetry source", [SYNTHETIC, HISTORICAL], horizontal=True)
    overview_tab, investigation_tab, lab_tab, analytics_tab = st.tabs([
        "Overview / Replay", "Fault Investigation", "What-if Lab", "Analytics & Validation",
    ])
    with overview_tab:
        run = overview(mode)
    with investigation_tab:
        investigate(run)
    with lab_tab:
        lab()
    with analytics_tab:
        validation()
        st.divider()
        sql_exports(run)


if __name__ == "__main__":
    main()
