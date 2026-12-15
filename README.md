# RailPulse Nexus

RailPulse Nexus is a local predictive-maintenance portfolio project for a railway Air Production Unit (APU). It uses physics-informed statistical analytics to detect abnormal compressor behavior, show evidence for competing fault hypotheses, and compare synthetic repair scenarios. It is an independent project inspired by fleet maintenance work.

## Run locally

Use Python 3.11 or 3.12.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open [the local dashboard](http://127.0.0.1:8501). Seeded Live Simulation works offline. The app and backtest use the CPU and require no credentials.

For historical replay, place the original MetroPT-3 CSV at `data/metropt3.csv`. Download and extract it from [the UCI MetroPT-3 dataset page](https://archive.ics.uci.edu/dataset/791/metropt%203%20dataset), or use the command below. The download is about 208 MiB. The raw CSV and SQLite database are excluded from Git.

```sh
mkdir -p data
archive=$(mktemp)
curl --fail --location 'https://archive.ics.uci.edu/static/public/791/metropt%2B3%2Bdataset.zip' -o "$archive" &&
  unzip -p "$archive" 'MetroPT3(AirCompressor).csv' > data/metropt3.csv.part &&
  mv data/metropt3.csv.part data/metropt3.csv
rm "$archive"
```

Run the tests and regenerate validation results from the repository root.

```sh
python -m pytest -q
python -m scripts.backtest
```

The report is written to [outputs/validation.json](outputs/validation.json). The backtest can also read another source file with `--csv PATH`. Without the CSV, it runs the seeded synthetic validation and marks the historical result pending.

## Demo sequence

1. In **Overview / Replay**, choose **Historical · MetroPT-3** and the F1 interval. Use **Play** or **Step** and look at TP3, current, the degradation index, and loaded duty. The original sensor timestamp and last wall-clock processing time are shown separately.
2. Back in **Synthetic · APU simulation**, choose **Gradual leak**, select **3,600×**, and click **Step** once. Open **Fault Investigation** to compare leak, higher-demand, and compressor-efficiency evidence against the reference. The default synthetic replay opens from 40 minutes of newly generated telemetry.
3. Open **What-if Lab**. Compare immediate repair, the next maintenance window, and no repair. Change the leakage rate and repair time and compare first crossing, loaded duty, and current workload.
4. Open **Analytics & Validation**, review both detectors on the same events, and use **Prepare CSV exports** to download the active run's data.

## Repository layout

| Path | Contents |
| --- | --- |
| [app.py](app.py) | Streamlit dashboard, replay controls, and exports |
| [engine/](engine/) | Telemetry loading, scoring, diagnosis, simulation, and validation |
| [storage.py](storage.py) | SQLite persistence and BI views |
| [scripts/backtest.py](scripts/backtest.py) | Reproducible validation command |
| [tests/](tests/) | Core pipeline, simulation, and export tests |

## How it works

```mermaid
flowchart LR
    A[MetroPT-3 CSV] --> C[Causal rolling features]
    B[Seeded APU telemetry] --> C
    C --> D[Reference residuals and EWMA]
    D --> E[Incidents and fault evidence]
    E --> F[SQLite]
    F --> G[Streamlit and CSV]
    H[Synthetic repair model] --> G
```

**Data and replay.** The loader normalizes the headers, parses numeric readings, retains the final row per timestamp, and sorts in source time. TP3 and motor current are required. Missing or nonfinite required measurements and negative TP3 readings invalidate the adjacent exposure intervals. Gaps exceed the greater of four median sampling intervals and 15 seconds. No interpolation bridges gaps. Historical replay emits bounded chronological batches, skipping time with no observations. The short feature history is retained between batches. SQLite commits one batch at a time.

**Features.** Absolute motor current separates OFF (below 2 A), UNLOADED (2 to below 5.5 A), and LOADED (5.5 to below 8.6 A). Startup current and regime changes are marked as transitions. Short windows cover five elapsed minutes and capture pressure and oil-temperature median and interquartile range by regime, TP3–reservoir disagreement, OFF decay, and LOADED recovery. Long windows cover 30 elapsed minutes and capture compressor duty, starts per observed hour, mean current, and current-time integral. Windows require at least 65% observed coverage. Rate features also require 30 seconds of same-regime exposure. Optional sensors enable their associated features when present.

**Reference and detection.** Historical calibration uses the first calendar month from the earliest timestamp. The live synthetic reference uses 24 hours of healthy simulation generated with seed 7. Median and scaled MAD supply the center and scale, with feature-specific floors for measurement stability. The detector excludes constant reference signals and feature–regime combinations with fewer than 120 usable reference windows. Worsening residuals are capped at 8 and combined using fixed weights. OFF decay and loaded duty carry the largest weights (1.30 and 1.15), followed by loaded recovery (0.85), sensor disagreement (0.70), and low TP3 (0.65). The total denominator stays fixed when evidence is missing. The EWMA uses alpha 0.2 at the measured median cadence and adjusts for elapsed time. Its open threshold is the larger of 0.35 and the reference 99.5th percentile. Its clear threshold uses the reference 95th percentile bounded to 45–80% of the open threshold. An incident opens after four minutes above threshold and clears after three minutes below the lower threshold. Data gaps interrupt alert persistence. The pressure-only comparator uses an illustrative 7.00 bar threshold, a 7.15 bar clear threshold, and the same persistence.

**Diagnosis.** Each incident retains measurements, reference values, regime, and weighted contributions at its peak. Nonnegative weights on worsening residuals rank leakage, abnormal demand, compressor inefficiency, sensor bias, and thermal anomalies. The ranking can abstain when the primary evidence is weak or when the leading signatures are close. Leakage and demand can look alike in this sensor stream. The app does not use raw air-flow pulses as a calibrated measure.

**Pressure model.** A 10-second integration step updates gauge pressure using a hysteresis controller (8–9 bar), effective compressor delivery (0.0105 bar/s), demand (0.0030 bar/s plus variation), and pressure-proportional leakage (healthy coefficient 0.000025 s⁻¹). Noise and lower bounding at zero represent an illustrative numerical model. A repair changes the affected coefficient or sensor offset after 20 simulated minutes and keeps the pressure state continuous. The workload metric integrates one phase's modeled or measured current in A·h. Electricity use and savings require power measurements.

## Validation

The historical backtest scores data after the reference boundary with fixed settings. Early warning counts a newly opened episode up to 24 hours before a published leak interval. Detection during the event counts a newly opened episode through its published end. Unmatched episodes open outside both kinds of intervals. Rates divide by observed time outside those intervals, omitting gaps. Event reports are applied after scoring. One source train and sparse leak reports limit generalization, and unmatched episodes do not establish false alarms.

The full CSV contained 1,516,948 observations from 2020-02-01 to 2020-09-01 in source time, with a measured median sampling interval of 10 seconds and 331 gaps longer than 40 seconds. The reference boundary was 2020-03-01 00:00:00.

| Reported MetroPT-3 leak | Degradation index | Pressure only |
| --- | --- | --- |
| F1 | Detected 58 min into interval | Missed |
| F2 | Alert opened 18 h before interval | Missed |
| F3 | Alert opened 2 h 16 min before interval | Detected during interval |
| F4 | Alert opened 15 h 48 min before interval | Detected during interval |
| Unmatched alerts per observed day | 2.344 | 0.369 |

The degradation detector matched all four reported events under the 24-hour rule and produced 337 unmatched episodes over 143.789 observed days outside the event and lead windows. The pressure comparator matched two events and produced 53 unmatched episodes. The higher alert burden matters when interpreting an alert before a reported event.

| Synthetic validation, seed 42 | Result |
| --- | --- |
| Leak ramp begins | Simulated minute 65 |
| Degradation incident opens | 01:14:20, 9 min 20 s after ramp onset |
| Pressure-only incident opens | 02:04:20, 59 min 20 s after ramp onset |
| Loaded duty over four hours | 30.33% healthy and 76.47% with leakage |
| Lowest surrogate pressure over four hours | 7.96 bar with immediate sealing and 5.78 bar with no repair |

The simulation uses illustrative assumptions and supports inspection discussions and scenario comparison. It has no operational certification. Relative signature scores and the degradation index are heuristic values.

## SQLite and Tableau

The database is `data/railpulse.sqlite3` by default. Each run has its own identifier and asset/source association. The `asset_kpis` view uses `GROUP BY` for run-level coverage, loaded duty, workload, and incidents. The `feature_timeseries` view uses `LAG` partitioned by run for the change in degradation score between observations. The `incident_summary` view carries incident timestamps, rank outcomes, and peak evidence JSON.

To build a Tableau dashboard from a snapshot, use the three CSVs as separate Text File data sources. Set `event_time` and `opened_at` to Date & Time. Filter each sheet on `source_mode` and `run_id`.

| Sheet | Tableau setup |
| --- | --- |
| Incident count | In `incident_summary`, put DAY(`opened_at`) on Columns and COUNT(`opened_at`) on Rows. |
| Duty trend | In `feature_timeseries`, put `event_time` on Columns and AVG(`duty_fraction`) on Rows. Format the measure as a percentage. |
| Diagnosis breakdown | In `incident_summary`, put `hypothesis` on Rows and COUNT(`opened_at`) on Columns. Sort descending. |
| Score versus pressure | In `feature_timeseries`, put `pressure_bar` on Columns, `anomaly_score` on Rows, and `event_time` on Detail. |
| Run summary | Read observed hours, loaded duty, and current workload from the filtered row in `asset_kpis`. |

## Data attribution

Davari, N., Veloso, B., Ribeiro, R. P., and Gama, J. (2021). *MetroPT-3 Dataset*. UCI Machine Learning Repository. [DOI 10.24432/C5VW3R](https://doi.org/10.24432/C5VW3R) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The reports, sampling notes, and signal descriptions are published with the [UCI dataset](https://archive.ics.uci.edu/dataset/791/metropt%203%20dataset).
