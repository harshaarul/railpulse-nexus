"""Causal elapsed-time features and reference-only degradation scoring."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from engine.data import timestamp_seconds

REGIMES = ("OFF", "UNLOADED", "LOADED")
RESIDUAL_CAP = 8.0
PRESSURE_ONLY_BAR = 7.0


@dataclass(frozen=True)
class Settings:
    gap_limit_s: float
    cadence_s: float
    short_s: int = 300
    long_s: int = 1800
    min_coverage: float = 0.65
    off_below_a: float = 2.0
    loaded_from_a: float = 5.5
    startup_from_a: float = 8.6
    alpha: float = 0.2
    open_s: int = 240
    clear_s: int = 180


@dataclass(frozen=True)
class Feature:
    name: str
    units: str
    direction: int
    scale_floor: float
    weight: float
    by_regime: bool = False


FEATURES = {
    "pressure_median": Feature("TP3 median", "bar", -1, 0.12, 0.65, True),
    "pressure_spread": Feature("TP3 interquartile range", "bar", 1, 0.08, 0.15, True),
    "off_decay": Feature("OFF pressure decay", "bar/min", 1, 0.035, 1.3),
    "load_recovery": Feature("LOADED pressure recovery", "bar/min", -1, 0.06, 0.85),
    "duty_fraction": Feature("LOADED duty", "fraction", 1, 0.06, 1.15),
    "starts_per_hour": Feature("Compressor starts", "starts/h", 1, 2.0, 0.2),
    "mean_current": Feature("Mean current", "A", 1, 0.4, 0.25),
    "pressure_disagreement": Feature("TP3 vs reservoir difference", "bar", 1, 0.10, 0.7, True),
    "oil_median": Feature("Oil temperature median", "°C", 1, 2.0, 0.3, True),
    "oil_spread": Feature("Oil temperature interquartile range", "°C", 1, 0.65, 0.1, True),
}


def rolling_integral(rates: np.ndarray, seconds: np.ndarray, duration: np.ndarray, width: int) -> np.ndarray:
    """Integrate right-edge interval values, clipping the first interval at the window boundary."""
    integral = np.cumsum(np.nan_to_num(rates) * duration)
    left = seconds - width
    prior = np.maximum(0, np.searchsorted(seconds, left, side="right") - 1)
    next_rate = np.nan_to_num(rates[np.minimum(prior + 1, len(rates) - 1)])
    return integral - integral[prior] - np.maximum(0, left - seconds[prior]) * next_rate


def features(rows: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame(index=rows.index)
    short, long = settings.short_s, settings.long_s
    current = rows["motor_current"]
    pressure = rows["tp3"]
    valid = current.notna() & pressure.notna()
    mode = pd.Series(np.select(
        [~valid, current.abs().ge(settings.startup_from_a), current.abs().lt(settings.off_below_a),
         current.abs().lt(settings.loaded_from_a)],
        ["UNKNOWN", "TRANSITION", "OFF", "UNLOADED"], default="LOADED",
    ), index=rows.index)
    seconds = timestamp_seconds(rows.index)
    elapsed = np.diff(seconds, prepend=seconds[0])
    gaps = elapsed > settings.gap_limit_s
    gaps[0] = True
    continuous = (~gaps) & valid & valid.shift(fill_value=False)
    duration = np.where(continuous, elapsed, 0.0)
    # An interval spanning a change of state is excluded from slopes.
    mode_changed = mode.ne(mode.shift())
    regime = mode.mask(mode_changed & ~gaps & valid, "TRANSITION")
    since_gap = seconds - np.maximum.accumulate(np.where(gaps, seconds, seconds[0]))

    def integral(values: pd.Series | np.ndarray, width: int) -> pd.Series:
        return pd.Series(rolling_integral(np.asarray(values, dtype=float), seconds, duration, width),
                         index=rows.index)

    short_coverage = integral(continuous, short)
    long_coverage = integral(continuous, long)
    ready_short = (since_gap >= short) & short_coverage.ge(short * settings.min_coverage) & valid
    ready_long = (since_gap >= long) & long_coverage.ge(long * settings.min_coverage) & valid
    result = pd.DataFrame({
        "regime": regime, "gap": gaps, "valid": valid, "observed_s": duration,
    }, index=rows.index)

    division_time = pd.Series(elapsed, index=rows.index).replace(0, np.nan)
    slope = 60 * pressure.astype(float).diff() / division_time
    for name, state, sign in (("off_decay", "OFF", -1), ("load_recovery", "LOADED", 1)):
        same_state = regime.eq(state) & regime.shift().eq(state) & continuous
        exposure = integral(same_state, short)
        result[name] = (integral(slope.where(same_state), short) / exposure.where(exposure >= 30) * sign
                        ).where(ready_short)

    loaded = mode.eq("LOADED") | current.abs().ge(settings.startup_from_a)
    result["loaded_s"] = duration * loaded
    loaded_time = integral(loaded, long)
    result["duty_fraction"] = (loaded_time / long_coverage).clip(0, 1).where(ready_long)
    last_stable = mode.mask(mode.eq("TRANSITION")).ffill().shift()
    starts = last_stable.eq("OFF") & mode.isin(("LOADED", "UNLOADED")) & continuous
    start_count = starts.astype(float).rolling(pd.Timedelta(seconds=long)).sum()
    result["starts_per_hour"] = (3600 * start_count / long_coverage).where(ready_long)
    amps_seconds = integral(current.clip(lower=0), long)
    result["mean_current"] = (amps_seconds / long_coverage).where(ready_long)
    result["workload_ah"] = (amps_seconds / 3600).where(ready_long)

    channels = [(pressure, "pressure_median", "pressure_spread")]
    if "oil_temperature" in rows:
        channels.append((rows["oil_temperature"], "oil_median", "oil_spread"))
    if "reservoirs" in rows:
        channels.append(((pressure - rows["reservoirs"]).abs(), "pressure_disagreement", None))
    min_samples = max(3, min(12, int(25 / settings.cadence_s)))
    short_window = pd.Timedelta(seconds=short)
    for sensor, median, spread in channels:
        result[median] = np.nan
        if spread:
            result[spread] = np.nan
        for state in REGIMES:
            mask = regime.eq(state) & ready_short
            if not mask.any():
                continue
            rolling = sensor.where(regime.eq(state)).rolling(short_window, min_periods=min_samples)
            result.loc[mask, median] = rolling.median().loc[mask]
            if spread:
                result.loc[mask, spread] = (rolling.quantile(0.75) - rolling.quantile(0.25)).loc[mask]
    return result


@dataclass(frozen=True)
class Reference:
    centers: dict[str, dict[str, float]]
    scales: dict[str, dict[str, float]]
    alarm: float
    clear: float
    scored_rows: int


def residuals(windows: pd.DataFrame, reference: Reference) -> pd.DataFrame:
    output = pd.DataFrame(index=windows.index)
    for key, centers in reference.centers.items():
        feature = FEATURES[key]
        if feature.by_regime:
            center = windows["regime"].map(centers)
            scale = windows["regime"].map(reference.scales[key])
        else:
            center, scale = centers["ALL"], reference.scales[key]["ALL"]
        output[key] = (feature.direction * (windows[key] - center) / scale).clip(-RESIDUAL_CAP, RESIDUAL_CAP)
    return output


def degradation(residual: pd.DataFrame) -> pd.Series:
    weights = pd.Series({key: FEATURES[key].weight for key in residual}, dtype=float)
    evidence = residual.clip(lower=0).mul(weights)
    # A fixed denominator prevents scores jumping when optional evidence is absent.
    return evidence.sum(axis=1, min_count=1) / sum(feature.weight for feature in FEATURES.values())


def ewma(signal: np.ndarray, observed_s: np.ndarray, settings: Settings, prior: float = np.nan) -> np.ndarray:
    smooth = np.full(len(signal), np.nan)
    factors = 1 - np.power(1 - settings.alpha, observed_s / settings.cadence_s)
    for i, value in enumerate(signal):
        if not np.isfinite(value):
            prior = np.nan
        elif not np.isfinite(prior) or observed_s[i] == 0:
            prior = value
        else:
            prior += factors[i] * (value - prior)
        smooth[i] = prior
    return smooth


def calibrate(rows: pd.DataFrame, settings: Settings) -> Reference:
    windows = features(rows, settings)
    centers: dict[str, dict[str, float]] = {}
    scales: dict[str, dict[str, float]] = {}
    for key, feature in FEATURES.items():
        if key not in windows:
            continue
        for regime in REGIMES if feature.by_regime else ("ALL",):
            values = windows[key] if regime == "ALL" else windows.loc[windows["regime"].eq(regime), key]
            values = values.dropna().to_numpy()
            if len(values) < 120 or np.ptp(values) <= 1e-8:
                continue
            center = float(np.median(values))
            scale = max(float(1.4826 * np.median(np.abs(values - center))), feature.scale_floor)
            centers.setdefault(key, {})[regime] = center
            scales.setdefault(key, {})[regime] = scale
    reference = Reference(centers, scales, np.nan, np.nan, 0)
    if not centers:
        return reference
    signal = degradation(residuals(windows, reference))
    smooth = ewma(signal.to_numpy(), windows["observed_s"].to_numpy(), settings)
    usable = smooth[np.isfinite(smooth)]
    if len(usable) < 120:
        return reference
    alarm = max(0.35, float(np.quantile(usable, 0.995)))
    clear = max(alarm * 0.45, min(alarm * 0.8, float(np.quantile(usable, 0.95))))
    return Reference(centers, scales, alarm, clear, len(usable))
