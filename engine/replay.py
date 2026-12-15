"""Incremental scoring and incident state shared by the app and backtest."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from engine.analytics import (
    PRESSURE_ONLY_BAR, Reference, Settings, degradation, ewma, features, residuals,
)
from engine.diagnostics import diagnose, measure


@dataclass
class Incident:
    opened_at: pd.Timestamp
    peak_at: pd.Timestamp
    score: float
    closed_at: pd.Timestamp | None = None
    close_reason: str | None = None
    diagnosis: dict = field(default_factory=dict)


@dataclass
class Episodes:
    alarm: float
    clear: float
    settings: Settings
    candidate: pd.Timestamp | None = None
    below: pd.Timestamp | None = None
    last_usable: pd.Timestamp | None = None
    active: Incident | None = None
    incidents: list[Incident] = field(default_factory=list)

    def close(self, at: pd.Timestamp | None, reason: str) -> None:
        if self.active is not None:
            self.active.closed_at = at
            self.active.close_reason = reason
        self.active = None
        self.candidate = None
        self.below = None

    def update(self, time: pd.Timestamp, score: float, gap: bool) -> Incident | None:
        if gap or not np.isfinite(score):
            self.close(self.last_usable, "Data gap" if gap else "Evidence unavailable")
        if not np.isfinite(score):
            return None
        self.last_usable = time
        if self.active is None:
            self.candidate = (self.candidate or time) if score >= self.alarm else None
            if self.candidate is not None and (time - self.candidate).total_seconds() >= self.settings.open_s:
                self.active = Incident(time, time, float(score))
                self.incidents.append(self.active)
                self.candidate = None
                return self.active
            return None
        self.below = (self.below or time) if score <= self.clear else None
        if self.below is not None and (time - self.below).total_seconds() >= self.settings.clear_s:
            self.close(time, "Signal cleared")
        elif score > self.active.score:
            self.active.score = float(score)
            self.active.peak_at = time
            return self.active
        return None


class Replay:
    def __init__(self, reference: Reference, settings: Settings):
        self.reference = reference
        self.settings = settings
        self.tail = pd.DataFrame()
        self.last_score = np.nan
        self.detector = Episodes(reference.alarm, reference.clear, settings)
        self.pressure_only = Episodes(1, 0, settings)

    def process(self, rows: pd.DataFrame) -> tuple[pd.DataFrame, list[Incident]]:
        if rows.empty:
            return pd.DataFrame(index=rows.index), []
        if not self.tail.empty and rows.index[0] <= self.tail.index[-1]:
            raise ValueError("Replay requires strictly increasing source timestamps.")
        history = rows if self.tail.empty else pd.concat([self.tail, rows])
        windows = features(history, self.settings).iloc[-len(rows):].copy()
        residual = residuals(windows, self.reference)
        signal = degradation(residual).to_numpy()
        scores = ewma(signal, windows["observed_s"].to_numpy(), self.settings, self.last_score)
        comparator = np.select(
            [rows["tp3"].isna(), rows["tp3"].lt(PRESSURE_ONLY_BAR),
             rows["tp3"].ge(PRESSURE_ONLY_BAR + 0.15)],
            [np.nan, 1.0, 0.0], default=0.5,
        )
        dirty = {}
        # Emit only final versions of incidents changed during this batch.
        for position, (time, score, pressure_hit, gap) in enumerate(zip(
            rows.index, scores, comparator, windows["gap"].to_numpy(),
        )):
            before = self.detector.active
            previous_close = before.closed_at if before else None
            peak = self.detector.update(time, score, gap)
            if before is not None and before.closed_at != previous_close:
                dirty[before.opened_at] = before
            if peak is not None:
                peak.diagnosis = diagnose(measure(windows.iloc[position], residual.iloc[position], self.reference))
                dirty[peak.opened_at] = peak
            self.pressure_only.update(time, pressure_hit, gap)

        windows["anomaly_score"] = scores
        self.last_score = scores[-1]
        lookback = max(self.settings.long_s, self.settings.short_s)
        cutoff = rows.index[-1] - pd.Timedelta(seconds=lookback)
        # Retain preceding rows for interval clipping and change-of-state detection.
        left = max(0, history.index.searchsorted(cutoff) - 3)
        self.tail = history.iloc[left:].copy()
        return windows, list(dirty.values())
