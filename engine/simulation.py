"""Seeded, illustrative fixed-volume pneumatic pressure balance."""
from dataclasses import dataclass, replace
from math import pi, sin

import numpy as np
import pandas as pd

from engine.data import SYNTHETIC

ORIGIN = pd.Timestamp("2030-01-01 00:00:00")
DT_S = 10
FAULT_MIN = 65
RAMP_MIN = 50


@dataclass(frozen=True)
class Scenario:
    leak_per_s: float = 0.00125
    extra_demand: float = 0.0
    efficiency_loss: float = 0.0
    sensor_bias: float = 0.0
    onset_min: float = 0.0
    ramp_min: float = RAMP_MIN
    repair_start_min: float | None = None
    repair_duration_min: float = 20.0
    repair_action: str = "Seal leak"


class Apu:
    """Evolve pressure once per tick, keeping the RNG and controller between batches."""

    def __init__(self, scenario: Scenario, seed: int = 42):
        self.scenario = scenario
        self.rng = np.random.default_rng(seed)
        self.elapsed_s = 0
        self.pressure = 8.65
        self.oil_temperature = 55.0
        self.loaded = False
        self.unload_s = 0

    def step(self) -> tuple:
        time_s = self.elapsed_s
        time_min = time_s / 60
        scenario = self.scenario
        severity = float(np.clip((time_min - scenario.onset_min) / max(scenario.ramp_min, DT_S / 60), 0, 1))
        repaired = (scenario.repair_start_min is not None
                    and time_min >= scenario.repair_start_min + scenario.repair_duration_min)
        leak = 0.000025 + severity * scenario.leak_per_s * (not (repaired and scenario.repair_action == "Seal leak"))
        efficiency = 1.0 - severity * scenario.efficiency_loss * (not (repaired and scenario.repair_action == "Restore efficiency"))
        bias = severity * scenario.sensor_bias * (not (repaired and scenario.repair_action == "Recalibrate sensor"))
        noise = self.rng.normal(size=5)
        demand = max(0.0, 0.0030 + 0.00045 * sin(2 * pi * time_s / 1260)
                     + severity * scenario.extra_demand + 0.00021 * noise[0])
        if self.pressure <= 8.0:
            current = 7.1 if self.loaded else 9.0
            self.loaded = True
            self.unload_s = 0
        elif self.pressure >= 9.0 and self.loaded:
            self.loaded = False
            self.unload_s = 30
            current = 4.0
        else:
            current = 7.1 if self.loaded else 4.0 if self.unload_s else 0.0

        true_pressure = self.pressure
        new_pressure = true_pressure + DT_S * (
            0.0105 * self.loaded * efficiency - demand - leak * true_pressure
        ) + 0.002 * noise[1]
        self.pressure = max(0.0, new_pressure)
        target_temp = 55 + 15 * self.loaded + 2 * bool(self.unload_s)
        self.oil_temperature += DT_S / 600 * (target_temp - self.oil_temperature)
        self.unload_s = max(0, self.unload_s - DT_S)
        self.elapsed_s += DT_S
        return (ORIGIN + pd.Timedelta(seconds=time_s), time_min,
                max(0.0, true_pressure + bias + 0.006 * noise[2]),
                true_pressure + 0.004 * noise[3], current + 0.06 * noise[4],
                self.oil_temperature, true_pressure, self.loaded, SYNTHETIC)

    def batch(self, count: int) -> pd.DataFrame:
        records = [self.step() for _ in range(count)]
        return pd.DataFrame.from_records(records, columns=[
            "timestamp", "elapsed_min", "tp3", "reservoirs", "motor_current",
            "oil_temperature", "true_pressure", "loaded", "source_mode",
        ]).set_index("timestamp")


def compare_repairs(
    scenario: Scenario, delayed_min: int, horizon_min: int, threshold_bar: float, seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    series = []
    summary = []
    count = horizon_min * 60 // DT_S + 1
    for name, start in (("Immediate repair", 0), ("Next window", delayed_min), ("No repair", None)):
        settings = replace(scenario, repair_start_min=start)
        trajectory = Apu(settings, seed).batch(count)
        trajectory["scenario"] = name
        series.append(trajectory)
        crossing = trajectory.loc[trajectory["true_pressure"].lt(threshold_bar), "elapsed_min"]
        observed = trajectory.iloc[:-1]
        summary.append({
            "scenario": name,
            "repair_complete_min": None if start is None else start + scenario.repair_duration_min,
            "crossing_min": None if crossing.empty else float(crossing.iloc[0]),
            "lowest_bar": trajectory["true_pressure"].min(),
            "duty_pct": 100 * observed["loaded"].mean(),
            "workload_ah": observed["motor_current"].clip(lower=0).sum() * DT_S / 3600,
        })
    return pd.concat(series, ignore_index=True), pd.DataFrame(summary)
