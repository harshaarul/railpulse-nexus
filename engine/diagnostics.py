"""Relative fault signatures with explicit abstention and measured evidence."""
from collections.abc import Mapping

import numpy as np

from engine.analytics import FEATURES, Reference

SIGNATURES = {
    "Pneumatic leakage": {"off_decay": 3.0, "duty_fraction": 2.5, "pressure_median": 1.0},
    "Abnormal air demand": {"off_decay": 2.5, "duty_fraction": 2.5, "starts_per_hour": 1.0},
    "Compressor inefficiency": {"load_recovery": 3.5, "duty_fraction": 1.5, "pressure_median": 1.0},
    "Pressure sensor bias": {"pressure_disagreement": 4.0, "pressure_median": 0.5},
    "Thermal anomaly": {"oil_median": 3.5, "oil_spread": 1.0},
}
PRIMARY = {
    "Pneumatic leakage": "off_decay",
    "Abnormal air demand": "off_decay",
    "Compressor inefficiency": "load_recovery",
    "Pressure sensor bias": "pressure_disagreement",
    "Thermal anomaly": "oil_median",
}
INSPECTIONS = {
    "Pneumatic leakage": "Inspect pneumatic lines and fittings and review pressure decay with air usage isolated.",
    "Abnormal air demand": "Review air-use events and inspect pneumatic lines to distinguish demand from leakage.",
    "Compressor inefficiency": "Inspect compressor delivery and compare loaded recovery under comparable demand.",
    "Pressure sensor bias": "Check TP3 and reservoir sensors against a calibrated reference gauge.",
    "Thermal anomaly": "Inspect cooling and oil condition and review temperature under comparable duty.",
}


def measure(window: Mapping, residuals: Mapping, reference: Reference) -> dict:
    observations = {}
    for key, residual in residuals.items():
        if not np.isfinite(residual):
            continue
        feature = FEATURES[key]
        group = window["regime"] if feature.by_regime else "ALL"
        observations[key] = {
            "measurement": feature.name, "units": feature.units,
            "observed": round(float(window[key]), 4),
            "reference": round(reference.centers[key][group], 4),
            "residual": round(float(residual), 3), "regime": group,
        }
    return observations


def diagnose(observations: dict) -> dict:
    ranking = []
    for name, weights in SIGNATURES.items():
        contributions = []
        for key, weight in weights.items():
            evidence = observations.get(key)
            if evidence is None:
                continue
            z = evidence["residual"]
            contributions.append({
                **evidence, "contribution": round(weight * max(z, 0.0) / sum(weights.values()), 3),
                "reading": "Supports" if z >= 1 else "Opposes" if z <= -1 else "Near reference",
            })
        score = sum(item["contribution"] for item in contributions)
        primary = observations.get(PRIMARY[name], {}).get("residual", 0)
        ranking.append({"hypothesis": name, "score": round(score, 3),
                        "primary_residual": primary, "evidence": contributions})
    ranking.sort(key=lambda row: row["score"], reverse=True)
    first, second = ranking[:2]
    if first["score"] < 0.85 or first["primary_residual"] < 1.0:
        outcome = "Unknown / insufficient evidence"
        explanation = "The available readings lack a strong primary fault signature."
        inspection = "Check sensor availability and review the pressure and current traces."
    elif first["score"] - second["score"] < max(0.45, 0.18 * first["score"]):
        outcome = "Unknown / ambiguous evidence"
        explanation = f"{first['hypothesis']} and {second['hypothesis'].lower()} have similar support."
        inspection = INSPECTIONS[first["hypothesis"]]
    else:
        outcome = first["hypothesis"]
        explanation = "The leading signature has the strongest relative support at the incident peak."
        inspection = INSPECTIONS[outcome]
    return {"outcome": outcome, "explanation": explanation, "inspection": inspection, "ranking": ranking}
