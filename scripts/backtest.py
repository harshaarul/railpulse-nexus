"""Run with python -m scripts.backtest from the project root."""
import argparse
import json
from pathlib import Path

from engine.data import METROPT_PATH, ROOT
from engine.validation import RESULT_PATH, historical_validation, synthetic_validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=METROPT_PATH)
    parser.add_argument("--output", type=Path, default=ROOT / RESULT_PATH)
    args = parser.parse_args()
    report = {"synthetic": synthetic_validation()}
    report["historical"] = (
        historical_validation(args.csv) if args.csv.is_file()
        else {"status": "Pending · MetroPT-3 CSV unavailable"}
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Report saved to {args.output}")
    for source, results in report.items():
        print(f"\n{source.capitalize()}: {results.get('status', 'Evaluated')}")
        for estimator in ("degradation", "pressure_only"):
            if estimator not in results:
                continue
            result = results[estimator]
            events = "; ".join(f"{item['event']} {item['result']}" for item in result["events"])
            print(f"  {estimator}: {events}; {result['unmatched_per_observed_day']} unmatched alerts/observed day")


if __name__ == "__main__":
    main()
