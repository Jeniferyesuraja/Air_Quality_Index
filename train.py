"""Run the auditable model training and evaluation workflow."""

import argparse
from pathlib import Path
import sys

from src.modeling import load_city_day, train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Vaancast on real city_day.csv data.")
    parser.add_argument("--data", default="data/city_day.csv", help="Path to the real Kaggle city_day.csv")
    parser.add_argument("--model", default="models/vaancast.joblib", help="Output joblib model path")
    parser.add_argument("--report", default="reports/metrics.json", help="Output JSON evaluation report")
    args = parser.parse_args()
    try:
        frame = load_city_day(Path(args.data))
        train_and_evaluate(frame, model_path=args.model, report_path=args.report)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Training stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
