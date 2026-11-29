"""Predict historical global sales with the saved training-only model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.game_sales.pipeline import FEATURES


def bounded_float(minimum: float, maximum: float):
    def parse(value: str) -> float:
        number = float(value)
        if not np.isfinite(number) or not minimum <= number <= maximum:
            raise argparse.ArgumentTypeError(f"Expected a finite number in [{minimum}, {maximum}]")
        return number
    return parse


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def main() -> None:
    metadata = json.loads((ROOT / "models/metadata.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True, choices=metadata["categories"]["Platform"])
    parser.add_argument("--genre", required=True, choices=metadata["categories"]["Genre"])
    parser.add_argument("--rating", required=True, choices=metadata["categories"]["Rating"], help="ESRB age category")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--critic-score", type=bounded_float(0, 100), required=True)
    parser.add_argument("--critic-count", type=positive_int, required=True)
    parser.add_argument("--user-score", type=bounded_float(0, 10), required=True)
    parser.add_argument("--user-count", type=positive_int, required=True)
    args = parser.parse_args()
    if not metadata["training_release_year_min"] <= args.year <= metadata["training_release_year_max"]:
        parser.error(f"Year must be inside the historical training range: {metadata['training_release_year_min']}–{metadata['training_release_year_max']}")
    sample = pd.DataFrame([{
        "Year_of_Release": args.year, "Critic_Score": args.critic_score, "Critic_Count": args.critic_count,
        "User_Score": args.user_score, "User_Count": args.user_count,
        "Platform": args.platform, "Genre": args.genre, "Rating": args.rating,
    }])[FEATURES]
    model = joblib.load(ROOT / "models/best_model.joblib")
    prediction = float(model.predict(sample)[0])
    if not np.isfinite(prediction):
        raise ValueError("The model returned a non-finite prediction")
    print(json.dumps({
        "model": metadata["best_model"], "predicted_sales_millions": round(prediction, 4),
        "predicted_copies": round(prediction * 1_000_000),
        "scope": "Educational retrospective estimate based on the 2016 snapshot; not a forecast for today's market",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
