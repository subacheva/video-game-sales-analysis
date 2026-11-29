"""Verify saved data, notebook, figures, split, and model against each other."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import joblib
import nbformat
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.game_sales.pipeline import FEATURES, KEY_COLUMNS, TARGET, canonical_titles, clean_data


def read_json(relative_path: str) -> dict:
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def main() -> None:
    source = read_json("data/source.json")
    summary = read_json("reports/summary.json")
    metadata = read_json("models/metadata.json")
    raw_path = ROOT / "data/raw/video_game_sales.csv"
    clean_path = ROOT / "data/processed/video_game_sales_cleaned.csv"
    assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == source["sha256"]
    assert hashlib.sha256(clean_path.read_bytes()).hexdigest() == metadata["cleaned_data_sha256"]
    assert hashlib.sha256((ROOT / "models/best_model.joblib").read_bytes()).hexdigest() == metadata["model_sha256"]
    raw = pd.read_csv(raw_path)
    cleaned = pd.read_csv(clean_path)
    pd.testing.assert_frame_equal(clean_data(raw).cleaned, cleaned, check_dtype=False)
    assert len(raw) == summary["raw_records"]
    assert len(cleaned) == summary["cleaned_records"]
    assert not cleaned.isna().any().any()
    assert not cleaned.duplicated().any()
    assert not cleaned.assign(Name=canonical_titles(cleaned["Name"])).duplicated(KEY_COLUMNS).any()
    removed = pd.read_csv(ROOT / "data/processed/removed_records.csv")
    assert len(cleaned) + len(removed) == len(raw)
    assert removed["Source_Row"].is_unique
    split = pd.read_csv(ROOT / "reports/tables/data_split.csv")
    assert len(split) == len(cleaned)
    assert split.groupby("title_group")["split"].nunique().eq(1).all()
    assert split["split"].eq("train").sum() == metadata["train_records"]
    assert split["split"].eq("test").sum() == metadata["test_records"]
    pd.testing.assert_frame_equal(split[KEY_COLUMNS], cleaned[KEY_COLUMNS], check_dtype=False)
    folds = pd.read_csv(ROOT / "reports/tables/cv_folds.csv")
    assert len(folds) == metadata["train_records"]
    assert folds["cleaned_row"].is_unique
    assert set(folds["cleaned_row"]) == set(split.index[split["split"].eq("train")])
    assert set(folds["validation_fold"]) == {1, 2, 3, 4, 5}
    assert folds.groupby("title_group")["validation_fold"].nunique().eq(1).all()
    model = joblib.load(ROOT / "models/best_model.joblib")
    test = cleaned.loc[split["split"].eq("test")]
    predictions = model.predict(test[FEATURES])
    saved_predictions = pd.read_csv(ROOT / "reports/tables/test_predictions.csv")
    prediction_columns = saved_predictions.filter(like="prediction_")
    assert np.isfinite(prediction_columns.to_numpy()).all()
    assert prediction_columns.ge(0).all().all()
    np.testing.assert_allclose(predictions, saved_predictions[f"prediction_{metadata['best_model']}"], atol=1e-10)
    np.testing.assert_allclose(test[TARGET], saved_predictions[TARGET])
    comparison = pd.read_csv(ROOT / "reports/tables/model_comparison.csv")
    selected = comparison.loc[comparison["selected_by_cv"]].iloc[0]
    assert selected["model"] == metadata["best_model"]
    np.testing.assert_allclose(mean_absolute_error(test[TARGET], predictions), selected["test_mae_millions"])
    notebook = nbformat.read(ROOT / "analysis.ipynb", as_version=4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert all(cell.execution_count is not None for cell in code_cells)
    assert not [output for cell in code_cells for output in cell.outputs if output.output_type == "error"]
    figures = sorted((ROOT / "reports/figures").glob("*.png"))
    assert len(figures) == 13
    for path in figures:
        with Image.open(path) as image:
            image.verify()
    print(f"OK: {len(raw):,} raw -> {len(cleaned):,} complete rows; no missing values or duplicates")
    print(f"OK: {len(code_cells)} executed notebook cells, {len(figures)} PNGs, disjoint train/test and CV title groups")
    print(f"OK: saved {metadata['best_model']} reproduces holdout predictions and MAE")


if __name__ == "__main__":
    main()
