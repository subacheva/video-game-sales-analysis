"""Cleaning, EDA and grouped regression for the Kaggle video game dataset.

Run from the repository root: python -m src.game_sales.pipeline
The notebook uses these same functions so both execution paths agree.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import unicodedata

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .transforms import nonnegative_expm1

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
SNAPSHOT_YEAR = 2016
TARGET = "Global_Sales"
TEXT_COLUMNS = ["Name", "Platform", "Genre", "Publisher", "Developer", "Rating"]
NUMERIC_COLUMNS = [
    "Year_of_Release", "NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales",
    "Global_Sales", "Critic_Score", "Critic_Count", "User_Score", "User_Count",
]
NUMERIC_FEATURES = ["Year_of_Release", "Critic_Score", "Critic_Count", "User_Score", "User_Count"]
CATEGORICAL_FEATURES = ["Platform", "Genre", "Rating"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
KEY_COLUMNS = ["Name", "Platform", "Year_of_Release"]
REGIONAL_COLUMNS = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]
FEATURE_LABELS = {
    "Year_of_Release": "Рік випуску", "Critic_Score": "Оцінка критиків",
    "Critic_Count": "Кількість критиків", "User_Score": "Оцінка користувачів",
    "User_Count": "Кількість користувачів", "Platform": "Платформа",
    "Genre": "Жанр", "Rating": "Вікова категорія ESRB",
}


@dataclass
class CleaningResult:
    cleaned: pd.DataFrame
    quality: pd.DataFrame
    audit: pd.DataFrame
    removed: pd.DataFrame
    retention: pd.DataFrame
    summary: dict


def canonical_titles(series: pd.Series) -> pd.Series:
    """Group the same title across platforms, without merging different editions by hand."""
    return series.astype("string").map(
        lambda value: " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())
    )


def clean_data(raw: pd.DataFrame) -> CleaningResult:
    """Keep complete, valid observations; do not invent missing scores or sales.

    A record means one title on one platform in one release year. Exact duplicates
    are removed first; for conflicting business-key duplicates, keep the most
    complete record, with source order as a deterministic tie-breaker.
    """
    expected = TEXT_COLUMNS + NUMERIC_COLUMNS
    missing_columns = sorted(set(expected) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    if raw.empty:
        raise ValueError("The dataset is empty")
    raw = raw.copy().reset_index(drop=True)
    df = raw.copy()
    for column in TEXT_COLUMNS:
        df[column] = df[column].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        df[column] = df[column].replace({"": pd.NA, "N/A": pd.NA, "nan": pd.NA})
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df[column] = df[column].where(np.isfinite(df[column]))
    bounds = {
        "Year_of_Release": (1970, SNAPSHOT_YEAR), "Critic_Score": (0, 100),
        "User_Score": (0, 10), "Critic_Count": (1, None), "User_Count": (1, None),
        "Global_Sales": (0, None), **{column: (0, None) for column in REGIONAL_COLUMNS},
    }
    for column, (lower, upper) in bounds.items():
        invalid = df[column].lt(lower)
        if upper is not None:
            invalid |= df[column].gt(upper)
        if column in ["Year_of_Release", "Critic_Count", "User_Count"]:
            invalid |= df[column].mod(1).ne(0) & df[column].notna()
        if column == TARGET:
            invalid |= df[column].eq(0)
        df.loc[invalid, column] = np.nan
    normalized_missing = df.isna().sum()
    normalized_complete_rows = int(df.notna().all(axis=1).sum())
    audits, removed_parts = [], []

    def remove(mask: pd.Series, step: str, reason: str) -> None:
        nonlocal df
        before = len(df)
        selected = df.loc[mask]
        if not selected.empty:
            removed_part = raw.loc[selected.index].copy()
            removed_part.insert(0, "Source_Row", selected.index + 2)
            removed_part.insert(1, "Removal_Reason", reason)
            removed_part.insert(2, "Missing_Or_Invalid_Columns", selected.isna().apply(
                lambda row: ", ".join(row.index[row]), axis=1
            ))
            removed_parts.append(removed_part)
        df = df.loc[~mask].copy()
        audits.append({"step": step, "input_rows": before, "removed_rows": len(selected), "remaining_rows": len(df)})

    remove(df.duplicated(), "Повні дублікати після нормалізації", "Exact duplicate")
    exact_duplicates = audits[-1]["removed_rows"]
    keys = df[KEY_COLUMNS].copy()
    keys["Name"] = canonical_titles(keys["Name"])
    keys["Platform"] = keys["Platform"].str.casefold()
    keys["_completeness"] = df.notna().sum(axis=1)
    valid_key = df[KEY_COLUMNS].notna().all(axis=1)
    ranked = keys.loc[valid_key].sort_values("_completeness", ascending=False, kind="stable")
    duplicate_indices = ranked.index[ranked.duplicated(KEY_COLUMNS, keep="first")]
    remove(pd.Series(df.index.isin(duplicate_indices), index=df.index),
           "Повтори назва + платформа + рік", "Duplicate title/platform/year")
    business_duplicates = audits[-1]["removed_rows"]
    remove(df.isna().any(axis=1), "Рядки з пропусками або некоректними значеннями", "Missing or invalid value")
    if df.empty:
        raise ValueError("No complete, valid records remain after cleaning")
    df = df.reset_index(drop=True)
    for column in ["Year_of_Release", "Critic_Count", "User_Count", "Critic_Score"]:
        df[column] = df[column].astype("int64")
    assert not df.isna().any().any()
    assert not df.duplicated().any()
    assert not df.assign(Name=canonical_titles(df["Name"])).duplicated(KEY_COLUMNS).any()
    quality = pd.DataFrame({
        "column": raw.columns, "raw_missing": raw.isna().sum().values,
        "normalized_missing": normalized_missing.reindex(raw.columns).values,
        "newly_identified_missing_or_invalid": (normalized_missing - raw.isna().sum()).reindex(raw.columns).values,
        "cleaned_missing": df.isna().sum().reindex(raw.columns).values,
        "raw_dtype": raw.dtypes.astype(str).values, "cleaned_dtype": df.dtypes.reindex(raw.columns).astype(str).values,
    })
    before = raw["Platform"].value_counts().rename("raw_records")
    after = df["Platform"].value_counts().rename("cleaned_records")
    retention = pd.concat([before, after], axis=1).fillna(0).astype(int).rename_axis("Platform").reset_index()
    retention["retained_pct"] = retention["cleaned_records"] / retention["raw_records"] * 100
    retention = retention.sort_values("raw_records", ascending=False).reset_index(drop=True)
    removed = pd.concat(removed_parts, ignore_index=True) if removed_parts else pd.DataFrame(
        columns=["Source_Row", "Removal_Reason", "Missing_Or_Invalid_Columns"] + list(raw.columns)
    )
    summary = {
        "raw_records": len(raw), "raw_columns": len(raw.columns),
        "raw_complete_records_before_validation": int(raw.notna().all(axis=1).sum()),
        "complete_records_after_normalization_before_deduplication": normalized_complete_rows,
        "exact_duplicates_removed": exact_duplicates, "business_duplicates_removed": business_duplicates,
        "incomplete_or_invalid_records_removed": audits[-1]["removed_rows"],
        "cleaned_records": len(df), "removed_records": len(raw) - len(df),
        "retained_pct": len(df) / len(raw) * 100,
        "raw_unique_titles": int(canonical_titles(raw.loc[raw["Name"].notna(), "Name"]).nunique()),
        "cleaned_unique_titles": int(canonical_titles(df["Name"]).nunique()),
        "cleaned_platforms": int(df["Platform"].nunique()), "cleaned_genres": int(df["Genre"].nunique()),
        "year_min": int(df["Year_of_Release"].min()), "year_max": int(df["Year_of_Release"].max()),
        "cleaned_missing_cells": int(df.isna().sum().sum()), "cleaned_exact_duplicates": int(df.duplicated().sum()),
        "total_sales_millions": float(df[TARGET].sum()),
        "mean_sales_millions": float(df[TARGET].mean()), "median_sales_millions": float(df[TARGET].median()),
    }
    return CleaningResult(df, quality, pd.DataFrame(audits), removed, retention, summary)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_cleaning(result: CleaningResult, root: Path = ROOT) -> None:
    (root / "data/processed").mkdir(parents=True, exist_ok=True)
    (root / "reports/tables").mkdir(parents=True, exist_ok=True)
    result.cleaned.to_csv(root / "data/processed/video_game_sales_cleaned.csv", index=False)
    result.removed.to_csv(root / "data/processed/removed_records.csv", index=False)
    for name, table in [("data_quality", result.quality), ("cleaning_audit", result.audit), ("retention_by_platform", result.retention)]:
        table.to_csv(root / f"reports/tables/{name}.csv", index=False)
    write_json(root / "reports/summary.json", result.summary)


def set_plot_style() -> None:
    sns.set_theme(style="whitegrid", palette="Set2", font="DejaVu Sans")
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.titlesize": 13})


def save_figure(fig: plt.Figure, name: str, root: Path = ROOT) -> Path:
    path = root / "reports/figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def aggregate(df: pd.DataFrame, column: str) -> pd.DataFrame:
    return df.groupby(column, observed=True).agg(
        records=("Name", "size"), unique_titles=("Name", lambda values: canonical_titles(values).nunique()),
        total_sales_millions=(TARGET, "sum"), mean_sales_millions=(TARGET, "mean"),
        median_sales_millions=(TARGET, "median"), mean_critic_score=("Critic_Score", "mean"),
        mean_user_score=("User_Score", "mean"),
    ).reset_index().sort_values("total_sales_millions", ascending=False).reset_index(drop=True)


def explore_data(result: CleaningResult, root: Path = ROOT) -> dict[str, pd.DataFrame]:
    df = result.cleaned
    set_plot_style()
    tables = {f"by_{column.lower()}": aggregate(df, column) for column in ["Genre", "Platform", "Year_of_Release", "Publisher", "Rating"]}
    tables["descriptive_statistics"] = df[NUMERIC_COLUMNS].describe().T.rename_axis("column").reset_index()
    tables["top_games"] = df.sort_values(TARGET, ascending=False).head(20).reset_index(drop=True)
    region_names = ["Північна Америка", "Європа", "Японія", "Інші регіони"]
    regions = pd.DataFrame({"region": region_names, "sales_millions": df[REGIONAL_COLUMNS].sum().values})
    regions["share_pct"] = regions["sales_millions"] / regions["sales_millions"].sum() * 100
    tables["regional_sales"] = regions
    correlations = df[NUMERIC_COLUMNS].corr()
    tables["correlations"] = correlations.rename_axis("feature").reset_index()
    for name, table in tables.items():
        table.to_csv(root / f"reports/tables/{name}.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 6))
    quality = result.quality.sort_values("normalized_missing", ascending=False)
    positions = np.arange(len(quality))
    ax.barh(positions - .18, quality["normalized_missing"], height=.36, label="До очищення, після розпізнавання tbd")
    ax.barh(positions + .18, quality["cleaned_missing"], height=.36, label="Після очищення: 0")
    ax.set(yticks=positions, yticklabels=quality["column"], xlabel="Кількість пропусків", title="Пропуски за полями")
    ax.invert_yaxis()
    ax.legend(fontsize=9)
    save_figure(fig, "01_missing_values.png", root)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(["Початкові дані", "Очищені дані", "Унікальні назви\nпісля очищення"],
           [result.summary["raw_records"], len(df), result.summary["cleaned_unique_titles"]])
    for bar in ax.patches:
        ax.annotate(f"{bar.get_height():,.0f}", (bar.get_x() + bar.get_width()/2, bar.get_height()), ha="center", va="bottom")
    ax.set(ylabel="Кількість", title="Записи та унікальні назви — різні показники")
    ax.margins(y=.15)
    save_figure(fig, "02_record_counts.png", root)

    for number, column, label in [(3, "Genre", "Жанри"), (4, "Platform", "Платформи")]:
        table = tables[f"by_{column.lower()}"]
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, metric, title in zip(axes, ["records", "total_sales_millions"], ["Кількість записів", "Продажі, млн копій"]):
            view = table.nlargest(15, metric).sort_values(metric)
            ax.barh(view[column], view[metric])
            ax.set(xlabel=title, title=f"{label}: {title.lower()}")
        save_figure(fig, f"{number:02d}_{column.lower()}.png", root)

    yearly = tables["by_year_of_release"].sort_values("Year_of_Release")
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(yearly["Year_of_Release"], yearly["records"], marker="o")
    axes[0].set(ylabel="Кількість записів", title="Очищена вибірка за роком випуску гри")
    axes[1].bar(yearly["Year_of_Release"], yearly["total_sales_millions"])
    axes[1].set(xlabel="Рік випуску", ylabel="Продажі, млн копій", title="Накопичені продажі до знімка 2016 року; це не продажі за календарний рік")
    save_figure(fig, "05_release_years.png", root)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(np.log1p(df[TARGET]), bins=45, edgecolor="white")
    axes[0].set(xlabel="log(1 + світові продажі, млн копій)", ylabel="Кількість записів", title="Розподіл продажів із довгим правим хвостом")
    axes[1].hist(df["Critic_Score"], bins=25, alpha=.8, label="Критики, 0–100")
    axes[1].hist(df["User_Score"] * 10, bins=25, alpha=.5, label="Користувачі × 10")
    axes[1].set(xlabel="Оцінка, приведена до шкали 0–100", ylabel="Кількість записів", title="Розподіл оцінок")
    axes[1].legend()
    save_figure(fig, "06_distributions.png", root)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(regions["region"], regions["sales_millions"])
    ax.set(ylabel="Продажі, млн копій", title="Продажі в регіонах для очищеної вибірки")
    save_figure(fig, "07_regional_sales.png", root)

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(correlations, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, vmin=-1, vmax=1)
    ax.set_title("Кореляції числових полів: зв’язок не доводить причинність")
    save_figure(fig, "08_correlations.png", root)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, column, label in zip(axes, ["Critic_Score", "User_Score"], ["Оцінка критиків", "Оцінка користувачів"]):
        ax.scatter(df[column], df[TARGET], alpha=.18, s=12)
        ax.set(xlabel=label, ylabel="Світові продажі, млн копій (log)", yscale="log", title=f"Продажі та {label.lower()}")
    save_figure(fig, "09_scores_and_sales.png", root)

    fig, ax = plt.subplots(figsize=(11, 6))
    view = result.retention.head(20).sort_values("retained_pct")
    ax.barh(view["Platform"], view["retained_pct"])
    ax.set(xlabel="Збережено початкових записів, %", xlim=(0, 100), title="Повні рядки нерівномірно представлені на різних платформах")
    save_figure(fig, "10_retention_bias.png", root)
    return tables


def build_model(name: str):
    if name == "DummyMedian":
        return DummyRegressor(strategy="median")
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ], remainder="drop")
    if name == "LinearRegression":
        estimator = LinearRegression()
    elif name == "RandomForest":
        estimator = RandomForestRegressor(
            n_estimators=150, max_depth=14, min_samples_leaf=4, max_features=.85,
            random_state=SEED, n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    regressor = Pipeline([("preprocessing", preprocess), ("regression", estimator)])
    return TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=nonnegative_expm1)


def grouped_split(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    groups = canonical_titles(df["Name"])
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    train_index, test_index = next(splitter.split(df[FEATURES], df[TARGET], groups))
    if not set(groups.iloc[train_index]).isdisjoint(groups.iloc[test_index]):
        raise AssertionError("A game title has leaked between training and test data")
    return train_index, test_index, groups


def train_models(df: pd.DataFrame, root: Path = ROOT) -> dict:
    """Choose by grouped CV on train, then report the untouched holdout results."""
    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Training requires complete, cleaned data")
    train_index, test_index, groups = grouped_split(df)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    train_groups = groups.iloc[train_index]
    cv = list(GroupKFold(n_splits=5).split(X_train, y_train, train_groups))
    names = ["DummyMedian", "LinearRegression", "RandomForest"]
    cv_results = []
    for name in names:
        model = build_model(name)
        scores = -cross_val_score(model, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=1, error_score="raise")
        cv_results.append({"model": name, "cv_mae_mean": float(scores.mean()), "cv_mae_std": float(scores.std()),
                           **{f"fold_{index + 1}_mae": float(score) for index, score in enumerate(scores)}})
    cv_table = pd.DataFrame(cv_results).sort_values("cv_mae_mean").reset_index(drop=True)
    candidate_scores = cv_table.loc[cv_table["model"].ne("DummyMedian")]
    best_name = candidate_scores.iloc[0]["model"]
    fitted, prediction_arrays, metric_rows = {}, {}, []
    # Selection is complete before the test set is evaluated. The test comparison
    # is descriptive and does not change hyperparameters or the chosen model.
    for name in names:
        model = build_model(name).fit(X_train, y_train)
        predictions = model.predict(X_test)
        if not np.isfinite(predictions).all():
            raise ValueError(f"Non-finite predictions from {name}")
        fitted[name] = model
        prediction_arrays[name] = predictions
        train_predictions = model.predict(X_train)
        metric_rows.append({
            "model": name, "test_mae_millions": float(mean_absolute_error(y_test, predictions)),
            "test_rmse_millions": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "test_r2": float(r2_score(y_test, predictions)),
            "train_mae_millions": float(mean_absolute_error(y_train, train_predictions)),
            "selected_by_cv": bool(name == best_name),
        })
    metrics = pd.DataFrame(metric_rows).merge(cv_table, on="model").sort_values("cv_mae_mean").reset_index(drop=True)
    model_dir = root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best_name], model_dir / "best_model.joblib", compress=3)
    metrics.to_csv(root / "reports/tables/model_comparison.csv", index=False)
    cv_table.to_csv(root / "reports/tables/cross_validation.csv", index=False)
    predictions_table = df.iloc[test_index][KEY_COLUMNS + [TARGET]].copy().reset_index(drop=True)
    for name, values in prediction_arrays.items():
        predictions_table[f"prediction_{name}"] = values
    predictions_table.to_csv(root / "reports/tables/test_predictions.csv", index=False)
    split_table = df[KEY_COLUMNS].copy()
    split_table["title_group"] = groups
    split_table["split"] = "train"
    split_table.loc[test_index, "split"] = "test"
    split_table.to_csv(root / "reports/tables/data_split.csv", index=False)
    fold_table = pd.DataFrame({"cleaned_row": train_index, "title_group": train_groups.to_numpy(), "validation_fold": 0})
    for number, (_, validation_positions) in enumerate(cv, start=1):
        fold_table.loc[validation_positions, "validation_fold"] = number
    fold_table.to_csv(root / "reports/tables/cv_folds.csv", index=False)
    importance = permutation_importance(fitted[best_name], X_test, y_test, n_repeats=5,
                                       random_state=SEED, scoring="neg_mean_absolute_error", n_jobs=1)
    importance_table = pd.DataFrame({"feature": FEATURES, "mae_increase_mean": importance.importances_mean,
                                     "mae_increase_std": importance.importances_std}).sort_values("mae_increase_mean", ascending=False)
    importance_table.to_csv(root / "reports/tables/feature_importance.csv", index=False)
    metadata = {
        "best_model": best_name, "selection_metric": "Minimum grouped 5-fold CV MAE on the training set; dummy is a reference, not a candidate",
        "random_state": SEED, "target": TARGET, "target_unit": "million copies",
        "target_transformation": "log1p for LinearRegression and RandomForest; inverse is max(0, expm1(prediction)) in original units",
        "features": FEATURES, "excluded_leakage_features": REGIONAL_COLUMNS,
        "train_records": len(train_index), "test_records": len(test_index),
        "train_title_groups": int(train_groups.nunique()), "test_title_groups": int(groups.iloc[test_index].nunique()),
        "overlapping_title_groups": 0, "cv_folds": 5,
        "training_release_year_min": int(X_train["Year_of_Release"].min()),
        "training_release_year_max": int(X_train["Year_of_Release"].max()),
        "categories": {column: sorted(X_train[column].unique().tolist()) for column in CATEGORICAL_FEATURES},
        "trained_on": "training partition only; holdout test never included in fit",
        "cleaned_data_sha256": hashlib.sha256((root / "data/processed/video_game_sales_cleaned.csv").read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256((model_dir / "best_model.joblib").read_bytes()).hexdigest(),
        "limitations": ["Complete-case subset is not representative of all video games", "Snapshot is from 2016; no forecast for the current market", "Review scores are post-release information", "Sales numbers are rounded estimates"],
    }
    write_json(model_dir / "metadata.json", metadata)

    set_plot_style()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(cv_table["model"], cv_table["cv_mae_mean"], yerr=cv_table["cv_mae_std"], capsize=5)
    ax.set(ylabel="MAE, млн копій (менше — краще)", title="Вибір моделі: 5 групових фолдів лише на train")
    save_figure(fig, "11_model_comparison.png", root)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    best_predictions = prediction_arrays[best_name]
    for ax, log_scale in zip(axes, [False, True]):
        ax.scatter(y_test, best_predictions, alpha=.3, s=12)
        upper = max(y_test.max(), best_predictions.max()) * 1.02
        lower = min(y_test.min(), best_predictions.min()) if log_scale else 0
        ax.plot([lower, upper], [lower, upper], "r--", label="Ідеальний прогноз")
        ax.set(xlabel="Фактичні продажі, млн копій", ylabel="Прогноз, млн копій", title=f"{best_name}: тестові дані" + (" (log)" if log_scale else ""))
        if log_scale and lower > 0:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.legend()
    save_figure(fig, "12_actual_vs_predicted.png", root)
    fig, ax = plt.subplots(figsize=(10, 5))
    view = importance_table.sort_values("mae_increase_mean")
    ax.barh(view["feature"].map(FEATURE_LABELS), view["mae_increase_mean"], xerr=view["mae_increase_std"])
    ax.set(xlabel="Зростання MAE після перемішування, млн копій", title="Важливість ознак на тесті: це не причинний вплив")
    save_figure(fig, "13_feature_importance.png", root)
    return {"metrics": metrics, "cv_results": cv_table, "metadata": metadata,
            "importance": importance_table, "predictions": predictions_table}


def markdown_table(table: pd.DataFrame) -> str:
    """Small Markdown tables without an additional tabulate dependency."""
    def format_cell(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(str, table.columns)) + " |", "| " + " | ".join("---" for _ in table.columns) + " |"]
    lines += ["| " + " | ".join(format_cell(value) for value in row) + " |" for row in table.itertuples(index=False, name=None)]
    return "\n".join(lines)


def write_report(result: CleaningResult, tables: dict, training: dict, root: Path = ROOT) -> None:
    summary = result.summary
    metrics = training["metrics"]
    selected = metrics.loc[metrics["selected_by_cv"]].iloc[0]
    dummy = metrics.loc[metrics["model"].eq("DummyMedian")].iloc[0]
    improvement = (1 - selected["test_mae_millions"] / dummy["test_mae_millions"]) * 100
    genre = tables["by_genre"].iloc[0]
    platform = tables["by_platform"].iloc[0]
    top_game = tables["top_games"].iloc[0]
    report = f"""# Аналіз продажів відеоігор та прогнозування світових продажів

## Дані та одиниці вимірювання

Джерело: [Video Game Sales with Ratings — Rush Kirubi, Kaggle](https://www.kaggle.com/datasets/rush4ratio/video-game-sales-with-ratings).
Оригінальний файл: `Video_Games_Sales_as_at_22_Dec_2016.csv`. Знімок станом на 22 грудня 2016 року.
Один запис — назва гри, платформа та рік випуску; одна назва може мати декілька платформ.
Продажі вимірюються в **мільйонах копій**, а не в доларах. Це накопичені продажі до знімка, а не продажі за рік випуску.

## Очищення

Початково **{summary['raw_records']:,} записів** та {summary['raw_columns']} полів.
Після очищення: **{summary['cleaned_records']:,} повних записів**, **{summary['cleaned_unique_titles']:,} унікальних нормалізованих назв**,
{summary['cleaned_platforms']} платформ, {summary['cleaned_genres']} жанрів. Збережено {summary['retained_pct']:.2f}% початкових записів.
Пропусків після очищення: **{summary['cleaned_missing_cells']}**; повних дублікатів: **{summary['cleaned_exact_duplicates']}**;
повторів ключа «назва + платформа + рік»: **0**.

{markdown_table(result.audit)}

Правила: прибрати зайві пробіли; перетворити числові поля; вважати `tbd` відсутньою оцінкою;
перевірити діапазони оцінок, невід’ємність продажів, додатні цілі кількості відгуків і рік у межах 1970–2016.
Нульові світові продажі та майбутні щодо знімка роки не використовуються.
Для повтору бізнес-ключа збережено найповніший рядок; за однакової повноти — перший у джерелі.
Значення пропусків не вигадувалися: фінальний датасет містить тільки рядки з усіма 16 відомими полями.
Кожен вилучений рядок та причина збережені в `data/processed/removed_records.csv`.

**Обмеження complete-case підходу:** вилучено {100-summary['retained_pct']:.2f}% записів. Ігри без оцінок представлені гірше;
результати описують очищену підвибірку, а не всю ігрову індустрію.
`retention_by_platform.csv` і графік 10 показують, як змінюється представлення платформ.

## Результати аналізу

- Період випуску в очищених даних: **{summary['year_min']}–{summary['year_max']}**.
- Сума світових продажів очищеної вибірки: **{summary['total_sales_millions']:,.2f} млн копій**.
- Середні продажі запису: **{summary['mean_sales_millions']:.3f} млн**, медіана: **{summary['median_sales_millions']:.3f} млн**.
- Жанр із найбільшою сумою продажів: **{genre['Genre']}** — {genre['total_sales_millions']:.2f} млн копій.
- Платформа з найбільшою сумою продажів: **{platform['Platform']}** — {platform['total_sales_millions']:.2f} млн копій.
- Найбільші продажі одного запису: **{top_game['Name']} ({top_game['Platform']})** — {top_game[TARGET]:.2f} млн копій.

### Продажі за жанрами

{markdown_table(tables['by_genre'][['Genre', 'records', 'total_sales_millions', 'mean_critic_score', 'mean_user_score']])}

### Продажі за регіонами

{markdown_table(tables['regional_sales'])}

Регіональні й світові суми можуть трохи відрізнятися через округлення у джерелі.
Кореляції показують статистичний зв’язок, а не причинність. Залежність між сумою та її складовими не є новим відкриттям.

## Машинне навчання

Ціль: `Global_Sales`. Ознаки: рік, платформа, жанр, вікова категорія ESRB, оцінки критиків та користувачів,
кількість критиків і користувачів. `Rating` — **вікова категорія**, а не оцінка якості.
Регіональні продажі виключені, оскільки вони майже складають ціль. Назва гри, видавець та розробник у модель не входять.

Тест: приблизно 20% **груп назв** за `GroupShuffleSplit`, seed=42.
У train **{training['metadata']['train_records']:,} записів**, у test **{training['metadata']['test_records']:,}**.
Назви не перетинаються між вибірками. Навчання та вибір моделі виконані на train за 5-фолдовою груповою крос-валідацією.
Кодування категорій і масштабування навчаються окремо всередині кожного фолду.
Тест не використовується для вибору моделі чи параметрів. Збережена модель навчена тільки на train.

Моделі: Linear Regression та Random Forest; DummyMedian — орієнтир із постійним прогнозом медіани train.
Для двох моделей ціль перетворюється через `log1p`, прогноз повертається через `expm1` та обмежується знизу нулем,
оскільки від’ємні продажі неможливі. Це правило застосоване однаково в крос-валідації, тесті та збереженій моделі.
Це зменшує вплив дуже великих продажів, але може занижувати прогноз для хітів.

{markdown_table(metrics[['model', 'cv_mae_mean', 'cv_mae_std', 'test_mae_millions', 'test_rmse_millions', 'test_r2', 'selected_by_cv']])}

За мінімальною CV MAE серед двох моделей обрано **{selected['model']}**.
На відкладеному тесті: MAE **{selected['test_mae_millions']:.4f} млн копій** (приблизно {selected['test_mae_millions']*1_000_000:,.0f} копій),
RMSE **{selected['test_rmse_millions']:.4f} млн**, R² **{selected['test_r2']:.4f}**.
Зміна MAE щодо DummyMedian: **{improvement:.2f}% покращення** (від’ємне значення означало б погіршення).
R² може бути низьким або від’ємним: це чесний результат перевірки, а не гарантія високої точності.

MAE — середня абсолютна помилка; RMSE сильніше штрафує великі помилки; R² порівнює прогноз із прогнозом середнього.
Не слід трактувати R² як «відсоток правильних прогнозів».
Permutation importance оцінена на тесті для пояснення вже обраної моделі; її не використовували для повторного налаштування.

## Висновок і межі застосування

Побудовано відтворюваний процес: перевірка якості → очищення → таблиці та 13 графіків → групове навчання й перевірка моделей.
Збережено очищений CSV без пропусків та повторів, журнал вилучень, тестові прогнози та модель для нових прикладів.
Це **ретроспективна навчальна оцінка**, бо відгуки відомі після випуску, а дані завершуються у 2016 році.
Вона не доводить можливість точно передбачати продажі майбутніх ігор або сучасний ринок.
"""
    (root / "reports/report_uk.md").write_text(report, encoding="utf-8")


def main() -> None:
    raw = pd.read_csv(ROOT / "data/raw/video_game_sales.csv")
    result = clean_data(raw)
    save_cleaning(result)
    tables = explore_data(result)
    training = train_models(result.cleaned)
    write_report(result, tables, training)
    print(json.dumps(result.summary, ensure_ascii=False, indent=2))
    print(training["metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
