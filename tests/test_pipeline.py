"""Test cleaning semantics and leakage protections, not the internals of sklearn."""
import numpy as np
import pandas as pd
import pytest

from src.game_sales.pipeline import (
    FEATURES, REGIONAL_COLUMNS, TARGET, build_model, canonical_titles, clean_data, grouped_split,
)
from src.game_sales.transforms import nonnegative_expm1


@pytest.fixture
def records():
    return pd.DataFrame([
        {"Name": f"Game {i}", "Platform": "PS4", "Year_of_Release": 2015, "Genre": "Action",
         "Publisher": "Publisher", "NA_Sales": .1, "EU_Sales": .1, "JP_Sales": .0,
         "Other_Sales": .01, "Global_Sales": .21, "Critic_Score": 80, "Critic_Count": 20,
         "User_Score": "7.5", "User_Count": 100, "Developer": "Developer", "Rating": "T"}
        for i in range(12)
    ])


def test_missing_tbd_invalid_scores_and_future_years_are_removed(records):
    records.loc[0, "User_Score"] = "tbd"
    records.loc[1, "Critic_Score"] = 101
    records.loc[2, "Year_of_Release"] = 2020
    records.loc[3, "Publisher"] = " "
    result = clean_data(records)
    assert len(result.cleaned) == 8
    assert not result.cleaned.isna().any().any()
    assert result.summary["removed_records"] == 4
    assert set(result.removed["Source_Row"]) == {2, 3, 4, 5}
    assert result.audit["removed_rows"].sum() + len(result.cleaned) == len(records)


def test_same_title_on_other_platform_is_not_a_duplicate(records):
    other_platform = records.iloc[[0]].copy()
    other_platform["Platform"] = "XOne"
    duplicate = records.iloc[[1]].copy()
    result = clean_data(pd.concat([records, other_platform, duplicate], ignore_index=True))
    assert len(result.cleaned) == 13
    assert result.summary["cleaned_unique_titles"] == 12
    assert result.summary["exact_duplicates_removed"] == 1


def test_conflicting_business_key_keeps_the_more_complete_record(records):
    conflict = records.iloc[[0]].copy()
    conflict["Name"] = "  GAME   0  "
    conflict["Developer"] = None
    result = clean_data(pd.concat([conflict, records], ignore_index=True))
    assert len(result.cleaned) == 12
    assert result.summary["business_duplicates_removed"] == 1
    assert result.cleaned.loc[result.cleaned["Name"].eq("Game 0"), "Developer"].iloc[0] == "Developer"


def test_zero_regional_sales_and_real_blockbusters_are_preserved(records):
    records.loc[0, "Global_Sales"] = 82.53
    result = clean_data(records)
    assert len(result.cleaned) == len(records)
    assert result.cleaned["JP_Sales"].eq(0).all()
    assert result.cleaned[TARGET].max() == 82.53


def test_train_test_title_groups_are_disjoint_and_deterministic(records):
    other_platform = records.copy()
    other_platform["Platform"] = "XOne"
    other_platform["Name"] = other_platform["Name"].str.upper()
    combined = pd.concat([records, other_platform], ignore_index=True)
    train, test, groups = grouped_split(combined)
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    assert len(train) + len(test) == len(combined)
    np.testing.assert_array_equal(train, grouped_split(combined)[0])
    assert canonical_titles(pd.Series([" ＧＡＭＥ  0 "])).iloc[0] == "game 0"


def test_feature_list_excludes_target_and_its_regional_components():
    assert TARGET not in FEATURES
    assert not set(REGIONAL_COLUMNS) & set(FEATURES)


def test_pipeline_accepts_unseen_category_without_fitting_on_it(records):
    model = build_model("LinearRegression")
    cleaned = clean_data(records).cleaned
    model.fit(cleaned[FEATURES], cleaned[TARGET])
    unseen = cleaned.iloc[[0]][FEATURES].copy()
    unseen["Platform"] = "UNSEEN"
    predictions = model.predict(unseen)
    assert np.isfinite(predictions).all()
    encoder = model.regressor_.named_steps["preprocessing"].named_transformers_["category"]
    assert "UNSEEN" not in encoder.categories_[0]


def test_empty_or_incomplete_schema_is_rejected(records):
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_data(records.drop(columns="Genre"))
    with pytest.raises(ValueError, match="empty"):
        clean_data(records.iloc[:0])


def test_sales_inverse_transform_cannot_predict_negative_copies():
    original_sales = np.array([0, .01, .5, 82.53])
    np.testing.assert_allclose(nonnegative_expm1(np.log1p(original_sales)), original_sales)
    assert nonnegative_expm1(np.array([-2.0, -.1])).tolist() == [0.0, 0.0]
