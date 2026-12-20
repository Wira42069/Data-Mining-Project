"""Data cleaning, leakage guard, feature lists and the frozen 60/20/20 split."""
import json

import pandas as pd
import pytest

from src import config
from src.data import clean, load_split


def test_feature_lists_are_consistent():
    assert len(config.ALL_FEATURES) == 19 and len(config.FEATURES) == 16
    assert set(config.FEATURES) <= set(config.ALL_FEATURES)
    assert set(config.ALL_FEATURES) - set(config.FEATURES) == set(config.EXCLUDED_FEATURES)
    assert set(config.NUMERIC_FEATURES).isdisjoint(config.CATEGORICAL_FEATURES)
    assert config.FEATURES == config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES
    grouped = [c for cols in config.FEATURE_GROUPS.values() for c in cols]
    assert sorted(grouped) == sorted(config.FEATURES + config.ENGINEERED_FEATURES), \
        "every model attribute (input or engineered) belongs to exactly one SHAP group"
    assert set(config.INTERNET_ADDONS) <= set(config.SERVICE_FEATURES)


def test_dataset_checksum_matches_the_data_readme():
    readme = (config.DATA_DIR / "README.md").read_text(encoding="utf-8")
    assert f"`{config.DATASET_SHA256}`" in readme


def test_model_does_not_use_demographics_or_the_monthly_bill():
    for col in ["Gender", "Senior Citizen", "Monthly Charges"]:
        assert col in config.ALL_FEATURES and col not in config.FEATURES


def test_no_leakage_or_id_columns_are_predictors():
    forbidden = set(config.LEAKAGE_COLUMNS) | set(config.ID_LOCATION_COLUMNS) | {config.TARGET_LABEL, config.TARGET}
    assert forbidden.isdisjoint(config.ALL_FEATURES)


def _frame(**overrides):
    df = pd.DataFrame({
        "Tenure Months": [0, 5],
        "Total Charges": [" ", 120.5],
        "Contract": [" Month-to-month ", "Two year"],
        config.TARGET_LABEL: ["No", "Yes"],
    })
    for k, v in overrides.items():
        df[k] = v
    return df


def test_clean_fills_blank_total_for_new_customers_and_strips_text():
    out = clean(_frame())
    assert out["Total Charges"].tolist() == [0.0, 120.5]
    assert out["Contract"].tolist() == ["Month-to-month", "Two year"]
    assert out[config.TARGET].tolist() == [0, 1]


def test_clean_strips_pandas_string_dtype():
    df = _frame()
    df["Contract"] = df["Contract"].astype("string")
    assert clean(df)["Contract"].tolist() == ["Month-to-month", "Two year"]


def test_clean_rejects_blank_total_for_an_existing_customer():
    with pytest.raises(ValueError, match="blank Total Charges"):
        clean(_frame(**{"Tenure Months": [3, 5]}))


def test_clean_rejects_unknown_target_labels():
    with pytest.raises(ValueError, match="Yes/No"):
        clean(_frame(**{config.TARGET_LABEL: ["No", "Maybe"]}))


def test_raw_file_cleans_without_missing_values(raw_data):
    df = clean(raw_data)
    assert len(df) == 7043
    assert df[config.ALL_FEATURES].isna().sum().sum() == 0
    assert 0.26 < df[config.TARGET].mean() < 0.27


def test_saved_split_is_disjoint_stratified_60_20_20(raw_data):
    if not config.SPLIT_INDEX_PATH.exists():
        pytest.skip("split missing; run scripts/02_baseline_and_freeze.py")
    idx = json.loads(config.SPLIT_INDEX_PATH.read_text(encoding="utf-8"))
    train, val, test = (set(idx[k]) for k in ("train_index", "val_index", "test_index"))
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
    assert len(train) + len(val) + len(test) == 7043
    assert abs(len(test) / 7043 - config.TEST_SIZE) < 0.001
    assert abs(len(val) / 7043 - config.VAL_SIZE) < 0.001
    X_train, X_val, X_test, y_train, y_val, y_test = load_split()
    assert list(X_train.columns) == config.ALL_FEATURES
    assert max(y_train.mean(), y_val.mean(), y_test.mean()) - min(y_train.mean(), y_val.mean(), y_test.mean()) < 0.005
