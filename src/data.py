"""
KDD stages 1 and 2: Selection and Preprocessing (cleaning).

load_raw()    reads the IBM Telco file exactly as downloaded.
clean()       applies row-level fixes that do not learn anything from the data,
              so it is safe to run before the train/test split.
select()      keeps the 19 customer attributes and the target and drops
              leakage, ID and location columns. The classifier uses 16 of the 19
              (config.FEATURES); the pipeline drops the other three itself.
load_dataset() chains the three and is what the other modules call.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import config


def cv_splitter() -> StratifiedKFold:
    """The one set of five stratified folds shared by every model (fair comparison)."""
    return StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def load_raw(path=config.RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw Excel file (7,043 rows x 33 columns)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            f"Download Telco_customer_churn.xlsx from {config.DATASET_URL}\n"
            f"and place it in {path.parent}, or run: python scripts/00_download_data.py"
        )
    return pd.read_excel(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix data-quality issues found in the exploration stage.

    * Total Charges is stored as text and is blank (" ") for 11 customers whose
      tenure is 0 months. They have not been billed yet, so their true total is
      0. This is a fixed rule per row, not a statistic learned from the data,
      so applying it before the split cannot leak test information.
    * The target "Churn Label" (Yes/No) becomes a 0/1 column "Churn".
    * Leading/trailing spaces are stripped from text columns.
    """
    df = df.copy()

    # Strip only real strings: Total Charges mixes numbers and blank strings,
    # and .str.strip() would turn its numbers into NaN.
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    df[text_cols] = df[text_cols].apply(lambda s: s.map(lambda v: v.strip() if isinstance(v, str) else v))

    total = pd.to_numeric(df["Total Charges"], errors="coerce")
    blank_total = total.isna()
    # Every blank total must belong to a brand-new customer (tenure 0).
    unexpected = blank_total & (df["Tenure Months"] != 0)
    if unexpected.any():
        raise ValueError(f"{int(unexpected.sum())} customers have a blank Total Charges "
                         "but a tenure above 0; the cleaning rule does not cover them")
    df["Total Charges"] = total.fillna(0.0)

    labels = set(df[config.TARGET_LABEL].dropna().unique())
    if not labels <= {"Yes", "No"} or df[config.TARGET_LABEL].isna().any():
        raise ValueError(f"'{config.TARGET_LABEL}' must contain only Yes/No, found {sorted(map(str, labels))}")
    df[config.TARGET] = (df[config.TARGET_LABEL] == "Yes").astype(int)
    return df


def select(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the 19 customer attributes and the target; drop leakage, ID and location columns."""
    return df[config.ALL_FEATURES + [config.TARGET]].copy()


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Return X (19 attribute columns) and y (0/1 churn flag) for all 7,043 customers."""
    df = select(clean(load_raw()))
    return df[config.ALL_FEATURES], df[config.TARGET]


def make_split(X: pd.DataFrame, y: pd.Series):
    """
    Stratified 60 / 20 / 20 train / validation / test split with a fixed seed.

    train       tuning and model comparison (5-fold cross-validation)
    validation  probability calibration and the decision threshold
    test        used once, at the very end

    All three parts keep the 26.5% churn rate. The row indices are saved to disk so every
    later stage (and every team member) uses exactly the same rows.
    """
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    # VAL_SIZE is a share of ALL rows, so take VAL / (1 - TEST) of what is left.
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=config.VAL_SIZE / (1 - config.TEST_SIZE),
        stratify=y_rest, random_state=config.RANDOM_STATE)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.SPLIT_INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump({"train_index": X_train.index.tolist(),
                   "val_index": X_val.index.tolist(),
                   "test_index": X_test.index.tolist()}, f)
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_split():
    """Reload the saved split: (X_train, X_val, X_test, y_train, y_val, y_test), 19 attributes each."""
    if not config.SPLIT_INDEX_PATH.exists():
        raise FileNotFoundError("Run scripts/02_baseline_and_freeze.py first to create the split.")
    X, y = load_dataset()
    with open(config.SPLIT_INDEX_PATH, encoding="utf-8") as f:
        idx = json.load(f)
    tr, va, te = (np.array(idx[k]) for k in ("train_index", "val_index", "test_index"))
    return X.loc[tr], X.loc[va], X.loc[te], y.loc[tr], y.loc[va], y.loc[te]
