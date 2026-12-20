"""
Stage 2 - Split the data, run the two baselines, and FREEZE the evaluation protocol.

  1. Stratified 60 / 20 / 20 train / validation / test split (indices saved to
     models/train_val_test_split.json). Validation is first used in stage 04 (calibration
     and threshold); test is used once, at the end of stage 04.
  2. The dummy baseline and the plain (untuned) Logistic Regression benchmark are
     scored with stratified five-fold cross-validation on the TRAINING split only.
  3. The protocol is written to reports/frozen_criteria.json BEFORE any model is tuned:
     primary metric (PR-AUC), near-tie margin, tie-break order and how the decision
     threshold will be chosen. Re-running this script will not overwrite it unless you
     pass --refreeze.

Input : data/raw/Telco_customer_churn.xlsx
Output: models/train_val_test_split.json, reports/frozen_criteria.json,
        reports/tables/baseline_cv.csv
"""
import argparse
import json
from datetime import datetime

import pandas as pd
from sklearn.model_selection import cross_validate

import _bootstrap  # noqa: F401
from src import config
from src.data import cv_splitter, load_dataset, make_split
from src.metrics import METRIC_NAMES, build_scorers
from src.models import build_dummy, build_lr_benchmark
from src.utils import release_workers, with_retry


def summarise(name: str, cv_out: dict) -> dict:
    row = {"model": name}
    for m in METRIC_NAMES:
        scores = cv_out[f"test_{m}"]
        row[f"{m}_mean"] = scores.mean()
        row[f"{m}_std"] = scores.std(ddof=1)
    return row


def main(refreeze: bool) -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    if config.FROZEN_CRITERIA_PATH.exists() and not refreeze:
        print(f"Protocol already frozen in {config.FROZEN_CRITERIA_PATH}; not overwriting.")
        print("Pass --refreeze only if you deliberately want to reset the experiment.")
        return

    # 1. Split -------------------------------------------------------------
    X, y = load_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = make_split(X, y)
    for name, part, target in [("Train", X_train, y_train), ("Validation", X_val, y_val),
                               ("Test", X_test, y_test)]:
        print(f"{name:<11} {len(part):>5,} customers ({target.mean():.1%} churn)")

    # 2. Baselines on training folds ---------------------------------------
    X_fit = X_train[config.FEATURES]  # the 16 attributes the models use
    rows = []
    for name, pipe in [("Dummy (stratified)", build_dummy()),
                       ("Logistic Regression benchmark", build_lr_benchmark())]:
        out = with_retry(lambda n: cross_validate(pipe, X_fit, y_train, cv=cv_splitter(),
                                                  scoring=build_scorers(), n_jobs=n), name)
        rows.append(summarise(name, out))
    release_workers()
    baseline = pd.DataFrame(rows)
    baseline.to_csv(config.TABLES_DIR / "baseline_cv.csv", index=False)
    print(baseline.round(3).T)

    # 3. Freeze the protocol ---------------------------------------------------
    lr = baseline.set_index("model").loc["Logistic Regression benchmark"]
    frozen = {
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "primary_metric": config.PRIMARY_METRIC,
        "near_tie_margin": config.NEAR_TIE_MARGIN,
        "interpretability_order": config.INTERPRETABILITY_ORDER,
        "selection_rule": (
            "Rank the tuned variants by 5-fold CV mean PR-AUC on the training split. Variants within "
            f"{config.NEAR_TIE_MARGIN} of the best count as a tie; the tie goes to the most interpretable "
            f"model (order: {', '.join(config.INTERPRETABILITY_ORDER)})."
        ),
        "calibration_rule": "Platt scaling fitted on the validation split",
        "threshold_rule": "decision threshold = F1-optimal calibrated probability on the validation split",
        "test_rule": "the test split is scored once, after every choice above is fixed",
        "lr_benchmark_cv_pr_auc": round(float(lr["pr_auc_mean"]), 4),
        "lr_benchmark_cv_roc_auc": round(float(lr["roc_auc_mean"]), 4),
        "n_features": len(config.FEATURES),
        "features": config.FEATURES,
        "engineered_features": config.ENGINEERED_FEATURES,
        "train_size": int(len(X_train)),
        "val_size": int(len(X_val)),
        "test_size": int(len(X_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "val_churn_rate": round(float(y_val.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
    }
    with open(config.FROZEN_CRITERIA_PATH, "w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2)
    print("FROZEN:", json.dumps(frozen, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--refreeze", action="store_true",
                        help="overwrite the previously frozen protocol (resets the experiment)")
    main(parser.parse_args().refreeze)
