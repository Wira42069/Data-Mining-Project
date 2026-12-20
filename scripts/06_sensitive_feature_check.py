"""
Stage 6 - Sensitivity check for the demographic attributes Gender and Senior Citizen.

Should these attributes be used, and does performance differ across these groups?
The final model does NOT use them. Two checks:

  1. Reverse ablation (training split, cross-validation only): re-run the selected
     variant with the same settings and folds, with Gender added, with Senior
     Citizen added, and with both added. If adding them barely changes PR-AUC,
     leaving them out costs nothing.
  2. Subgroup results on the test set come from stage 04
     (reports/tables/test_subgroups.csv and test_subgroup_tests.csv) and are
     summarised here.

This stage informs recommendations; it does NOT change the final model, which
was fixed before the test set was used.

Input : stage 03/04 outputs
Output: reports/tables/sensitive_ablation_cv.csv
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate

import _bootstrap  # noqa: F401
from src import config
from src.data import cv_splitter, load_split
from src.metrics import build_scorers
from src.models import build_pipeline
from src.utils import release_workers, with_retry


def main() -> None:
    with open(config.TEST_RESULTS_PATH, encoding="utf-8") as f:
        results = json.load(f)
    with open(config.BEST_PARAMS_PATH, encoding="utf-8") as f:
        spec = json.load(f)[results["selected_variant"]]
    X_train, _, _, y_train, _, _ = load_split()
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    scorers = {k: v for k, v in build_scorers().items() if k in ("pr_auc", "roc_auc")}

    n = len(config.FEATURES)
    settings = {
        f"Final model ({n} attributes)": [],
        "+ Gender": ["Gender"],
        "+ Senior Citizen": ["Senior Citizen"],
        "+ Gender and Senior Citizen": ["Gender", "Senior Citizen"],
    }
    rows, base_folds = [], None
    for label, added in settings.items():
        categorical = config.CATEGORICAL_FEATURES + added
        pipe = build_pipeline(spec["model"], spec["strategy"], spw, categorical=categorical)
        pipe.set_params(**{f"clf__{k}": v for k, v in spec["params"].items()})
        cols = config.NUMERIC_FEATURES + categorical
        out = with_retry(lambda j: cross_validate(pipe, X_train[cols], y_train, cv=cv_splitter(),
                                                  scoring=scorers, n_jobs=j), label)
        folds = out["test_pr_auc"]
        if base_folds is None:
            base_folds = folds
        row = {"setting": label, "attributes": len(cols)}
        for m in scorers:
            row[f"{m}_mean"] = out[f"test_{m}"].mean()
            row[f"{m}_std"] = out[f"test_{m}"].std(ddof=1)
        diff = folds - base_folds
        row["paired_diff_vs_final_mean"] = float(diff.mean())
        row["paired_diff_vs_final_std"] = float(diff.std(ddof=1)) if np.any(diff) else 0.0
        rows.append(row)
        print(f"{label:<32} PR-AUC {row['pr_auc_mean']:.3f} | ROC-AUC {row['roc_auc_mean']:.3f} | "
              f"paired diff {row['paired_diff_vs_final_mean']:+.3f}", flush=True)
    release_workers()
    table = pd.DataFrame(rows)
    table.to_csv(config.TABLES_DIR / "sensitive_ablation_cv.csv", index=False)

    sub = pd.read_csv(config.TABLES_DIR / "test_subgroups.csv")
    print("\nTest-set subgroup results (from stage 04):")
    print(sub.round(3).to_string(index=False))
    tests = pd.read_csv(config.TABLES_DIR / "test_subgroup_tests.csv")
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
