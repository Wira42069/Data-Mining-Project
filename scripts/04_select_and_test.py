"""
Stage 4 - Evaluation: apply the frozen selection rule, calibrate on validation, test ONCE.

  1. Select the final variant with the rule frozen in stage 02, using cross-validation
     scores on the training split only: best CV PR-AUC, near-ties (0.005) go to the most
     interpretable model.
  2. Fit it on the training split (60%).
  3. On the VALIDATION split (20%), which the model has not seen:
       - fit Platt scaling, so the scores become calibrated probabilities;
       - choose the decision threshold that maximises F1 ("High risk");
       - "Medium risk" starts at the training churn rate.
  4. Score the untouched TEST split (20%) a single time: PR-AUC, ROC-AUC, F1, precision,
     recall with bootstrap 95% CIs, calibration, confusion matrix, lift, risk tiers, an
     error analysis, a subgroup (fairness) check, and the two baselines for reference.

Input : stage 02/03 outputs
Output: models/final_model.joblib, reports/test_results.json,
        reports/tables/selection.csv, test_baselines.csv, test_gains.csv, test_subgroups.csv,
        test_subgroup_tests.csv, test_risk_tiers.csv, test_error_analysis.csv,
        model_coefficients.csv
        reports/figures/test_*.png
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score

import _bootstrap  # noqa: F401
from src import config, plots
from src.data import load_split
from src.features import extract_inference_preprocessor, output_to_input_map
from src.final_model import ChurnRiskModel, fit_calibrator
from src.metrics import (bootstrap_ci, calibration_metrics, f1_optimal_threshold, get_score, point_metrics,
                         two_proportion_z_test)
from src.models import MODEL_NAMES, build_dummy, build_lr_benchmark, build_pipeline
from src.selection import select_from_frozen


def select_variant(cv: pd.DataFrame, frozen: dict) -> tuple[pd.Series, pd.DataFrame]:
    """The frozen selection rule (src/selection.py) applied to the 11 tuned variants."""
    return select_from_frozen(cv[cv["model"].isin(MODEL_NAMES)], frozen)


def feature_options(X: pd.DataFrame) -> dict:
    """Allowed values for the demo form, taken from the training data (all 19 attributes)."""
    opts = {}
    for c in config.ALL_CATEGORICAL_FEATURES:
        opts[c] = sorted(X[c].unique().tolist())
    for c in config.ALL_NUMERIC_FEATURES:
        opts[c] = {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median())}
    return opts


def model_coefficients(pipeline, model_name: str) -> pd.DataFrame:
    """Coefficients (Logistic Regression) or impurity importances (trees) per encoded column."""
    prep = extract_inference_preprocessor(pipeline)
    names = list(prep.get_feature_names_out())
    owner = output_to_input_map(prep.encoder)
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "coef_"):
        coef = clf.coef_.ravel()
        out = pd.DataFrame({"encoded_feature": names, "attribute": owner, "coefficient": coef,
                            "odds_ratio": np.exp(coef)})
        out["kind"] = "log-odds coefficient (numerics per 1 SD)"
        return out.reindex(out["coefficient"].abs().sort_values(ascending=False).index)
    if hasattr(clf, "feature_importances_"):
        out = pd.DataFrame({"encoded_feature": names, "attribute": owner,
                            "importance": clf.feature_importances_})
        out["kind"] = "impurity importance"
        return out.sort_values("importance", ascending=False)
    return pd.DataFrame({"encoded_feature": names, "attribute": owner})


def error_analysis(X: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, prob: np.ndarray) -> pd.DataFrame:
    """Profile of the customers in each cell of the confusion matrix."""
    cell = np.select([(y_pred == 1) & (y_true == 1), (y_pred == 1) & (y_true == 0),
                      (y_pred == 0) & (y_true == 1)], ["Caught churner (TP)", "False alarm (FP)",
                                                       "Missed churner (FN)"], "Correctly cleared (TN)")
    rows = []
    for name in ["Caught churner (TP)", "False alarm (FP)", "Missed churner (FN)", "Correctly cleared (TN)"]:
        m = cell == name
        g = X[m]
        rows.append({
            "cell": name, "customers": int(m.sum()),
            "mean_predicted_risk": float(prob[m].mean()) if m.any() else np.nan,
            "median_tenure_months": float(g["Tenure Months"].median()) if m.any() else np.nan,
            "mean_monthly_charges": float(g["Monthly Charges"].mean()) if m.any() else np.nan,
            "share_month_to_month": float((g["Contract"] == "Month-to-month").mean()) if m.any() else np.nan,
            "share_fiber": float((g["Internet Service"] == "Fiber optic").mean()) if m.any() else np.nan,
            "share_electronic_check": float((g["Payment Method"] == "Electronic check").mean()) if m.any() else np.nan,
            "share_no_tech_support": float((g["Tech Support"] == "No").mean()) if m.any() else np.nan,
        })
    return pd.DataFrame(rows)


def main() -> None:
    plots.apply_style()
    with open(config.FROZEN_CRITERIA_PATH, encoding="utf-8") as f:
        frozen = json.load(f)
    cv = pd.read_csv(config.CV_RESULTS_PATH)
    with open(config.BEST_PARAMS_PATH, encoding="utf-8") as f:
        best_params = json.load(f)

    # ---------------------------------------------------------------------
    # 1. Selection (training-split CV only)
    # ---------------------------------------------------------------------
    chosen, ranking = select_variant(cv, frozen)
    ranking.to_csv(config.TABLES_DIR / "selection.csv", index=False)
    top = ranking[ranking["is_top"]].iloc[0]
    print(f"Top CV PR-AUC: {top['variant']} ({top['pr_auc_mean']:.3f})")
    print(f"Selected (frozen rule): {chosen['variant']} ({chosen['pr_auc_mean']:.3f})")

    X_train_all, X_val_all, X_test_all, y_train, y_val, y_test = load_split()
    X_train, X_val, X_test = (X[config.FEATURES] for X in (X_train_all, X_val_all, X_test_all))

    # ---------------------------------------------------------------------
    # 2. Fit on the training split
    # ---------------------------------------------------------------------
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    spec = best_params[chosen["variant"]]
    pipeline = build_pipeline(spec["model"], spec["strategy"], scale_pos_weight=spw)
    pipeline.set_params(**{f"clf__{k}": v for k, v in spec["params"].items()})
    pipeline.fit(X_train, y_train)
    is_prob = hasattr(pipeline, "predict_proba")

    # ---------------------------------------------------------------------
    # 3. Calibration and threshold on the validation split
    # ---------------------------------------------------------------------
    val_raw = get_score(pipeline, X_val)
    calibrator = fit_calibrator(val_raw, y_val.values, is_prob)
    model = ChurnRiskModel(
        name=chosen["variant"], model_name=spec["model"], strategy=spec["strategy"],
        pipeline=pipeline, calibrator=calibrator, is_probability=is_prob,
        threshold_high=np.nan, threshold_medium=float(y_train.mean()),
        params=spec["params"], feature_options=feature_options(X_train_all),
        features=list(config.FEATURES),
    )
    p_val = model.calibrate_raw(val_raw)
    model.threshold_high = f1_optimal_threshold(y_val.values, p_val)
    if model.threshold_high <= model.threshold_medium:
        raise SystemExit(f"F1 threshold {model.threshold_high:.3f} is below the average churn rate; "
                         "the Medium band would be empty")
    val = point_metrics(y_val.values, p_val, model.threshold_high)
    val_calibration = calibration_metrics(y_val.values, p_val)
    print(f"Decision threshold (F1-optimal on validation) = {model.threshold_high:.3f}; "
          f"validation F1 {val['f1']:.3f}, PR-AUC {val['pr_auc']:.3f}")
    joblib.dump(model, config.FINAL_MODEL_PATH)
    model_coefficients(pipeline, spec["model"]).to_csv(config.TABLES_DIR / "model_coefficients.csv", index=False)

    # ---------------------------------------------------------------------
    # 4. The single test-set evaluation
    # ---------------------------------------------------------------------
    p_test = model.predict_proba(X_test)
    y_true = y_test.values
    y_pred = (p_test >= model.threshold_high).astype(int)
    test = point_metrics(y_true, p_test, model.threshold_high)
    ci = bootstrap_ci(y_true, p_test, model.threshold_high)
    cm = confusion_matrix(y_true, y_pred)
    test_calibration = calibration_metrics(y_true, p_test)

    # Baselines on the same test rows (ranking metrics; fitted on the training split).
    base_rows = []
    for name, pipe in [("Dummy (stratified)", build_dummy()),
                       ("Logistic Regression benchmark (untuned)", build_lr_benchmark())]:
        s = get_score(pipe.fit(X_train, y_train), X_test)
        base_rows.append({"model": name, "pr_auc": average_precision_score(y_true, s),
                          "roc_auc": roc_auc_score(y_true, s)})
    base_rows.append({"model": f"Final model: {model.name}", "pr_auc": test["pr_auc"], "roc_auc": test["roc_auc"]})
    baselines = pd.DataFrame(base_rows)
    baselines.to_csv(config.TABLES_DIR / "test_baselines.csv", index=False)

    # Risk tiers as the demo shows them
    tier = np.array([model.risk_label(p) for p in p_test])
    tiers = pd.DataFrame([{
        "tier": name, "customers": int((tier == name).sum()),
        "churners": int(y_true[tier == name].sum()),
        "churn_rate": float(y_true[tier == name].mean()) if (tier == name).any() else np.nan,
        "mean_predicted": float(p_test[tier == name].mean()) if (tier == name).any() else np.nan,
        "share_of_customers": float((tier == name).mean()),
        "share_of_churners": float(y_true[tier == name].sum() / y_true.sum()),
    } for name in ["High", "Medium", "Low"]])
    tiers.to_csv(config.TABLES_DIR / "test_risk_tiers.csv", index=False)

    errors = error_analysis(X_test_all, y_true, y_pred, p_test)
    errors.to_csv(config.TABLES_DIR / "test_error_analysis.csv", index=False)

    # Lift: what share of churners is in the top k% of the ranking?
    order = np.argsort(-p_test)
    captured = np.cumsum(y_true[order]) / y_true.sum()
    share = np.arange(1, len(order) + 1) / len(order)
    gains = pd.DataFrame({"top_share": [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]})
    gains["customers"] = (gains["top_share"] * len(order)).round().astype(int)
    gains["churners_in_top"] = [int(y_true[order][:n].sum()) for n in gains["customers"]]
    gains["share_of_churners"] = gains["churners_in_top"] / y_true.sum()
    gains["precision_in_top"] = gains["churners_in_top"] / gains["customers"]
    gains["lift"] = gains["share_of_churners"] / gains["top_share"]
    gains.to_csv(config.TABLES_DIR / "test_gains.csv", index=False)

    # Subgroup (fairness) check for the demographic attributes the model does NOT use.
    # The model never sees them, but it can still treat the groups differently through
    # related attributes, so we compare flag rates, precision and recall between groups.
    sub_rows, test_rows = [], []
    for col in config.SENSITIVE_FEATURES:
        levels = sorted(X_test_all[col].unique())
        stats = {}
        for level in levels:
            mask = (X_test_all[col] == level).values
            m = point_metrics(y_true[mask], p_test[mask], model.threshold_high)
            sub_ci = bootstrap_ci(y_true[mask], p_test[mask], model.threshold_high,
                                  keys=["precision", "recall", "roc_auc"])
            stats[level] = m
            sub_rows.append({
                "attribute": col, "group": level, "customers": m["customers"],
                "churners": m["churners"], "churn_rate": y_true[mask].mean(), "flagged": m["flagged"],
                "flag_rate": m["flagged"] / m["customers"],
                "precision": m["precision"], "precision_ci_low": sub_ci["precision"][0],
                "precision_ci_high": sub_ci["precision"][1],
                "recall": m["recall"], "recall_ci_low": sub_ci["recall"][0], "recall_ci_high": sub_ci["recall"][1],
                "roc_auc": m["roc_auc"], "roc_auc_ci_low": sub_ci["roc_auc"][0],
                "roc_auc_ci_high": sub_ci["roc_auc"][1],
                "mean_predicted_risk": p_test[mask].mean(),
            })
        a, b = stats[levels[0]], stats[levels[1]]
        for metric, ka, na, kb, nb in [
            ("flag rate", a["flagged"], a["customers"], b["flagged"], b["customers"]),
            ("precision", a["true_positives"], a["flagged"], b["true_positives"], b["flagged"]),
            ("recall", a["true_positives"], a["churners"], b["true_positives"], b["churners"]),
        ]:
            z = two_proportion_z_test(ka, na, kb, nb)
            test_rows.append({"attribute": col, "comparison": f"{levels[0]} vs {levels[1]}",
                              "metric": metric, "rate_a": ka / na if na else np.nan,
                              "rate_b": kb / nb if nb else np.nan, **z})
    subgroups = pd.DataFrame(sub_rows)
    subgroups.to_csv(config.TABLES_DIR / "test_subgroups.csv", index=False)
    subgroup_tests = pd.DataFrame(test_rows)
    subgroup_tests.to_csv(config.TABLES_DIR / "test_subgroup_tests.csv", index=False)

    if chosen["variant"] == top["variant"]:
        reason = "highest cross-validated PR-AUC on the training split"
    else:
        reason = (f"within {frozen['near_tie_margin']} PR-AUC of the top variant ({top['variant']}, "
                  f"{top['pr_auc_mean']:.3f}) and more interpretable")

    results = {
        "selected_variant": chosen["variant"],
        "top_cv_variant": top["variant"],
        "selection_reason": reason,
        "params": spec["params"],
        "n_features": len(config.FEATURES),
        "features": list(config.FEATURES),
        "engineered_features": list(config.ENGINEERED_FEATURES),
        "cv_pr_auc_selected": float(chosen["pr_auc_mean"]),
        "cv_pr_auc_selected_std": float(chosen["pr_auc_std"]),
        "cv_roc_auc_selected": float(chosen["roc_auc_mean"]),
        "cv_pr_auc_top": float(top["pr_auc_mean"]),
        "lr_benchmark_cv_pr_auc": frozen["lr_benchmark_cv_pr_auc"],
        "threshold_high": model.threshold_high,
        "threshold_medium": model.threshold_medium,
        "calibrator": model.calibrator_params,
        "validation": val,
        "validation_calibration": val_calibration,
        "test": test,
        "test_ci95": ci,
        "test_calibration": test_calibration,
        "test_baselines": baselines.to_dict(orient="records"),
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
        "risk_tiers": tiers.to_dict(orient="records"),
        "lift_top_20": float(gains.loc[gains["top_share"] == 0.20, "lift"].iloc[0]),
        "test_mean_predicted_risk": float(p_test.mean()),
        "test_observed_churn_rate": float(y_true.mean()),
        "subgroup_min_p_value": float(subgroup_tests["p_value"].min()),
        "split_sizes": {"train": int(len(X_train)), "validation": int(len(X_val)), "test": int(len(X_test))},
    }
    with open(config.TEST_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: results[k] for k in ["test", "test_ci95", "confusion_matrix", "test_calibration"]},
                     indent=2))
    print(baselines.round(3).to_string(index=False))
    print(tiers.round(3).to_string(index=False))
    print(subgroup_tests.round(4).to_string(index=False))

    # ---------------------------------------------------------------------
    # Figures
    # ---------------------------------------------------------------------
    color = plots.MODEL_COLORS[model.model_name]

    # Confusion matrix at the decision threshold
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(cm, cmap=plt.cm.Blues, vmin=0, vmax=cm.max() * 1.15)
    labels = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{labels[i][j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.6 else plots.INK, fontsize=10)
    ax.set_xticks([0, 1], ["Predicted stay", "Predicted churn"])
    ax.set_yticks([0, 1], ["Stayed", "Churned"])
    ax.set_xlabel("Model decision")
    ax.set_ylabel("Actual outcome")
    ax.grid(False)
    ax.set_title(f"Test set, threshold {model.threshold_high:.2f}")
    plots.save(fig, "test_confusion_matrix")

    # PR curve on test with the operating point
    p, r, _ = precision_recall_curve(y_true, p_test)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(r, p, color=color, label=f"{model.name} (test PR-AUC {test['pr_auc']:.3f})")
    ax.axhline(y_true.mean(), color=plots.NEUTRAL, linewidth=1)
    ax.text(0.99, y_true.mean() + 0.015, f"Random ranking ({y_true.mean():.1%})", color=plots.INK_2,
            fontsize=9, ha="right")
    ax.plot([test["recall"]], [test["precision"]], marker="o", markersize=9,
            color=color, markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"F1 threshold: precision {test['precision']:.0%}, recall {test['recall']:.0%}",
                (test["recall"], test["precision"]), xytext=(0.05, 0.12), color=plots.INK,
                arrowprops=dict(arrowstyle="-", color=plots.INK_2, linewidth=1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right")
    ax.set_title("Precision-recall on the held-out test set")
    plots.save(fig, "test_pr_curve")

    # Calibration (reliability) curve
    frac_pos, mean_pred = calibration_curve(y_true, p_test, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], color=plots.NEUTRAL, linewidth=1, label="Perfect calibration")
    ax.plot(mean_pred, frac_pos, color=color, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, label="Final model (test)")
    ax.set_xlabel("Predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    ax.set_title("Calibration on the test set")
    plots.save(fig, "test_calibration")

    # Cumulative gains
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(np.r_[0, share], np.r_[0, captured], color=color, label=model.name)
    ax.plot([0, 1], [0, 1], color=plots.NEUTRAL, linewidth=1, label="Random ranking")
    for _, g in gains[gains["top_share"].isin([0.1, 0.2, 0.3])].iterrows():
        ax.plot([g["top_share"]], [g["share_of_churners"]], marker="o", markersize=8,
                color=color, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"top {g['top_share']:.0%} → {g['share_of_churners']:.0%} of churners",
                    (g["top_share"], g["share_of_churners"]),
                    xytext=(14, -16), textcoords="offset points", fontsize=9, color=plots.INK,
                    va="top", bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"))
    ax.set_xlabel("Share of customers, ranked riskiest first")
    ax.set_ylabel("Share of all churners")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    ax.set_title("Cumulative gains on the test set")
    plots.save(fig, "test_cumulative_gains")


if __name__ == "__main__":
    main()
