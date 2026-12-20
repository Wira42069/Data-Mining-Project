"""
Stage 3 - Data Mining: tune and compare every model variant with cross-validation.

11 variants = 6 models x 2 imbalance strategies (KNN has no class-weight option).
Each variant is tuned with RandomizedSearchCV on the SAME five stratified folds of the
TRAINING split, scored with the SAME metrics, and refit on the frozen primary metric
(PR-AUC). The validation and test splits are not used here. The search budget grows
with the size of the search space (config.N_ITER_BY_MODEL: 20 candidates for Logistic
Regression up to 40 for XGBoost).

Input : data/raw/..., models/train_val_test_split.json, reports/frozen_criteria.json
Output: reports/tables/cv_model_comparison.csv   (one row per variant + baselines)
        reports/tables/cv_fold_scores.csv        (fold-level PR-AUC)
        models/best_params.json
        models/oof_scores.csv                    (out-of-fold scores, best variant per model)
        reports/figures/cv_pr_auc_comparison.png, cv_pr_curves.png, cv_roc_curves.png

Each finished variant is saved in models/cv_cache/, so an interrupted run resumes
where it stopped. The cache is ignored automatically when the pipeline, search
space or folds change; use --fresh to force a full re-run.

Runtime: roughly 15-30 minutes on a laptop with one worker process (CHURN_N_JOBS=1).
"""
import argparse
import hashlib
import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict

import _bootstrap  # noqa: F401
from src import config, plots
from src.data import cv_splitter, load_split
from src.metrics import METRIC_NAMES, build_scorers
from src.models import (MODEL_FAMILY, MODEL_NAMES, SEARCH_SPACES, STRATEGIES, STRATEGY_LABELS,
                        build_dummy, build_pipeline, supports, variant_name)
from src.utils import release_workers, with_retry

STRATEGY_MARKERS = {"none": "o", "class_weight": "^"}


def to_builtin(value):
    """Make numpy numbers JSON-serialisable."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def oof_scores(estimator, X, y, folds, n_jobs) -> np.ndarray:
    method = "predict_proba" if hasattr(estimator, "predict_proba") else "decision_function"
    out = cross_val_predict(clone(estimator), X, y, cv=folds, method=method, n_jobs=n_jobs)
    return out[:, 1] if out.ndim == 2 else out


def variant_signature(pipeline, space: dict, metric: str, train_index, n_iter: int) -> str:
    """Fingerprint of everything that changes a variant's result; a cached result is reused only if it matches."""
    def describe(dist):
        if hasattr(dist, "dist"):  # a scipy distribution such as loguniform(1e-3, 1e2)
            return dist.dist.name, dist.args, sorted(dist.kwds.items())
        return list(dist)

    settings = {k: v for k, v in pipeline.get_params(deep=True).items() if not hasattr(v, "get_params")}
    parts = [sorted(settings.items(), key=lambda kv: kv[0]), sorted((k, describe(v)) for k, v in space.items()),
             metric, n_iter, config.N_FOLDS, config.RANDOM_STATE, list(train_index), config.FEATURES,
             config.ENGINEERED_FEATURES]
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def tune_variant(model: str, strategy: str, X, y, folds, scorers, spw: float, metric: str) -> dict:
    """Random search for one variant; returns its summary row, fold scores and best settings."""
    name = variant_name(model, strategy)
    t0 = time.time()

    def search_with(n_jobs):
        search = RandomizedSearchCV(
            build_pipeline(model, strategy, scale_pos_weight=spw),
            param_distributions=SEARCH_SPACES[model],
            n_iter=config.N_ITER_BY_MODEL[model],
            scoring=scorers,
            refit=metric,                     # the frozen primary metric picks the settings
            cv=folds,
            n_jobs=n_jobs,
            random_state=config.RANDOM_STATE,
            error_score="raise",
        )
        return search.fit(X, y)

    search = with_retry(search_with, name)
    best, res = search.best_index_, search.cv_results_

    row = {"variant": name, "model": model, "strategy": STRATEGY_LABELS[strategy],
           "strategy_key": strategy, "family": MODEL_FAMILY[model]}
    fold_rows = []
    for m in METRIC_NAMES:
        folds_m = np.array([res[f"split{k}_test_{m}"][best] for k in range(config.N_FOLDS)])
        row[f"{m}_mean"] = folds_m.mean()
        row[f"{m}_std"] = folds_m.std(ddof=1)
        if m == metric:
            fold_rows = [{"variant": name, "model": model, "strategy": STRATEGY_LABELS[strategy],
                          "fold": k + 1, metric: s} for k, s in enumerate(folds_m)]
    row["n_iter"] = config.N_ITER_BY_MODEL[model]
    row["fit_time_s"] = res["mean_fit_time"][best]
    row["search_time_s"] = time.time() - t0
    params = {k.replace("clf__", ""): to_builtin(v) for k, v in search.best_params_.items()}
    return {"row": row, "fold_rows": fold_rows, "params": params}


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and compare all model variants with 5-fold CV.")
    parser.add_argument("--fresh", action="store_true", help="ignore cached results and re-tune every variant")
    args = parser.parse_args()

    plots.apply_style()
    with open(config.FROZEN_CRITERIA_PATH, encoding="utf-8") as f:
        frozen = json.load(f)
    metric = frozen["primary_metric"]

    X_train, _, _, y_train, _, _ = load_split()  # validation and test deliberately ignored
    X_train = X_train[config.FEATURES]           # the 16 attributes the models use
    folds = cv_splitter()
    scorers = build_scorers()
    spw = float((y_train == 0).sum() / (y_train == 1).sum())  # about 2.77 negatives per positive
    cache_dir = config.MODELS_DIR / "cv_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    rows, fold_rows, best_params = [], [], {}
    for model in MODEL_NAMES:
        for strategy in STRATEGIES:
            if not supports(model, strategy):
                continue
            name = variant_name(model, strategy)
            signature = variant_signature(build_pipeline(model, strategy, scale_pos_weight=spw),
                                          SEARCH_SPACES[model], metric, X_train.index,
                                          config.N_ITER_BY_MODEL[model])
            cache_file = cache_dir / f"{model}_{strategy}.joblib".lower().replace(" ", "_")
            cached = joblib.load(cache_file) if cache_file.exists() and not args.fresh else None
            if cached is not None and cached.get("signature") == signature:
                result, note = cached, "  (cached)"
            else:
                result = tune_variant(model, strategy, X_train, y_train, folds, scorers, spw, metric)
                result["signature"] = signature
                joblib.dump(result, cache_file)
                note = ""

            row = result["row"]
            rows.append(row)
            fold_rows += result["fold_rows"]
            best_params[name] = {"model": model, "strategy": strategy, "params": result["params"]}
            print(f"{name:<40} PR-AUC {row['pr_auc_mean']:.3f} +/- {row['pr_auc_std']:.3f} | "
                  f"ROC-AUC {row['roc_auc_mean']:.3f} | F1@default {row['f1_mean']:.3f} | "
                  f"{row['search_time_s']:.0f}s{note}", flush=True)

    release_workers()  # free memory before plotting
    table = pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False)

    # Add the two baselines from stage 02 for a single comparison table.
    base = pd.read_csv(config.TABLES_DIR / "baseline_cv.csv")
    base = base.rename(columns={"model": "variant"})
    base["model"] = base["variant"]
    base["strategy"] = "Original data"
    base["strategy_key"] = "none"
    base["family"] = base["variant"].map({"Dummy (stratified)": "Baseline",
                                          "Logistic Regression benchmark": "Linear (benchmark, untuned)"})
    table = pd.concat([table, base], ignore_index=True)
    table.to_csv(config.CV_RESULTS_PATH, index=False)
    pd.DataFrame(fold_rows).to_csv(config.TABLES_DIR / "cv_fold_scores.csv", index=False)
    with open(config.BEST_PARAMS_PATH, "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)

    # ------------------------------------------------------------------
    # Figure 1: primary metric for every variant (mean +/- 1 SD across folds)
    # ------------------------------------------------------------------
    tuned = table[table["strategy_key"].isin(STRATEGIES) & table["model"].isin(MODEL_NAMES)]
    order = tuned.groupby("model")["pr_auc_mean"].max().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    offsets = {"none": -0.15, "class_weight": 0.15}
    for _, r in tuned.iterrows():
        yv = order.index(r["model"]) + offsets[r["strategy_key"]]
        ax.errorbar(r["pr_auc_mean"], yv, xerr=r["pr_auc_std"],
                    fmt=STRATEGY_MARKERS[r["strategy_key"]], color=plots.MODEL_COLORS[r["model"]],
                    markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                    elinewidth=1.5, capsize=0)
    lr_mean = frozen["lr_benchmark_cv_pr_auc"]
    ax.axvline(lr_mean, color=plots.INK_2, linewidth=1, linestyle=":")
    ax.text(lr_mean, len(order) - 0.45, " untuned LR benchmark", color=plots.INK_2, fontsize=9)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_ylim(-0.6, len(order) - 0.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("PR-AUC (5-fold CV mean ± 1 SD, training split)")
    handles = [plt.Line2D([], [], marker=STRATEGY_MARKERS[s], linestyle="", color=plots.INK_2,
                          markersize=8, label=STRATEGY_LABELS[s]) for s in STRATEGIES]
    ax.legend(handles=handles, loc="lower right", title="Imbalance strategy")
    ax.set_title(f"Primary metric for all {len(tuned)} tuned variants")
    plots.save(fig, "cv_pr_auc_comparison")

    # ------------------------------------------------------------------
    # Out-of-fold curves for the best variant of each model + dummy
    # ------------------------------------------------------------------
    best_per_model = tuned.sort_values("pr_auc_mean", ascending=False).groupby("model").head(1)
    oof = pd.DataFrame({"y": y_train.values}, index=y_train.index)
    for _, r in best_per_model.iterrows():
        spec = best_params[r["variant"]]
        est = build_pipeline(spec["model"], spec["strategy"], scale_pos_weight=spw)
        est.set_params(**{f"clf__{k}": v for k, v in spec["params"].items()})
        oof[r["variant"]] = with_retry(lambda n: oof_scores(est, X_train, y_train, folds, n), r["variant"])
    oof["Dummy (stratified)"] = oof_scores(build_dummy(), X_train, y_train, folds, 1)
    oof.to_csv(config.MODELS_DIR / "oof_scores.csv")
    release_workers()

    fig_pr, ax_pr = plt.subplots(figsize=(6.6, 4.6))
    fig_roc, ax_roc = plt.subplots(figsize=(6.6, 4.6))
    for _, r in best_per_model.sort_values("pr_auc_mean", ascending=False).iterrows():
        color = plots.MODEL_COLORS[r["model"]]
        p, rc, _ = precision_recall_curve(oof["y"], oof[r["variant"]])
        fpr, tpr, _ = roc_curve(oof["y"], oof[r["variant"]])
        ax_pr.plot(rc, p, color=color, linewidth=1.8, label=f"{r['variant']} (PR-AUC {r['pr_auc_mean']:.3f})")
        ax_roc.plot(fpr, tpr, color=color, linewidth=1.8, label=f"{r['variant']} (AUC {r['roc_auc_mean']:.3f})")
    ax_pr.axhline(y_train.mean(), color=plots.NEUTRAL, linewidth=1)
    ax_pr.text(0.45, y_train.mean() + 0.015, "Dummy / random", color=plots.INK_2, fontsize=9)
    ax_roc.plot([0, 1], [0, 1], color=plots.NEUTRAL, linewidth=1, label="Dummy / random (AUC 0.5)")
    for ax, xl, yl, title in [
        (ax_pr, "Recall", "Precision", "Precision-recall curves (out-of-fold, training set)"),
        (ax_roc, "False positive rate", "True positive rate (recall)", "ROC curves (out-of-fold, training set)"),
    ]:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title)
        if ax is ax_pr:  # the empty area between the dummy line and the curves
            ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.3))
        else:
            ax.legend(fontsize=8, loc="lower right")
    plots.save(fig_pr, "cv_pr_curves")
    plots.save(fig_roc, "cv_roc_curves")

    print("\nTop 5 variants by PR-AUC:")
    print(table.head(5)[["variant", "pr_auc_mean", "pr_auc_std", "roc_auc_mean", "f1_mean"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
