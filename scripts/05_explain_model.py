"""
Stage 5 - Interpretation: explain the final model with SHAP.

Global view : which attribute groups the model relies on most across the test set,
              and in which direction each segment of customers is pushed.
Local view  : why two HYPOTHETICAL customers get a high or low risk score.
              (We do not show real rows from the dataset - proposal section 3.)

Collinearity: Monthly Charges is almost exactly the sum of the prices of the services a
customer has (checked here on the training split), so the model leaves it out and uses the
services themselves. Total Charges is still roughly tenure x monthly bill, so related
attributes can offset each other. Explanations are therefore summed per attribute group
(config.FEATURE_GROUPS), which is exact because SHAP values are additive. The engineered
columns count in their own group (Add-on Count -> Services, New Customer -> Tenure).
The per-attribute table is still saved.

SHAP shows how attributes move the model's score, not what causes churn.

Input : models/final_model.joblib, models/train_val_test_split.json
Output: models/shap_background.npz (SHAP reference rows for the demo)
        reports/tables/shap_group_importance.csv, shap_by_segment.csv,
        shap_example_profiles.csv, shap_feature_importance.csv, shap_collinearity.json
        reports/figures/shap_importance.png, shap_by_segment.png,
        shap_dependence_tenure.png, shap_example_profiles.png
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import _bootstrap  # noqa: F401
from src import config, plots
from src.data import load_split
from src.explain import ChurnExplainer
from src.profiles import profiles_frame

# Two made-up customers (shared with the demo app) illustrate local explanations.
EXAMPLE_PROFILES = profiles_frame()

TENURE_BINS = [0, 6, 12, 24, 48, 72]
TENURE_LABELS = ["0-6 months", "7-12 months", "13-24 months", "25-48 months", "49-72 months"]

# Service levels whose prices make up the monthly bill (for the collinearity check).
SERVICE_LEVELS = [
    ("Phone Service", "Yes"), ("Multiple Lines", "Yes"), ("Internet Service", "DSL"),
    ("Internet Service", "Fiber optic"), ("Online Security", "Yes"), ("Online Backup", "Yes"),
    ("Device Protection", "Yes"), ("Tech Support", "Yes"), ("Streaming TV", "Yes"),
    ("Streaming Movies", "Yes"),
]

# (group, attribute that splits customers into segments) - shows the direction of each group's effect.
SEGMENTS = [
    ("Contract", "Contract"),
    ("Tenure & total charges", "Tenure band"),
    ("Services", "Internet Service"),
    ("Payment method", "Payment Method"),
    ("Paperless billing", "Paperless Billing"),
    ("Partner & dependents", "Dependents"),
]


def segment_label(attr: str, level: str) -> str:
    if attr == "Internet Service":
        return "no internet" if level == "No" else f"{level} internet"
    if attr == "Dependents":
        return "has dependents" if level == "Yes" else "no dependents"
    if attr == "Senior Citizen":
        return "senior" if level == "Yes" else "not senior"
    if attr == "Paperless Billing":
        return "paperless" if level == "Yes" else "paper bill"
    return str(level)


def collinearity(X: pd.DataFrame) -> dict:
    """
    How much of Monthly Charges the services explain (the reason it is left out of the
    model), the price of each service, and tenure vs total charges.
    """
    keys = SERVICE_LEVELS
    services = pd.DataFrame({f"{a} = {lvl}": (X[a] == lvl).astype(float) for a, lvl in keys}, index=X.index)
    reg = LinearRegression().fit(services, X["Monthly Charges"])
    resid = X["Monthly Charges"] - reg.predict(services)
    return {
        "r2_monthly_charges_from_services": round(float(reg.score(services, X["Monthly Charges"])), 5),
        "service_prices_fitted": {c: round(float(b), 2) for c, b in zip(services.columns, reg.coef_)},
        "price_intercept": round(float(reg.intercept_), 2),
        "residual_sd": round(float(resid.std()), 2),
        "max_abs_residual": round(float(resid.abs().max()), 2),
        "corr_tenure_total_charges": round(float(X["Tenure Months"].corr(X["Total Charges"])), 3),
    }


def main() -> None:
    plots.apply_style()
    model = joblib.load(config.FINAL_MODEL_PATH)
    X_train, _, X_test, _, _, _ = load_split()
    explainer = ChurnExplainer(model, X_train)
    print(f"Explaining {model.name} with {type(explainer.explainer).__name__} (unit: {explainer.unit})")
    # The demo (and Streamlit Cloud) loads this instead of the raw dataset.
    np.savez_compressed(config.SHAP_BACKGROUND_PATH, bg_enc=explainer.background_encoded)
    coll = collinearity(X_train)
    (config.TABLES_DIR / "shap_collinearity.json").write_text(json.dumps(coll, indent=2), encoding="utf-8")
    print("Collinearity check (training set):", coll)

    # Kernel SHAP is slow, so it uses a sample; tree/linear explainers use all test rows.
    slow = model.model_name in ("KNN", "SVM")
    X_exp = X_test.sample(300, random_state=config.RANDOM_STATE) if slow else X_test
    feat_shap = explainer.feature_shap(X_exp)
    grp_shap = explainer.group_shap_from_features(feat_shap)

    # ---------------- Per-attribute importance (kept for transparency) -----
    f_imp = feat_shap.abs().mean().sort_values(ascending=False)
    pd.DataFrame({"feature": f_imp.index, "mean_abs_shap": f_imp.values,
                  "share_of_total": f_imp.values / f_imp.sum()}).to_csv(
        config.TABLES_DIR / "shap_feature_importance.csv", index=False)

    # ---------------- Group importance (test set) ---------------------------
    g_imp = grp_shap.abs().mean().sort_values(ascending=False)
    imp_table = pd.DataFrame({
        "group": g_imp.index,
        "members": ["; ".join(config.FEATURE_GROUPS[g]) for g in g_imp.index],
        "mean_abs_shap": g_imp.values,
        "share_of_total": g_imp.values / g_imp.sum(),
    })
    imp_table.to_csv(config.TABLES_DIR / "shap_group_importance.csv", index=False)
    print(imp_table[["group", "mean_abs_shap", "share_of_total"]].round(3).to_string(index=False))

    top = g_imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(top.index, top.values, color=plots.BLUE, height=0.55)
    for i, v in enumerate(top.values):
        ax.text(v, i, f"  {v / g_imp.sum():.0%}", va="center", fontsize=9, color=plots.INK)
    ax.set_xlim(0, top.max() * 1.15)
    ax.set_xlabel(f"Mean |SHAP value| ({explainer.unit})")
    ax.grid(axis="y", visible=False)
    ax.set_title("What the model relies on most (test set, attribute groups)")
    plots.save(fig, "shap_importance")

    # ---------------- Direction: mean group SHAP per customer segment ----
    seg_X = X_exp.copy()
    seg_X["Tenure band"] = pd.cut(seg_X["Tenure Months"], TENURE_BINS, labels=TENURE_LABELS, include_lowest=True)
    rows = []
    for group, attr in SEGMENTS:
        for level, idx in seg_X.groupby(attr, observed=True).groups.items():
            rows.append({"group": group, "segment_attribute": attr, "segment": str(level),
                         "label": segment_label(attr, str(level)), "customers": len(idx),
                         "mean_shap": grp_shap.loc[idx, group].mean()})
    seg = pd.DataFrame(rows)
    seg.to_csv(config.TABLES_DIR / "shap_by_segment.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 6.4))
    y, ticks, labels = 0.0, [], []
    for group, attr in SEGMENTS:
        block = seg[seg.group == group]
        if attr != "Tenure band":
            block = block.sort_values("mean_shap", ascending=False)
        for r in block.itertuples():
            color = plots.ORANGE if r.mean_shap > 0 else plots.BLUE
            ax.barh(y, r.mean_shap, color=color, height=0.7)
            ax.text(r.mean_shap, y, f" {r.mean_shap:+.2f} ",
                    va="center", ha="left" if r.mean_shap > 0 else "right", fontsize=8, color=plots.INK_2)
            ticks.append(y)
            labels.append(f"{group}: {r.label}")
            y += 1
        y += 0.6
    ax.axvline(0, color=plots.INK_2, linewidth=1)
    ax.set_yticks(ticks, labels, fontsize=8.5)
    ax.invert_yaxis()
    lim = seg["mean_shap"].abs().max() * 1.3
    ax.set_xlim(-lim, lim)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Average SHAP value of the group for customers in the segment ({explainer.unit})")
    ax.set_title("Which customers the model pushes towards churn (orange) or away (blue)")
    plots.save(fig, "shap_by_segment")

    # ---------------- Dependence: tenure ---------------------------------
    tenure_effect = grp_shap["Tenure & total charges"]
    corr = np.corrcoef(X_exp["Tenure Months"], tenure_effect)[0, 1]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.scatter(X_exp["Tenure Months"], tenure_effect, s=10, alpha=0.5, color=plots.BLUE, edgecolors="none")
    ax.axhline(0, color=plots.INK_2, linewidth=1)
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel(f"SHAP: tenure & total charges ({explainer.unit})")
    ax.set_title("Newer customers: tenure pushes risk up" if corr < 0 else "Effect of tenure & total charges")
    plots.save(fig, "shap_dependence_tenure")

    # ---------------- Local explanations (hypothetical profiles) -------
    probs = model.predict_proba(EXAMPLE_PROFILES)
    rows = []
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.6))
    for ax, (name, row), p in zip(axes, EXAMPLE_PROFILES.iterrows(), probs):
        table = explainer.explain_one(row.to_frame().T, top_k=6)
        table.insert(0, "profile", name)
        table["churn_probability"] = p
        table["risk_label"] = model.risk_label(p)
        rows.append(table)
        t = table.iloc[::-1]
        colors = [plots.ORANGE if c > 0 else plots.BLUE for c in t["contribution"]]
        ax.barh([f"{f}: {v}" for f, v in zip(t["feature"], t["value"])], t["contribution"],
                color=colors, height=0.55)
        ax.axvline(0, color=plots.INK_2, linewidth=1)
        ax.grid(axis="y", visible=False)
        lim = max(1.4, table["contribution"].abs().max() * 1.1)
        ax.set_xlim(-lim, lim)
        shown = f"{p:.0%}" if p >= 0.01 else "under 1%"
        ax.set_title(f"{name} (hypothetical): {shown} churn risk, {model.risk_label(p)}", fontsize=11, loc="left")
    axes[-1].set_xlabel(f"Contribution ({explainer.unit}); orange raises risk, blue lowers it")
    fig.tight_layout()
    plots.save(fig, "shap_example_profiles")
    pd.concat(rows).to_csv(config.TABLES_DIR / "shap_example_profiles.csv", index=False)
    for name, p in zip(EXAMPLE_PROFILES.index, probs):
        print(f"{name}: churn probability {p:.1%} -> {model.risk_label(p)}")


if __name__ == "__main__":
    main()
