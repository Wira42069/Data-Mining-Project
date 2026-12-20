"""
Churn Risk Assistant - Streamlit demo (KDD stage 5: putting the knowledge to use).

Run from the project root:
    streamlit run app/streamlit_app.py

Input : customer attributes typed into the form, or a CSV/Excel file of customers
Output: calibrated churn probability, risk label (High / Medium / Low) and the
        attribute groups that raise or lower the score (SHAP risk drivers).

Requires models/final_model.joblib and models/shap_background.npz, produced by
`python scripts/run_all.py`. The app never needs the raw dataset.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.explain import ChurnExplainer  # noqa: E402
from src.profiles import EXAMPLE_PROFILES  # noqa: E402
from src.scoring import (INTERNET_ADDONS, CustomerFileError, format_probability,  # noqa: E402
                         read_customer_file, score_customers, validate_customers)

st.set_page_config(page_title="Churn Risk Assistant", page_icon="📉", layout="wide")

RAISE_COLOR, LOWER_COLOR = "#f47230", "#257de0"
SAMPLE_PATH = ROOT / "app" / "sample_customers.csv"   # 25 hypothetical customers
MAX_EXPLAINED_ROWS = 1000                             # SHAP for the top of a long list only

# Two made-up customers for a quick demo (shared with scripts/05_explain_model.py).
PRESETS = EXAMPLE_PROFILES


# ---------------------------------------------------------------------------
# Loading (cached so the app stays fast)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the model...")
def load_model_and_explainer():
    if not (config.FINAL_MODEL_PATH.exists() and config.SHAP_BACKGROUND_PATH.exists()):
        return None, None
    model = joblib.load(config.FINAL_MODEL_PATH)
    bg_enc = np.load(config.SHAP_BACKGROUND_PATH)["bg_enc"]
    return model, ChurnExplainer(model, background_encoded=bg_enc)


@st.cache_data
def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def contribution_chart(drivers: pd.DataFrame, unit: str) -> alt.Chart:
    data = drivers.copy()
    data["label"] = data["feature"] + ": " + data["value"].astype(str)
    data["effect"] = data["direction"].str.capitalize()
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, size=18)
        .encode(
            x=alt.X("contribution:Q", title=f"SHAP contribution to the churn score ({unit})",
                    scale=alt.Scale(nice=True, padding=12)),
            # One label per bar: a fixed step per row and no overlap pruning (Vega hid every other label).
            y=alt.Y("label:N", sort=alt.EncodingSortField("contribution", op="max", order="descending"),
                    title=None, axis=alt.Axis(labelLimit=360, labelOverlap=False)),
            # The caption under the chart names the colours, so no legend (it was clipped on narrow layouts).
            color=alt.Color("effect:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk", "Neutral"],
                                                         range=[RAISE_COLOR, LOWER_COLOR, "#9aa0a6"]),
                            legend=None),
            tooltip=["feature", "value", alt.Tooltip("contribution:Q", format="+.3f"), "effect"],
        )
        .properties(height=alt.Step(34), padding={"left": 8, "right": 24, "top": 8, "bottom": 8})
    )


def top_drivers(explainer: ChurnExplainer, data: pd.DataFrame) -> pd.Series:
    """Name of the attribute group that raises each customer's risk the most."""
    groups = explainer.group_shap(data)
    top = groups.idxmax(axis=1)
    return top.where(groups.max(axis=1) > 0, "(nothing raises the score)")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
model, explainer = load_model_and_explainer()
st.title("Churn Risk Assistant")
st.caption("Data Mining final project · IBM Telco Customer Churn sample data (fictional company) · "
           "calibrated churn probabilities with SHAP explanations")

if model is None:
    st.error("No trained model found. From the project folder run:  `python scripts/run_all.py`")
    st.stop()

test_results = load_json(config.TEST_RESULTS_PATH)
opts = model.feature_options

with st.sidebar:
    st.header("How to read the result")
    st.markdown(
        f"""
- **Churn probability**: calibrated probability that the customer churns (Platt scaling
  fitted on a held-out validation split).
- **High risk** (≥ {model.threshold_high:.0%}): the model predicts churn. This threshold
  maximises F1 on the validation split.
- **Medium risk** (≥ {model.threshold_medium:.0%}, the average churn rate): above-average risk.
- **Low risk**: below the average churn rate.
"""
    )
    st.divider()
    st.markdown(f"**Model:** {model.name}")
    st.markdown(f"**Inputs:** {len(model.features)} customer attributes, plus 2 engineered features "
                "(add-on count, new customer). Gender, senior status and the monthly bill are not used.")
    st.caption("SHAP risk drivers show what the model relies on (association), not proven causes of churn.")

tab_single, tab_batch, tab_model = st.tabs(["Score one customer", "Score a customer list", "Model evaluation"])

# ---------------------------------------------------------------- Tab 1 ----
with tab_single:
    if "preset" not in st.session_state:
        st.session_state.preset = list(PRESETS)[0]
    pick = st.radio("Start from an example profile (all values can be changed):",
                    list(PRESETS), horizontal=True, key="preset")
    base = PRESETS[pick]

    def select(col, label=None, disabled=False, forced=None, depends_on="", choices=None):
        """Dropdown limited to the categories seen in training. `depends_on` is part of
        the widget key, so a dependent field resets when its parent field changes."""
        choices = choices or opts[col]
        value = forced if forced is not None else base[col]
        value = value if value in choices else choices[0]
        return st.selectbox(label or col, choices, index=choices.index(value),
                            disabled=disabled, key=f"{pick}-{col}-{depends_on}")

    left, right = st.columns([5, 6], gap="large")
    with left:
        a1, a2 = st.columns(2)
        with a1:
            st.markdown("**Account**")
            tenure = st.slider("Tenure (months)", 0, 72, int(base["Tenure Months"]), key=f"{pick}-tenure")
            contract = select("Contract")
            paperless = select("Paperless Billing")
            payment = select("Payment Method")
            partner = select("Partner")
            dependents = select("Dependents")
        with a2:
            st.markdown("**Services**")
            internet = select("Internet Service")
            no_net = internet == "No"
            # Every customer has phone or internet service: without internet, phone is required.
            phone = select("Phone Service", disabled=no_net, depends_on=internet,
                           forced="Yes" if no_net else None)
            lines = select("Multiple Lines", disabled=phone == "No", depends_on=phone,
                           forced="No phone service" if phone == "No" else
                           (base["Multiple Lines"] if base["Multiple Lines"] != "No phone service" else "No"),
                           choices=None if phone == "No" else [c for c in opts["Multiple Lines"]
                                                               if c != "No phone service"])
            addons = {}
            for col in INTERNET_ADDONS:
                default = base[col] if base[col] != "No internet service" else "No"
                addons[col] = select(col, disabled=no_net, depends_on=internet,
                                     forced="No internet service" if no_net else default,
                                     choices=None if no_net else [c for c in opts[col]
                                                                  if c != "No internet service"])

        services = {"Phone Service": phone, "Multiple Lines": lines, "Internet Service": internet, **addons}
        monthly = st.number_input("Average monthly bill ($)", 0.0, 150.0, float(base["Monthly Charges"]),
                                  step=5.0, key=f"{pick}-monthly",
                                  help="Only used to pre-fill Total charges; the model itself does not use it.")
        total = st.number_input(
            "Total charges to date ($)", 0.0, 9000.0, float(round(tenure * monthly, 2)), step=10.0,
            help="Pre-filled as tenure x the monthly bill; edit if known.",
            key=f"{pick}-total-{tenure}-{monthly}")

    customer = {
        "Tenure Months": tenure, "Total Charges": total,
        "Partner": partner, "Dependents": dependents, **services,
        "Contract": contract, "Paperless Billing": paperless, "Payment Method": payment,
    }
    row = pd.DataFrame([customer])[model.features]
    prob = float(model.predict_proba(row)[0])
    label = model.risk_label(prob)
    drivers = explainer.explain_one(row, top_k=6)

    with right:
        badge = {"High": ":red-background[**HIGH RISK**] · predicted to churn",
                 "Medium": ":orange-background[**MEDIUM RISK**] · above the average churn rate",
                 "Low": ":green-background[**LOW RISK**] · below the average churn rate"}[label]
        m1, m2 = st.columns([1, 2])
        m1.metric("Churn probability", format_probability(prob),
                  delta=f"{(prob - model.threshold_medium) * 100:+.0f} pts vs average",
                  delta_color="inverse")
        with m2:
            st.markdown(badge)
            st.caption(f"Decision threshold {model.threshold_high:.0%} (F1-optimal on the validation split); "
                       f"average churn rate {model.threshold_medium:.0%}.")
        st.markdown("**Risk drivers** (grouped SHAP values for this customer)")
        st.altair_chart(contribution_chart(drivers, explainer.unit), width="stretch")
        st.caption("Orange bars push the score up, blue bars pull it down, grey bars barely move it. Related "
                   "attributes are grouped (e.g. all services and the add-on count together). These are the "
                   "model's associations, not causes.")

# ---------------------------------------------------------------- Tab 2 ----
with tab_batch:
    st.markdown("Upload a CSV or Excel file with one row per customer. Required columns:")
    st.code(", ".join(model.features), language=None)
    st.caption("Optional: Monthly Charges, Gender and Senior Citizen (kept in the output, never used for scoring) "
               "and any reference column. Column names and values are matched ignoring case. Total Charges may "
               "be empty only when Tenure Months is 0.")
    b1, b2 = st.columns([1, 1])
    if b1.button("Load the example list (25 hypothetical customers)"):
        st.session_state["batch_file"] = (SAMPLE_PATH.name, SAMPLE_PATH.read_bytes())
    b2.download_button("Download the example file", SAMPLE_PATH.read_bytes(), "sample_customers.csv", "text/csv")
    upload = st.file_uploader("Customer file", type=["csv", "xlsx"])
    if upload is not None:
        st.session_state["batch_file"] = (upload.name, upload.getvalue())

    scored = None
    if "batch_file" in st.session_state:
        name, payload = st.session_state["batch_file"]
        st.caption(f"Scoring: {name}")
        try:
            raw = read_customer_file(name, payload)
        except CustomerFileError as err:
            st.error(str(err))
            raw = None
        if raw is not None:
            check = validate_customers(raw, opts)
            if not check.ok:
                st.error("Please fix the file and upload it again:\n\n"
                         + "\n".join(f"- {p}" for p in check.errors))
            else:
                for note in check.warnings:
                    st.warning(note)
                scored = score_customers(model, check.data)
                explain_rows = scored[scored["risk_label"] != "Low"].head(MAX_EXPLAINED_ROWS)
                scored.insert(scored.columns.get_loc("risk_label") + 1, "top_risk_driver", "")
                if len(explain_rows):
                    scored.loc[explain_rows.index, "top_risk_driver"] = top_drivers(explainer, explain_rows)

    if scored is not None:
        counts = scored["risk_label"].value_counts()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("High risk (predicted churn)", int(counts.get("High", 0)))
        m2.metric("Medium risk", int(counts.get("Medium", 0)))
        m3.metric("Low risk", int(counts.get("Low", 0)))
        m4.metric("Expected churners", f"{scored['churn_probability'].sum():.1f}",
                  help="Sum of the calibrated probabilities: the expected number of churners in this list.")
        tiers = st.multiselect("Show risk tiers", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
        shown = scored[scored["risk_label"].isin(tiers)]
        st.dataframe(shown, width="stretch", hide_index=True, column_config={
            "churn_probability": st.column_config.ProgressColumn(
                "Churn probability", format="percent", min_value=0.0, max_value=1.0),
            "risk_label": st.column_config.TextColumn("Risk"),
            "top_risk_driver": st.column_config.TextColumn(
                "Top risk driver", help="Attribute group that raises this customer's score the most (SHAP); "
                                        "shown for High and Medium risk."),
        })
        st.download_button("Download the scored list (CSV)",
                           scored.round({"churn_probability": 4}).to_csv(index=False),
                           "scored_customers.csv", "text/csv")

# ---------------------------------------------------------------- Tab 3 ----
with tab_model:
    if test_results:
        t, ci = test_results["test"], test_results["test_ci95"]
        cal = test_results.get("test_calibration", {})
        sizes = test_results.get("split_sizes", {})
        st.markdown(f"**Selected model:** {test_results['selected_variant']}  \n"
                    f"*Why:* {test_results['selection_reason']}")
        st.markdown(f"**Held-out test split** ({t['customers']:,} customers, scored once; 95% bootstrap "
                    f"confidence intervals). Train {sizes.get('train', 0):,} · validation "
                    f"{sizes.get('validation', 0):,} · test {sizes.get('test', 0):,}.")
        k1, k2, k3 = st.columns(3)
        k1.metric("PR-AUC (primary)", f"{t['pr_auc']:.3f}")
        k1.caption(f"95% CI {ci['pr_auc'][0]:.3f} to {ci['pr_auc'][1]:.3f} · random ranking = "
                   f"{test_results['test_observed_churn_rate']:.3f}")
        k2.metric("ROC-AUC", f"{t['roc_auc']:.3f}")
        k2.caption(f"95% CI {ci['roc_auc'][0]:.3f} to {ci['roc_auc'][1]:.3f}")
        k3.metric("F1 at the decision threshold", f"{t['f1']:.3f}")
        k3.caption(f"95% CI {ci['f1'][0]:.3f} to {ci['f1'][1]:.3f} · threshold {test_results['threshold_high']:.2f}")
        k4, k5, k6, k7 = st.columns(4)
        k4.metric("Precision", f"{t['precision']:.1%}")
        k4.caption(f"95% CI {ci['precision'][0]:.1%} to {ci['precision'][1]:.1%}")
        k5.metric("Recall", f"{t['recall']:.1%}")
        k5.caption(f"95% CI {ci['recall'][0]:.1%} to {ci['recall'][1]:.1%}")
        if cal:
            k6.metric("Brier score", f"{cal['brier']:.3f}")
            k6.caption("Mean squared error of the probabilities (lower is better)")
            k7.metric("Calibration error (ECE)", f"{cal['ece']:.3f}")
            k7.caption("Average gap between predicted and observed churn rate")
        base = pd.DataFrame(test_results.get("test_baselines", []))
        if not base.empty:
            st.markdown("**Against the baselines** (same test rows)")
            st.dataframe(base.round(3).rename(columns={"model": "Model", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC"}),
                         width="stretch", hide_index=True)
    if config.CV_RESULTS_PATH.exists():
        cv = pd.read_csv(config.CV_RESULTS_PATH)
        cols = ["variant", "pr_auc_mean", "pr_auc_std", "roc_auc_mean", "precision_mean", "recall_mean", "f1_mean"]
        show = cv[cols].round(3)
        show.columns = ["Model | imbalance strategy", "PR-AUC (mean)", "PR-AUC (SD)", "ROC-AUC",
                        "Precision @ default", "Recall @ default", "F1 @ default"]
        st.markdown(f"**Cross-validation comparison** (training split, 5 folds, "
                    f"{len(cv) - 2} tuned variants + 2 baselines)")
        st.dataframe(show, width="stretch", hide_index=True,
                     column_config={c: st.column_config.NumberColumn(c, format="%.3f") for c in show.columns[1:]})
    for fig, caption in [("cv_pr_auc_comparison.png", "PR-AUC of every tuned variant (cross-validation)"),
                         ("test_pr_curve.png", "Precision-recall curve on the test split"),
                         ("test_confusion_matrix.png", "Confusion matrix at the decision threshold"),
                         ("test_calibration.png", "Calibration on the test split"),
                         ("shap_importance.png", "What the model relies on most (SHAP)")]:
        path = config.FIGURES_DIR / fig
        if path.exists():
            st.image(str(path), caption=caption)
