"""Synthetic end-to-end smoke test: data -> pipeline -> calibration -> threshold -> explanation.

Runs without the real dataset, so it also works on a fresh checkout."""
import numpy as np
import pandas as pd

from src import config
from src.explain import ChurnExplainer
from src.final_model import ChurnRiskModel, fit_calibrator
from src.metrics import f1_optimal_threshold, get_score
from src.models import build_pipeline


def _synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.5, 0.25, 0.25])
    tenure = rng.integers(0, 73, n)
    rows = {"Tenure Months": tenure, "Contract": contract}
    for c in config.ALL_CATEGORICAL_FEATURES:
        if c not in rows:
            rows[c] = rng.choice(["Yes", "No"], n)
    rows["Monthly Charges"] = rng.uniform(20, 110, n)
    rows["Total Charges"] = tenure * rows["Monthly Charges"]
    logit = -1 + 1.5 * (contract == "Month-to-month") - 0.04 * tenure
    y = (rng.uniform(0, 1, n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame(rows)[config.ALL_FEATURES], pd.Series(y)


def test_pipeline_end_to_end_on_synthetic_data():
    """Fit on a training part, calibrate and pick the threshold on a validation part."""
    X, y = _synthetic()
    tr, va = X.index[:400], X.index[400:]
    pipe = build_pipeline("Logistic Regression", "class_weight").set_params(clf__C=1.0)
    pipe.fit(X.loc[tr, config.FEATURES], y[tr])
    raw_val = get_score(pipe, X.loc[va, config.FEATURES])
    calibrator = fit_calibrator(raw_val, y[va].values, is_probability=True)
    model = ChurnRiskModel(name="Logistic Regression | Class weights", model_name="Logistic Regression",
                           strategy="class_weight", pipeline=pipe, calibrator=calibrator, is_probability=True,
                           threshold_high=np.nan, threshold_medium=float(y[tr].mean()))
    cal = model.calibrate_raw(raw_val)
    model.threshold_high = f1_optimal_threshold(y[va].values, cal)
    assert 0 < model.threshold_high < 1
    # Class weights inflate the raw probabilities; calibration brings them back to the churn rate.
    assert abs(cal.mean() - y[va].mean()) < 0.02 < abs(raw_val.mean() - y[va].mean())
    explainer = ChurnExplainer(model, X.loc[tr])
    table = explainer.explain_one(X.iloc[[0]], top_k=3)
    assert len(table) == 3
    # The strongest true signal (contract / tenure) dominates the global importance.
    groups = explainer.group_shap(X).abs().mean().sort_values(ascending=False)
    assert groups.index[0] in ("Contract", "Tenure & total charges")
