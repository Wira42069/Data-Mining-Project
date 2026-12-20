"""
The deployable model object used by the report, the SHAP stage and the Streamlit demo.

ChurnRiskModel bundles:
  * pipeline     - the selected pipeline fitted on the training split (60%)
  * calibrator   - a one-feature logistic regression (Platt scaling) that turns the
                   pipeline's raw score into a probability. It is fitted on the
                   VALIDATION split (20%), which the pipeline never saw. Class weights
                   and SVM margins are not probabilities; this step maps them to
                   realistic churn rates.
  * thresholds   - 'high' is the F1-optimal probability on the validation split (the
                   model's churn / no-churn decision); 'medium' is the average churn
                   rate. Both are fixed before the test set is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import config
from .metrics import get_score

_EPS = 1e-6


def _to_logit_space(raw: np.ndarray, is_probability: bool) -> np.ndarray:
    """Probabilities are mapped to log-odds before Platt scaling; SVM margins are used as is."""
    raw = np.asarray(raw, dtype=float)
    if is_probability:
        p = np.clip(raw, _EPS, 1 - _EPS)
        return np.log(p / (1 - p))
    return raw


def fit_calibrator(oof_raw: np.ndarray, y: np.ndarray, is_probability: bool) -> LogisticRegression:
    """
    Platt scaling fitted on held-out (validation) scores.

    The slope must be positive: a higher raw score has to mean a higher churn
    probability, otherwise the calibrator would reverse the ranking.
    """
    z = _to_logit_space(oof_raw, is_probability).reshape(-1, 1)
    cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(z, y)
    if cal.coef_[0, 0] <= 0:
        raise ValueError(f"Calibrator slope is {cal.coef_[0, 0]:.3f}; raw scores do not rank churners higher")
    return cal


@dataclass
class ChurnRiskModel:
    name: str                       # e.g. "XGBoost | Class weights"
    model_name: str                 # e.g. "XGBoost"
    strategy: str                   # none / class_weight
    pipeline: object                # fitted scikit-learn Pipeline
    calibrator: LogisticRegression  # fitted Platt scaler
    is_probability: bool            # True if the pipeline has predict_proba
    threshold_high: float           # calibrated probability for "High risk" (F1-optimal on validation)
    threshold_medium: float         # calibrated probability for "Medium risk" (average churn rate)
    params: dict = field(default_factory=dict)
    feature_options: dict = field(default_factory=dict)  # categories / ranges for the demo form
    features: list = field(default_factory=lambda: list(config.FEATURES))  # columns the model uses

    @property
    def calibrator_params(self) -> dict:
        """Platt scaling as p = 1 / (1 + exp(-(slope * z + intercept)))."""
        return {"slope": float(self.calibrator.coef_[0, 0]),
                "intercept": float(self.calibrator.intercept_[0])}

    # -- scoring -----------------------------------------------------------
    def raw_score(self, X: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.features if c not in X.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        return get_score(self.pipeline, X[self.features])

    def calibrate_raw(self, raw: np.ndarray) -> np.ndarray:
        """Map raw pipeline scores to calibrated probabilities."""
        z = _to_logit_space(raw, self.is_probability).reshape(-1, 1)
        return self.calibrator.predict_proba(z)[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated churn probability for each customer."""
        return self.calibrate_raw(self.raw_score(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """1 = predicted churner (probability at or above the decision threshold)."""
        return (self.predict_proba(X) >= self.threshold_high).astype(int)

    def risk_label(self, p: float) -> str:
        if p >= self.threshold_high:
            return "High"
        if p >= self.threshold_medium:
            return "Medium"
        return "Low"
