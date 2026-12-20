"""
KDD stage 5 (Interpretation): SHAP explanations for the final model.

SHAP (Lundberg & Lee, 2017) splits one prediction into additive contributions,
one per input feature: base value + sum(contributions) = model output.
A positive contribution pushes the customer towards churn, a negative one away.

The model sees one-hot columns (e.g. three Contract columns) plus two engineered
columns (Add-on Count, New Customer). Because SHAP values add up, we sum the columns
that came from the same attribute to report one contribution per attribute, and the
engineered columns are counted in the group they are computed from (Services, Tenure).

Some attributes are strongly related: the services a customer has set the monthly
bill, and Total Charges is roughly tenure x monthly bill. (Monthly Charges itself
is left out of the model for this reason: it is almost exactly the sum of the
service prices, R^2 = 0.999 on the training set.) Individual SHAP values of related
attributes can offset each other, so explanations are also summed per attribute
GROUP (config.FEATURE_GROUPS); group_shap() and explain_one(grouped=True) do this.

Background data: SHAP measures each contribution against a reference customer.
Logistic Regression uses the mean of the full encoded training set (exact for a
linear model); tree models use 500 training rows; KNN/SVM use a 20-centre k-means
summary of the background rows (Kernel SHAP is slow).

Important: SHAP explains what the MODEL relies on, not what CAUSES churn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from . import config
from .features import add_domain_features, extract_inference_preprocessor, output_to_input_map
from .metrics import get_score

TREE_MODELS = {"Decision Tree", "Random Forest", "XGBoost"}


class ChurnExplainer:
    """Wraps the right SHAP explainer for whichever model family won."""

    def __init__(self, risk_model, background_X: pd.DataFrame | None = None,
                 n_background: int = 500, background_encoded: np.ndarray | None = None):
        self.risk_model = risk_model
        self.features = list(getattr(risk_model, "features", config.FEATURES))
        pipe = risk_model.pipeline
        self.prep = extract_inference_preprocessor(pipe)
        self.clf = pipe.named_steps["clf"]
        self.encoded_names = list(self.prep.get_feature_names_out())
        self.owner = output_to_input_map(self.prep.encoder)
        # Attributes the classifier sees: the raw inputs plus the engineered columns.
        self.attributes = [str(a) for a in dict.fromkeys(self.owner)]
        is_linear = risk_model.model_name == "Logistic Regression"

        if background_encoded is not None:
            bg_enc = np.asarray(background_encoded, dtype=float)
        elif background_X is not None:
            if is_linear:
                # The linear explainer only needs the mean: use all training rows.
                bg_enc = self.prep.transform(background_X[self.features]).mean(axis=0, keepdims=True)
            else:
                bg = background_X[self.features].sample(
                    min(n_background, len(background_X)), random_state=config.RANDOM_STATE)
                bg_enc = self.prep.transform(bg)
        else:
            raise ValueError("Provide either background_X or background_encoded.")
        # Saved by stage 05 so the demo can explain predictions without the raw dataset.
        self.background_encoded = bg_enc

        if risk_model.model_name in TREE_MODELS:
            # Exact and fast for trees. Output unit: log-odds for XGBoost,
            # probability for scikit-learn trees.
            self.explainer = shap.TreeExplainer(self.clf, data=bg_enc,
                                                feature_perturbation="interventional")
            self.unit = "log-odds" if risk_model.model_name == "XGBoost" else "probability"
        elif is_linear:
            # Exact for linear models: contribution = coefficient x (value - mean).
            self.explainer = shap.LinearExplainer(
                self.clf, shap.maskers.Independent(bg_enc.mean(axis=0, keepdims=True), max_samples=1))
            self.unit = "log-odds"
        else:
            # Model-agnostic fallback (KNN, SVM): Kernel SHAP on a k-means summary.
            summary = shap.kmeans(bg_enc, min(20, len(bg_enc)))
            self.explainer = shap.KernelExplainer(lambda Z: get_score(self.clf, Z), summary)
            self.unit = "probability" if risk_model.is_probability else "SVM margin"

    # ------------------------------------------------------------------
    @staticmethod
    def _positive_class(values):
        """Normalise SHAP outputs across versions/model types to the churn class."""
        if isinstance(values, list):
            return np.asarray(values[1])
        values = np.asarray(values)
        if values.ndim == 3:
            return values[:, :, 1]
        return values

    def base_value(self) -> float:
        ev = self.explainer.expected_value
        ev = np.atleast_1d(np.asarray(ev, dtype=float))
        return float(ev[-1])

    def encoded_shap(self, X: pd.DataFrame) -> np.ndarray:
        """SHAP values per encoded (one-hot) column, shape (n_customers, n_encoded)."""
        X_enc = self.prep.transform(X[self.features])
        if isinstance(self.explainer, shap.KernelExplainer):
            vals = self.explainer.shap_values(X_enc, nsamples=200, silent=True)
        else:
            vals = self.explainer.shap_values(X_enc)
        return self._positive_class(vals)

    def feature_shap(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP values summed back to the model's attributes (16 inputs + 2 engineered)."""
        enc = self.encoded_shap(X)
        out = {f: enc[:, self.owner == f].sum(axis=1) for f in self.attributes}
        return pd.DataFrame(out, index=X.index)

    @staticmethod
    def group_shap_from_features(feat: pd.DataFrame) -> pd.DataFrame:
        """Sum per-attribute SHAP values into the attribute groups (config.FEATURE_GROUPS)."""
        return pd.DataFrame({g: feat[[c for c in cols if c in feat.columns]].sum(axis=1)
                             for g, cols in config.FEATURE_GROUPS.items()}, index=feat.index)

    def group_shap(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP values summed per attribute group, shape (n_customers, n_groups)."""
        return self.group_shap_from_features(self.feature_shap(X))

    def explain_one(self, row: pd.DataFrame, top_k: int = 8, grouped: bool = True) -> pd.DataFrame:
        """
        Top contributions for one customer, largest absolute effect first.

        grouped=True (default) explains per attribute group with a short description of the
        customer's values; grouped=False explains per original attribute.
        """
        if grouped:
            contrib = self.group_shap(row).iloc[0]
            values = [describe_group(g, row.iloc[0]) for g in contrib.index]
        else:
            contrib = self.feature_shap(row).iloc[0]
            full = add_domain_features(row[self.features]).iloc[0]
            values = [full[f] for f in contrib.index]
        table = pd.DataFrame({
            "feature": contrib.index,
            "value": values,
            "contribution": contrib.values,
        })
        table["direction"] = np.select(
            [table["contribution"] > 1e-9, table["contribution"] < -1e-9],
            ["raises risk", "lowers risk"], default="neutral")
        table = table.reindex(table["contribution"].abs().sort_values(ascending=False).index)
        return table.head(top_k).reset_index(drop=True)


def describe_group(group: str, customer: pd.Series) -> str:
    """Short, readable summary of a customer's values for one attribute group."""
    c = customer
    if group == "Contract":
        return str(c["Contract"])
    if group == "Tenure & total charges":
        return f"{int(c['Tenure Months'])} months, ${float(c['Total Charges']):,.0f} total"
    if group == "Services":
        internet = "no internet" if c["Internet Service"] == "No" else f"{c['Internet Service']} internet"
        addons = sum(c[f] == "Yes" for f in ["Online Security", "Online Backup", "Device Protection",
                                             "Tech Support", "Streaming TV", "Streaming Movies"])
        phone = "no phone" if c["Phone Service"] == "No" else (
            "phone, multiple lines" if c["Multiple Lines"] == "Yes" else "phone")
        return f"{internet}, {addons} add-on{'' if addons == 1 else 's'}, {phone}"
    if group == "Payment method":
        return str(c["Payment Method"])
    if group == "Paperless billing":
        return str(c["Paperless Billing"])
    if group == "Partner & dependents":
        return f"partner {str(c['Partner']).lower()}, dependents {str(c['Dependents']).lower()}"
    return ""
