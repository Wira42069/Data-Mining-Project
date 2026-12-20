"""
KDD stage 3: Transformation.

Every model pipeline (src/models.py) transforms a customer in two fitted steps:

    features  DomainFeatures: adds two engineered columns computed from the raw inputs
                Add-on Count  how many of the six internet add-ons the customer has
                New Customer  1 if tenure is 6 months or less
              (fixed formulas, nothing is learned, so they cannot leak)
    prep      build_preprocessor(): z-scores the numeric columns and one-hot encodes
              the categorical ones

Both steps sit inside the pipeline, so they are refitted on the training part of each
cross-validation fold and never see validation or test rows. Columns that are not
listed (Monthly Charges, Gender, Senior Citizen: kept in the data, not used by the
model) are dropped by the preprocessor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


class DomainFeatures(BaseEstimator, TransformerMixin):
    """Append the engineered columns (config.ENGINEERED_FEATURES) to a DataFrame."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_domain_features(X)


def add_domain_features(X: pd.DataFrame) -> pd.DataFrame:
    """Copy of X with Add-on Count and New Customer added."""
    out = X.copy()
    out["Add-on Count"] = (out[config.INTERNET_ADDONS] == "Yes").sum(axis=1).astype(float)
    out["New Customer"] = (pd.to_numeric(out["Tenure Months"]) <= config.NEW_CUSTOMER_MONTHS).astype(float)
    return out


def _one_hot() -> OneHotEncoder:
    # drop="if_binary" keeps one column for Yes/No features (e.g. Partner_Yes) and one
    # column per level for multi-level features (e.g. Contract).
    return OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)


def build_preprocessor(categorical: list[str] | None = None,
                       numeric: list[str] | None = None) -> ColumnTransformer:
    """Z-score the numeric columns and one-hot encode the categorical ones (dense float matrix)."""
    categorical = config.CATEGORICAL_FEATURES if categorical is None else list(categorical)
    numeric = config.MODEL_NUMERIC_FEATURES if numeric is None else list(numeric)
    return ColumnTransformer(
        transformers=[("num", StandardScaler(), numeric), ("cat", _one_hot(), categorical)],
        verbose_feature_names_out=False,
    )


def output_feature_names(fitted_preprocessor) -> list[str]:
    """Names of the encoded columns, e.g. 'Contract_Month-to-month'."""
    return list(fitted_preprocessor.get_feature_names_out())


def output_to_input_map(fitted_preprocessor) -> np.ndarray:
    """
    For every encoded column, the attribute it came from (a raw input or an engineered one).

    Used to add up the SHAP values of all one-hot columns of one attribute (for example
    the three Contract columns) into a single value. SHAP values are additive, so this
    sum is exact.
    """
    if isinstance(fitted_preprocessor, InferencePreprocessor):
        fitted_preprocessor = fitted_preprocessor.encoder
    owners: list[str] = []
    for name, transformer, columns in fitted_preprocessor.transformers_:
        if name == "remainder" or (isinstance(transformer, str) and transformer == "drop"):
            continue
        if len(columns) == 0:
            continue
        if isinstance(transformer, OneHotEncoder):
            drops = transformer.drop_idx_
            drops = [None] * len(transformer.categories_) if drops is None else drops
            for feature, cats, drop_idx in zip(transformer.feature_names_in_, transformer.categories_, drops):
                owners.extend([feature] * (len(cats) - (0 if drop_idx is None else 1)))
        else:  # StandardScaler: one output column per input column
            owners.extend(list(columns))
    names = output_feature_names(fitted_preprocessor)
    if len(owners) != len(names):
        raise ValueError(f"Feature mapping is out of sync with the encoder ({len(owners)} vs {len(names)})")
    return np.array(owners)


class InferencePreprocessor:
    """All fitted transformation steps of a pipeline (everything except the classifier).
    The SHAP explainer uses it to get the encoded input of the classifier."""

    def __init__(self, steps: list):
        if not steps:
            raise ValueError("A pipeline needs at least one transformation step")
        self.steps = steps            # fitted transformers, applied in order
        self.encoder = steps[-1]      # the step that produces the encoded columns

    def transform(self, X) -> np.ndarray:
        for step in self.steps:
            X = step.transform(X)
        return np.asarray(X, dtype=float)

    def get_feature_names_out(self):
        return self.encoder.get_feature_names_out()


def extract_inference_preprocessor(fitted_pipeline) -> InferencePreprocessor:
    """Fitted transformation steps of a pipeline, in order, without the classifier."""
    return InferencePreprocessor([step for name, step in fitted_pipeline.steps if name != "clf"])
