"""Pipeline structure, preprocessing column bookkeeping and the SHAP explanations built on it."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import (add_domain_features, build_preprocessor, extract_inference_preprocessor,
                          output_feature_names, output_to_input_map)
from src.models import MODEL_NAMES, STRATEGIES, build_dummy, build_lr_benchmark, build_pipeline, supports
from src.profiles import profiles_frame


def _toy_frame(n=60, seed=0):
    """Random rows with all 19 attributes (values need not be realistic)."""
    rng = np.random.default_rng(seed)
    data = {c: rng.uniform(0, 100, n) for c in config.ALL_NUMERIC_FEATURES}
    data["Total Charges"] = rng.uniform(0, 8000, n)
    for c in config.ALL_CATEGORICAL_FEATURES:
        data[c] = rng.choice(["Yes", "No", "Maybe"] if c == "Contract" else ["Yes", "No"], n)
    y = (rng.uniform(0, 1, n) < 0.3).astype(int)
    y[:3] = 1
    return pd.DataFrame(data)[config.ALL_FEATURES], pd.Series(y)


def test_domain_features_are_computed_per_row():
    X = profiles_frame()
    out = add_domain_features(X)
    # Profile A: 3 months, streaming TV only. Profile B: 60 months, security + backup + tech support.
    assert out["Add-on Count"].tolist() == [1.0, 3.0]
    assert out["New Customer"].tolist() == [1.0, 0.0]
    assert list(X.columns) == config.ALL_FEATURES, "the input frame is not modified"


def test_output_map_covers_every_encoded_column():
    X, _ = _toy_frame()
    prep = build_preprocessor().fit(add_domain_features(X))
    owner = output_to_input_map(prep)
    assert len(owner) == len(output_feature_names(prep)) == prep.transform(add_domain_features(X)).shape[1]
    # The 3 unused attributes are dropped; the 2 engineered ones are added.
    assert set(owner) == set(config.FEATURES + config.ENGINEERED_FEATURES)
    # Binary columns are dropped to one dummy; the three-level column keeps three.
    assert (owner == "Contract").sum() == 3 and (owner == "Partner").sum() == 1


def test_output_map_follows_a_custom_column_list():
    """Stage 06 adds attributes; the map must follow them."""
    numeric = ["Tenure Months", "Monthly Charges"]
    categorical = config.CATEGORICAL_FEATURES + ["Gender"]
    X, _ = _toy_frame()
    prep = build_preprocessor(categorical, numeric).fit(X)
    owner = output_to_input_map(prep)
    assert len(owner) == prep.transform(X).shape[1]
    assert "Total Charges" not in owner and "Gender" in owner and owner[1] == "Monthly Charges"


def test_pipeline_steps_and_scaling():
    X, y = _toy_frame()
    pipe = build_pipeline("Logistic Regression", "none").fit(X, y)
    assert [name for name, _ in pipe.steps] == ["features", "prep", "clf"]
    enc = extract_inference_preprocessor(pipe).transform(X)
    n_num = len(config.MODEL_NUMERIC_FEATURES)
    np.testing.assert_allclose(enc[:, :n_num].std(axis=0), 1, atol=1e-9)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_every_variant_fits_and_scores_the_toy_data(model_name):
    X, y = _toy_frame(n=80)
    for strategy in STRATEGIES:
        if not supports(model_name, strategy):
            continue
        pipe = build_pipeline(model_name, strategy, scale_pos_weight=2.0)
        if model_name == "KNN":
            pipe.set_params(clf__n_neighbors=3)
        pipe.fit(X, y)
        prep = extract_inference_preprocessor(pipe)
        assert prep.transform(X[config.FEATURES]).shape[0] == len(X)


def test_eleven_variants():
    assert sum(supports(m, s) for m in MODEL_NAMES for s in STRATEGIES) == 11


def test_baselines_use_the_same_preprocessing():
    for pipe in (build_dummy(), build_lr_benchmark()):
        assert [name for name, _ in pipe.steps] == ["features", "prep", "clf"]


def _raw_output(explainer, X):
    """The model output SHAP explains: log-odds / margin or probability."""
    enc = explainer.prep.transform(X[explainer.features])
    clf = explainer.clf
    if explainer.unit == "probability":
        return clf.predict_proba(enc)[:, 1]
    if hasattr(clf, "get_booster"):
        return clf.predict(enc, output_margin=True)
    return clf.decision_function(enc)


def test_background_file_matches_the_model(model, explainer):
    bg = explainer.background_encoded
    assert bg.shape[1] == len(explainer.encoded_names)
    assert bg.shape[0] == (1 if model.model_name == "Logistic Regression" else min(500, bg.shape[0]))


def test_shap_values_add_up_to_the_model_score(model, explainer):
    """Additivity: base value + sum of group contributions = the model's raw output."""
    from shap import KernelExplainer
    if isinstance(explainer.explainer, KernelExplainer):
        pytest.skip("Kernel SHAP is an approximation")
    X = profiles_frame()
    groups = explainer.group_shap(X)
    assert list(groups.columns) == list(config.FEATURE_GROUPS)
    np.testing.assert_allclose(explainer.base_value() + groups.sum(axis=1), _raw_output(explainer, X), atol=1e-4)


def test_group_shap_from_features_matches_group_shap(explainer):
    X = profiles_frame()
    np.testing.assert_allclose(explainer.group_shap_from_features(explainer.feature_shap(X)),
                               explainer.group_shap(X))


def test_feature_shap_includes_engineered_columns(explainer):
    feat = explainer.feature_shap(profiles_frame())
    assert set(config.ENGINEERED_FEATURES) <= set(feat.columns)
    table = explainer.explain_one(profiles_frame().iloc[[0]], top_k=20, grouped=False)
    assert set(config.ENGINEERED_FEATURES) <= set(table["feature"])


def test_explain_one_ranks_by_absolute_effect(explainer):
    table = explainer.explain_one(profiles_frame().iloc[[0]], top_k=5)
    assert len(table) == 5
    effects = table["contribution"].abs().to_numpy()
    assert np.all(effects[:-1] >= effects[1:])
    assert set(table["direction"]) <= {"raises risk", "lowers risk", "neutral"}
