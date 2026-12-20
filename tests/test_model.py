"""The saved final model behaves as documented in the report."""
import json

import numpy as np
import pytest

from src import config
from src.final_model import fit_calibrator
from src.models import MODEL_NAMES
from src.profiles import profiles_frame


def test_model_metadata(model):
    assert model.model_name in MODEL_NAMES
    assert model.features == config.FEATURES
    assert 0 < model.threshold_medium < model.threshold_high < 1
    assert model.calibrator_params["slope"] > 0


def test_probabilities_are_valid_and_ignore_extra_columns(model, sample_customers):
    p = model.predict_proba(sample_customers)              # 19 attributes + a reference column
    assert p.shape == (len(sample_customers),)
    assert np.all((p >= 0) & (p <= 1))
    np.testing.assert_allclose(p, model.predict_proba(sample_customers[config.FEATURES]))


def test_demographics_do_not_change_the_score(model):
    X = profiles_frame()
    flipped = X.assign(Gender=X["Gender"].map({"Female": "Male", "Male": "Female"}), **{"Senior Citizen": "Yes"})
    np.testing.assert_allclose(model.predict_proba(X), model.predict_proba(flipped))


def test_missing_model_column_is_a_clear_error(model):
    with pytest.raises(ValueError, match="Missing columns"):
        model.predict_proba(profiles_frame().drop(columns=["Contract"]))


def test_example_profiles_land_in_the_expected_risk_bands(model):
    p = model.predict_proba(profiles_frame())
    labels = [model.risk_label(x) for x in p]
    assert labels == ["High", "Low"], f"probabilities {p}"


def test_risk_label_boundaries(model):
    assert model.risk_label(model.threshold_high) == "High"
    assert model.risk_label(np.nextafter(model.threshold_high, 0)) == "Medium"
    assert model.risk_label(model.threshold_medium) == "Medium"
    assert model.risk_label(0.0) == "Low"


def test_calibrator_rejects_a_reversed_ranking():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    good = fit_calibrator(y * 2 + rng.normal(0, 1, 500), y, is_probability=False)
    assert good.coef_[0, 0] > 0
    with pytest.raises(ValueError, match="slope"):
        fit_calibrator(-(y * 2) + rng.normal(0, 1, 500), y, is_probability=False)


def test_saved_test_results_match_the_model(model):
    if not config.TEST_RESULTS_PATH.exists():
        pytest.skip("reports/test_results.json missing; run stage 04")
    results = json.loads(config.TEST_RESULTS_PATH.read_text(encoding="utf-8"))
    assert results["selected_variant"] == model.name
    assert results["n_features"] == len(config.FEATURES)
    assert results["threshold_high"] == pytest.approx(model.threshold_high)
    sizes = results["split_sizes"]
    assert sizes["train"] + sizes["validation"] + sizes["test"] == 7043
