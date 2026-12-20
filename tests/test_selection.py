"""The frozen model-selection rule (src/selection.py) on hand-made score tables."""
import pandas as pd
import pytest

from src.selection import select_from_frozen, select_variant


def _table(rows):
    return pd.DataFrame(rows, columns=["variant", "model", "pr_auc_mean"])


def test_highest_pr_auc_wins_outside_the_margin():
    t = _table([("XGB", "XGBoost", 0.700), ("LR", "Logistic Regression", 0.690)])
    chosen, ranked = select_variant(t, margin=0.005)
    assert chosen["variant"] == "XGB" and ranked.set_index("variant").loc["XGB", "is_top"]


def test_near_tie_goes_to_the_most_interpretable_model():
    t = _table([("XGB", "XGBoost", 0.693), ("LR", "Logistic Regression", 0.689), ("KNN", "KNN", 0.600)])
    chosen, ranked = select_variant(t, margin=0.005)
    assert chosen["variant"] == "LR"
    r = ranked.set_index("variant")
    assert r.loc["XGB", "is_top"] and r.loc["LR", "near_tie"] and not r.loc["KNN", "near_tie"]


def test_within_the_same_model_the_higher_score_wins():
    t = _table([("LR-a", "Logistic Regression", 0.689), ("LR-b", "Logistic Regression", 0.690)])
    assert select_variant(t, margin=0.005)[0]["variant"] == "LR-b"


def test_select_from_frozen_reads_metric_and_margin():
    t = _table([("XGB", "XGBoost", 0.693), ("LR", "Logistic Regression", 0.689)])
    assert select_from_frozen(t, {"primary_metric": "pr_auc", "near_tie_margin": 0.005})[0]["variant"] == "LR"
    assert select_from_frozen(t, {"primary_metric": "pr_auc", "near_tie_margin": 0.001})[0]["variant"] == "XGB"


def test_empty_table_is_an_error():
    with pytest.raises(ValueError):
        select_variant(_table([]))
