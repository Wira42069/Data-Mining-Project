"""Metrics: the F1-optimal threshold, test metrics with bootstrap CIs, calibration and the z-test."""
import math

import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.metrics import (bootstrap_ci, calibration_metrics, f1_optimal_threshold, point_metrics,
                         two_proportion_z_test)

# Six customers ranked from most to least risky; 3 of them churned.
Y = np.array([1, 1, 0, 1, 0, 0])
S = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])


def test_f1_threshold_hand_computed():
    # Flag top 2: P 1, R 2/3, F1 0.8. Top 4: P 3/4, R 1, F1 6/7 = 0.857 (best).
    assert f1_optimal_threshold(Y, S) == pytest.approx(0.6)


def test_f1_threshold_ties_take_the_highest_threshold():
    # F1 = 2 TP / (flagged + churners). Top 1: 2/3. Top 4: 4/6 = 2/3 as well (tie); top 2, 3 lower.
    y = np.array([1, 0, 0, 1])
    s = np.array([0.9, 0.8, 0.7, 0.6])
    assert f1_optimal_threshold(y, s) == pytest.approx(0.9)


def test_f1_threshold_is_the_best_on_random_data():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = y * 0.4 + rng.uniform(0, 1, 300)
    t = f1_optimal_threshold(y, s)
    best = f1_score(y, s >= t)
    for other in np.unique(s):
        assert f1_score(y, s >= other) <= best + 1e-12


def test_point_metrics_hand_computed():
    m = point_metrics(Y, S, 0.6)
    assert m["flagged"] == 4 and m["true_positives"] == 3
    assert m["precision"] == pytest.approx(0.75) and m["recall"] == pytest.approx(1.0)
    assert m["accuracy"] == pytest.approx(5 / 6)


def test_point_metrics_single_class_gives_nan_not_an_error():
    m = point_metrics(np.zeros(5, dtype=int), np.linspace(0, 1, 5), 0.5)
    assert math.isnan(m["roc_auc"]) and m["flagged"] == 3 and m["churners"] == 0


def test_bootstrap_interval_contains_the_point_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    s = y * 0.5 + rng.uniform(0, 1, 400)
    ci = bootstrap_ci(y, s, 0.8, n_boot=200)
    point = point_metrics(y, s, 0.8)
    for k in ("roc_auc", "pr_auc", "recall", "f1"):
        assert ci[k][0] <= point[k] <= ci[k][1]


def test_bootstrap_skips_single_class_draws():
    ci = bootstrap_ci(np.array([1, 0, 0, 0, 0, 0, 0, 0]), np.linspace(1, 0, 8), 0.5, n_boot=100)
    assert all(np.isfinite(v).all() for v in ci.values())


def test_calibration_metrics_perfect_and_overconfident():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)
    good = calibration_metrics(y, p)
    assert good["ece"] < 0.02 and abs(good["slope"] - 1) < 0.1 and abs(good["intercept"]) < 0.1
    logit = np.log(p / (1 - p))
    extreme = 1 / (1 + np.exp(-3 * logit))           # same ranking, too extreme
    bad = calibration_metrics(y, extreme)
    assert bad["slope"] < 0.5 and bad["brier"] > good["brier"]


def test_two_proportion_z_test():
    same = two_proportion_z_test(30, 100, 30, 100)
    assert same["diff"] == 0 and same["p_value"] == pytest.approx(1.0)
    diff = two_proportion_z_test(60, 100, 30, 100)
    assert diff["p_value"] < 0.001
    assert math.isnan(two_proportion_z_test(0, 0, 5, 10)["p_value"])
