# -*- coding: utf-8 -*-
"""Phase 1b contract tests for Round F-final.

These tests use synthetic data only. They do not read the cached test array,
test scores or test labels, and they do not train models.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JSON_DIR = ROOT / "json" / "round_f_final"


def load(name: str) -> dict:
    return json.loads((JSON_DIR / name).read_text(encoding="utf-8"))


def test_scaler_fit_ignores_nan():
    from src.round_f_final_data import fit_scaler_masked

    values = np.arange(20, dtype=np.float64).reshape(10, 2)
    values[0, 0] = np.nan
    scaler = fit_scaler_masked(values)
    assert int(scaler["n_seen"][0]) == 9
    assert abs(float(scaler["center"][0]) - float(np.nanmean(values[:, 0]))) < 1e-12
    assert abs(float(scaler["scale"][0]) - float(np.nanstd(values[:, 0]))) < 1e-6


def test_nan_policy_fixed_h():
    manifest = load("feature_manifest.json")
    assert manifest["points_imputed_per_feature"] == {
        "orig": 0,
        "diff1": 1,
        "diff2": 2,
        "rolling_median_10": 9,
        "rolling_MAD_10": 9,
        "rolling_var_10": 9,
        "deviation_from_mean_10": 9,
    }
    assert manifest["input_dimension_unchanged"] == {"smap": 175, "msl": 385}
    assert manifest["is_imputed_in_input"] is False
    assert manifest["test_data_read_before_lock"] is False
    assert manifest["test_features_computed_before_lock"] is False
    assert manifest["candidate_feature_layout_matches_a4"] is True


def test_event_matching_max_cardinality_not_any_overlap():
    from src.round_f_final_eval import match_events_one_to_one

    result = match_events_one_to_one([(0, 2), (2, 4)], [(1, 1)])
    assert result["matched_pred"] == 1
    assert result["matched_true"] == 1
    assert result["n_pred"] == 2
    assert result["n_true"] == 1


def test_event_f0_5_definition_fixed_h():
    from src.round_f_final_eval import event_metrics_one_to_one

    labels = np.zeros(20, dtype=bool)
    labels[1:4] = True
    labels[10:13] = True
    prediction = np.zeros(20, dtype=bool)
    prediction[0:2] = True
    prediction[3:5] = True
    prediction[10:12] = True
    result = event_metrics_one_to_one(labels, prediction)
    assert result["gap"] == 0
    assert result["matching"] == "one_to_one_maximum_cardinality_then_maximum_weight"
    assert result["n_true"] == 2
    assert result["n_pred"] == 3
    assert result["matched_pred"] == 2
    assert result["matched_true"] == 2
    assert abs(result["precision"] - 2 / 3) < 1e-12
    assert abs(result["recall"] - 1.0) < 1e-12
    assert abs(result["fbeta"] - (1.25 * 2) / (1.25 * 2 + 1)) < 1e-12
    assert 0.0 <= result["fbeta"] <= 1.0


def test_point_zero_division_is_explicit_zero():
    from src.round_f_final_eval import point_metrics_micro

    result = point_metrics_micro(np.zeros(4, dtype=bool), np.zeros(4, dtype=bool))
    assert result == {"tp": 0, "fp": 0, "fn": 0, "f1": 0.0}
    policy = load("metrics_zero_division_policy.json")
    assert policy["zero_division"] == 0
    assert policy["library_default_forbidden"] is True


def test_threshold_linear_quantile():
    from src.round_f_final_eval import quantile_threshold

    values = np.arange(100, dtype=np.float64)
    assert abs(quantile_threshold(values) - float(np.quantile(values, 0.99,
                                                             method="linear"))) < 1e-12


def test_bootstrap_is_paired_and_deterministic():
    from src.round_f_final_eval import paired_stratified_bootstrap

    def row(event, point):
        return {"event_counts": list(event), "point_counts": list(point)}

    candidate = {
        "S1": row([8, 10, 8, 10], [80, 20, 20]),
        "S2": row([7, 10, 7, 10], [70, 30, 30]),
        "S3": row([6, 10, 6, 10], [60, 40, 40]),
        "S4": row([9, 10, 9, 10], [90, 10, 10]),
        "M1": row([5, 10, 5, 10], [50, 50, 50]),
        "M2": row([4, 10, 4, 10], [40, 60, 60]),
    }
    reference = {
        "S1": row([6, 10, 6, 10], [60, 40, 40]),
        "S2": row([6, 10, 6, 10], [60, 40, 40]),
        "S3": row([5, 10, 5, 10], [50, 50, 50]),
        "S4": row([7, 10, 7, 10], [70, 30, 30]),
        "M1": row([4, 10, 4, 10], [40, 60, 60]),
        "M2": row([4, 10, 4, 10], [40, 60, 60]),
    }
    first = paired_stratified_bootstrap(
        candidate, reference, ["S1", "S2", "S3", "S4"], ["M1", "M2"],
        n_resamples=200, seed=42)
    second = paired_stratified_bootstrap(
        candidate, reference, ["S1", "S2", "S3", "S4"], ["M1", "M2"],
        n_resamples=200, seed=42)
    assert first["paired"] is True
    assert first["stratified"] is True
    assert first["all"]["n_channels"] == 6
    assert first["all"]["event_f0_5_ci"] == second["all"]["event_f0_5_ci"]
    assert first["all"]["point_f1_ci"] == second["all"]["point_f1_ci"]
    assert first["all"]["observed_delta_event_f0_5"] > 0


def test_models_are_reconstruction_only_and_shaped():
    from src.round_f_final_models import build_fa, build_fd, mad_l1_loss

    fa = build_fa(64, 175)
    fd = build_fd(64, 175)
    assert int(fa.count_params()) == 183167
    assert tuple(fa.output_shape) == (None, 64, 175)
    assert tuple(fd.output_shape) == (None, 64, 175)
    fa.compile(optimizer="adam", loss="mse")
    fd.compile(optimizer="adam", loss="mse")
    assert fa.output_shape == fa.input_shape
    assert fd.output_shape == fd.input_shape
    assert callable(mad_l1_loss(np.ones(175)))


def test_phase1b_verdict_and_artifacts():
    verdict = load("primary_comparison_validity.json")
    assert verdict["primary_comparison_valid"] is True
    assert verdict["blocking_issues"] == []
    assert verdict["checks"]["test_data_access_before_lock"] is False
    assert verdict["checks"]["evaluator_definition_matches_spec"] is True
    assert (JSON_DIR / "architecture_manifest.json").exists()
    assert (JSON_DIR / "parameter_counts.json").exists()
    params = load("parameter_counts.json")
    assert params["models"]["F-A_F175"]["parameters"] == 183167
    assert params["models"]["F-A_F385"]["parameters"] == 264017
    assert params["models"]["F-D_F175"]["parameters"] == 215295
