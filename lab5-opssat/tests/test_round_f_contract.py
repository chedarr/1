# -*- coding: utf-8 -*-
"""Contract tests for the strict-unsupervised Round F protocol.

These tests do not train models and do not read test labels. They lock the
fixed configuration, provenance claims, calibration units and score formulas.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from round_f_common import (  # noqa: E402
    EPS, WINDOW_K, make_mask, paired_delta_rel, point_from_windows,
    topk_per_timestep, window_to_point_rule,
)
from src.model_round_f import build_architecture  # noqa: E402

F = ROOT / "json" / "round_f"


def load(name: str) -> dict:
    return json.loads((F / name).read_text(encoding="utf-8"))


def test_no_test_labels_in_training():
    training_sources = [
        (ROOT / "scripts" / "round_f_common.py").read_text(encoding="utf-8"),
        (ROOT / "scripts" / "run_round_f_window.py").read_text(encoding="utf-8"),
        (ROOT / "scripts" / "run_round_f_masked.py").read_text(encoding="utf-8"),
    ]
    for source in training_sources:
        assert "point_labels" not in source
        assert "label_row" not in source
        assert "y_test" not in source


def test_normalization_train_only():
    cfg = load("normalization_config.json")
    text = json.dumps(cfg, ensure_ascii=False).lower()
    assert "train_fit" in text or "fit" in text
    assert cfg.get("scaler_fit_on") in {"train_fit", "fit"} or cfg.get("fit_on") == "train_fit"


def test_validation_provenance_recorded_and_claim_consistent():
    prov = load("validation_provenance.json")
    assert prov["source_split"] == "train"
    assert prov["labels_accessed"] is False
    assert "normality_guaranteed" in prov
    if not prov["normality_guaranteed"]:
        assert prov.get("limitation")
        assert "эмпирическ" in json.dumps(prov, ensure_ascii=False).lower()


def test_train_provenance_recorded_and_claim_consistent():
    prov = load("train_provenance.json")
    assert prov["source_split"] == "train"
    assert prov["labels_accessed"] is False
    assert "normality_guaranteed" in prov
    if not prov["normality_guaranteed"]:
        assert prov.get("limitation")


def test_threshold_calibrated_on_validation():
    source = (ROOT / "scripts" / "round_f_common.py").read_text(encoding="utf-8")
    assert "quantile_threshold(vals, 0.99)" in source
    assert "val_bundle" in source
    assert "quantile_threshold(y" not in source


def test_threshold_normality_claim_matches_provenance():
    prov = load("validation_provenance.json")
    cfg = load("normalization_config.json")
    if prov["normality_guaranteed"] is False:
        assert cfg.get("threshold_claim") in {None, "empirical_validation_quantile",
                                              "эмпирический validation-квантиль"}


def test_calibration_unit_matches_scoring():
    source = (ROOT / "scripts" / "round_f_common.py").read_text(encoding="utf-8")
    assert '"calibration_unit": "window"' in source
    assert '"calibration_unit": "point"' in source
    assert 'out["per_timestep_top5"]' in source


def test_per_timestep_score_is_not_window_mean():
    err = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 100.0],
                    [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    out = topk_per_timestep(err[None, ...], k=5)[0]
    assert np.allclose(out, [22.8, 2.0])
    assert not np.allclose(out, err.mean())


def test_topk_is_per_timestep_not_per_window():
    err = np.arange(18, dtype=float).reshape(1, 3, 6)
    out = topk_per_timestep(err, k=5)[0]
    expected = [np.sort(row)[-5:].mean() for row in err[0]]
    assert np.allclose(out, expected)
    assert len(set(np.round(out, 6))) == 3


def test_epsilon_for_normalization():
    assert EPS == 1e-6


def test_feature_normalization_formula_fixed():
    source = (ROOT / "scripts" / "round_f_common.py").read_text(encoding="utf-8")
    assert 'err / data["sigma2"]' in source
    assert 'err / data["mad2"]' in source
    assert "np.maximum(scale ** 2, EPS)" in source


def test_baseline_same_protocol():
    source = (ROOT / "scripts" / "final_evaluate_round_f.py").read_text(encoding="utf-8")
    assert "quantile_threshold" in source
    assert "point_from_windows" in source


def test_no_baseline_in_ae_pipeline():
    source = (ROOT / "scripts" / "round_f_common.py").read_text(encoding="utf-8")
    assert "robust_z" not in source
    assert "PCA" not in source


def test_masked_ae_full_reconstruction():
    source = (ROOT / "scripts" / "round_f_common.py").read_text(encoding="utf-8")
    assert "val_pred = model.predict(x_val" in source
    assert "val_mse = float(np.mean((val_pred - x_val) ** 2))" in source
    assert "val_full_mse" in source


def test_masked_ae_early_stopping_full_reconstruction():
    source = (ROOT / "scripts" / "round_f_common.py").read_text(encoding="utf-8")
    assert "val_mse < best" in source
    assert "x_val" in source
    assert "masked_train_loss" in source


def test_mask_generation_reproducible():
    shape = (2, 8, 3)
    a = make_mask(shape, "random", 0.2, np.random.default_rng(42))
    b = make_mask(shape, "random", 0.2, np.random.default_rng(42))
    c = make_mask(shape, "random", 0.2, np.random.default_rng(43))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    d = make_mask(shape, "interval", 0.2, np.random.default_rng(42))
    assert d.sum() > 0


def test_masked_vs_plain_delta_paired_by_seed():
    masked = np.array([1.1, 2.2, 3.3])
    plain = np.array([1.0, 2.0, 3.0])
    delta = paired_delta_rel(masked, plain)
    assert np.allclose(delta, [0.1, 0.1, 0.1])
    assert np.isnan(paired_delta_rel(np.array([0.0]), np.array([0.0]))[0])


def test_primary_is_mean_fixed():
    cfg = load("primary_selection.json")
    assert cfg["primary"] == "mean"
    assert "per_timestep_top5" in cfg["sensitivity"]


def test_no_anomaly_labels_in_scoring_selection():
    cfg = load("primary_selection.json")
    assert cfg.get("labels_accessed") is False
    assert cfg["primary"] == "mean"


def test_no_test_driven_decisions():
    plan = load("final_test_evaluation_plan.json")
    assert plan["test_previously_accessed"] is True
    assert plan["strict_pristine_test"] is False
    assert "does not tune on test" in plan["limitation"]


def test_two_thresholds_separate():
    source = (ROOT / "scripts" / "round_f_common.py").read_text(encoding="utf-8")
    assert "threshold" in source and "sensitivity" in source
    assert "for q in (0.95, 0.97, 0.99)" in source


def test_window_to_point_transfer_fixed():
    rule = window_to_point_rule().lower()
    assert "or" in rule and "any covering window" in rule
    bundle = {"mean": np.array([0.0, 10.0]), "starts": np.array([0, 2]), "window": 2}
    pred = point_from_windows(bundle, 5.0, 4)
    assert pred.tolist() == [False, False, True, True]


def test_bootstrap_paired():
    source = (ROOT / "scripts" / "bootstrap_round_e.py").read_text(encoding="utf-8")
    assert "indices = rng.integers" in source
    assert "ae_event[i]" in source and "be[i]" in source


def test_bootstrap_aggregation_matches_round_ae():
    source = (ROOT / "scripts" / "bootstrap_round_e.py").read_text(encoding="utf-8")
    assert "2 * tp + fp + fn" in source
    assert "beta2 = 0.25" in source


def test_window_architecture_matches_T():
    for window in (32, 64, 128):
        for kind in ("a1_lstm", "a2_conv1d", "a3_tcn", "a4_hybrid"):
            model = build_architecture(kind, window, 5, 16)
            assert model.input_shape == (None, window, 5)
            assert model.output_shape == (None, window, 5)


def test_fixed_config_before_test():
    cfg = load("fixed_config.json")
    assert cfg["architecture"] == "a4_hybrid"
    assert cfg["latent"] == 16
    assert cfg["window"] == 64
    assert cfg["loss"] == "mse"
    assert cfg["scoring"] == "mean"
    assert cfg["seeds"] == [42, 123, 456]


def test_seeds_three_models_bootstrap_42():
    cfg = load("config_round_f.json")
    assert cfg["seeds"] == [42, 123, 456]
    assert cfg["bootstrap_seed"] == 42


def test_windows_do_not_cross_train_fit_validation_boundary():
    leakage = load("leakage_check.json")
    assert leakage["passed"] is True
    assert leakage.get("n_channels") == 81


def test_primary_comparison_fixed_before_test():
    primary = load("primary_comparison.json")
    assert primary["architecture"] == "a4_hybrid"
    assert primary["latent"] == 16
    assert primary["window"] == 64
    assert primary["loss"] == "mse"
    assert primary["scoring"] == "mean"
    assert primary["main_metric"] == "event_f05"
    assert primary["secondary_metric"] == "point_f1"
    assert primary["fixed_before_test"] is True


def test_topk_values_fixed():
    cfg = load("primary_selection.json")
    assert cfg["topk_window_level"] == [3, 5, 10]
    assert cfg["topk_per_timestep"] == 5
    assert WINDOW_K == 5
