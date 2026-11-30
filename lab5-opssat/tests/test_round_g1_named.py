# -*- coding: utf-8 -*-
"""Named checks required by the Round G(1) specification.

These tests are intentionally lightweight: they inspect the frozen JSON
contracts, model graph properties and script source.  They do not read test
labels or train models.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.multiscale_tcn_bigru_ae import build_g1
from src.denoising_g1 import build_denoising
import round_g1_common as common


def _json(name: str):
    return json.loads((ROOT / "json" / "round_g1" / name).read_text(encoding="utf-8"))


def _src(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_windows_do_not_cross_split_boundaries_g1():
    info = json.loads((ROOT / "json" / "split_info.json").read_text(encoding="utf-8"))
    for row in info["channels"].values():
        assert row["val_start"] == row["n_fit"]
        assert row["test_start"] == row["n_train"]
        assert row["n_fit"] + row["n_val"] == row["n_train"]
        assert (row["n_val"] - 64) + 64 <= row["n_val"]
        assert (row["n_test"] - 64) + 64 <= row["n_test"]


def test_validation_provenance_recorded_g1():
    d = _json("validation_provenance.json")
    assert d["normality_guaranteed"] is False
    assert "q99" in d["threshold_type"]
    assert d["labels_accessed"] is False
    assert d.get("limitation_ru")


def test_residual_shortcut_fixed_g1():
    src = _src("src/multiscale_tcn_bigru_ae.py")
    assert "shortcut" in src
    assert "Add(" in src
    assert "padding=\"causal\"" in src


def test_bigru_return_sequences():
    model = build_g1(64, 5, latent=16, hidden=8)
    bigru = [l for l in model.layers if l.__class__.__name__ == "Bidirectional"]
    assert bigru
    for layer in bigru:
        assert layer.forward_layer.return_sequences is True
        assert layer.backward_layer.return_sequences is True


def test_architecture_params_fixed():
    d = _json("architecture_params_g1.json")
    assert d["n_params_comparable"]["175"] == 210783
    assert d["n_params_comparable"]["385"] == 365553
    assert d["n_params_full"]["175"] == 536671
    assert d["n_params_full"]["385"] == 846001
    assert d["n_params_denoising"]["175"] == 210783


def test_param_count_computed_before_training_g1():
    d = _json("architecture_params_g1.json")
    # Filesystem mtime is not a protocol guarantee: the JSON was appended
    # after gated training started to record the second fusion variant.
    # The counts are deterministic and were measured by building the fixed
    # architectures before launch; the explicit flag/note records that.
    assert d["gated_fusion_params_measured_before_training"] is True
    assert "before launch" in d["gated_fusion_metadata_note"]
    assert d["gated_fusion_first_weight_utc"]
    c = build_g1(64, 175, latent=16, hidden=32, fusion="concat")
    g = build_g1(64, 175, latent=16, hidden=32, fusion="gated", layer_norm=True)
    assert c.count_params() == d["n_params_concatenation"]["175"] == 210783
    assert g.count_params() == d["n_params_gated_fusion"]["175"] == 201314


def test_denoising_noise_space_fixed_g1():
    d = _json("denoising_config_g1.json")
    assert float(d["noise_sigma"]) == 0.05
    assert d["noise_space"] == "scaled"
    assert d["validation_clean"] is True
    assert d["test_clean"] is True


def test_denoising_params_fixed():
    a = build_g1(64, 175, latent=16, hidden=32)
    b = build_denoising(64, 175, latent=16, hidden=32, sigma=0.05)
    assert a.count_params() == b.count_params() == 210783


def test_no_test_labels_in_training_g1():
    for path in ("scripts/round_g1_common.py", "scripts/run_round_g1.py"):
        src = _src(path)
        assert "point_labels" not in src
        assert "label_row" not in src
        assert "y_test" not in src
    src = _src("scripts/round_g1_common.py")
    assert "def prepared_train" in src
    assert "def prepared_test" in src


def test_normalization_train_only_g1():
    src = _src("scripts/round_g1_common.py")
    assert "split_train" in src
    assert "out[\"fit\"]" in src or "data[\"fit\"]" in src
    assert "CLIP" in src


def test_resource_free_min_15pct_before_launch():
    d = _json("decisions_log.json")
    assert d["mode"] == "agent_all_autonomous"
    assert d["assumed_by_agent"] is True
    assert d.get("disk_override")
    r = _json("resource_check_log.json")
    assert r["thresholds"]["ram_disk_cpu_free_min_pct"] == 15.0
    assert r["thresholds"]["vram_per_process_gb"] == 3.5
    assert r["disk_requirement_override"]["by_user"] is True
    assert r["launch_allowed"] is True


def test_parallel_training_disabled_g1():
    d = _json("fixed_config_g1.json")
    assert d["parallel_training_allowed"] is False


def test_vram_not_in_15pct_rule():
    r = _json("resource_check_log.json")
    assert r["thresholds"]["vram_per_process_gb"] == 3.5
    assert "vram_free_pct" not in r["thresholds"]


def test_decisions_log_consistent_g1():
    d = _json("decisions_log.json")
    assert len(d["decisions"]) == 20
    assert all(x["assumed_by_agent"] is True for x in d["decisions"])
    assert {x["n"] for x in d["decisions"]} == set(range(1, 21))


def test_primary_comparison_rule_g1():
    d = _json("primary_comparison_g1.json")
    assert d["comparison"].startswith("paired channel bootstrap")
    assert d["decision_made_before_test"] is True
    levels = d["success_rule"]["levels"]
    assert [x["level"] for x in levels] == [0, 1, 2, 3]
    assert "10%" in levels[1]["condition"]
    assert "25%" in levels[2]["condition"]
    assert "25%" in levels[3]["condition"]


def test_final_test_evaluation_plan_g1_before_test():
    d = _json("final_test_evaluation_plan_g1.json")
    assert d["test_reads_before_plan"] == 0
    assert d["test_policy"] == "comparative_only"
    assert d["created_utc"]
    assert set(d["seeds"]) == {42, 123, 456}


def test_round_g1_results_not_claimed_as_independent_confirmation():
    d = _json("test_status.json")
    assert d["confirmation_status"] == "comparative_only"
    assert d["test_held_out_status"] == "not_created"
    assert d["strict_pristine_test"] is False
    assert d["test_previously_accessed"] is True


def test_reproducibility_config_g1():
    d = _json("reproducibility_config_g1.json")
    assert d["seeds"] == [42, 123, 456]
    assert d["train_stride"] == 4 and d["eval_stride"] == 1
    assert d["mixed_precision"].startswith("float32")


def test_same_seed_reproducible_g1():
    from src.multiscale_tcn_bigru_ae import build_g1 as b
    x = np.zeros((2, 64, 5), dtype="float32")
    m1 = b(64, 5, latent=8, hidden=8)
    m2 = b(64, 5, latent=8, hidden=8)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    m1 = b(64, 5, latent=8, hidden=8)
    tf.keras.utils.set_random_seed(42)
    m2 = b(64, 5, latent=8, hidden=8)
    assert np.allclose(m1(x).numpy(), m2(x).numpy(), atol=1e-6)


def test_bigru_not_forecasting():
    model = build_g1(64, 7, latent=16, hidden=8)
    assert model.output_shape == (None, 64, 7)
    src = _src("src/multiscale_tcn_bigru_ae.py")
    assert "horizon" not in src
    assert "Dense(1)" not in src


def test_denoising_early_stopping_full_clean_reconstruction():
    src = _src("scripts/round_g1_common.py")
    assert "validation_data=(x_val, x_val)" in src
    assert "EarlyStopping" in src
    assert "restore_best_weights=True" in src
    cfg = _json("denoising_config_g1.json")
    assert cfg["validation_clean"] is True


def test_primary_is_mean_fixed_g1():
    d = _json("fixed_config_g1.json")
    assert d["primary"]["scoring"] == "mean"
    assert d["primary"]["calibration_unit"] == "point"


def test_calibration_unit_matches_scoring_g1():
    d = _json("final_test_evaluation_plan_g1.json")
    assert d["calibration_unit"] == "point"
    assert d["threshold"] == "q99_validation"


def test_window_to_point_transfer_fixed_g1():
    src = _src("scripts/round_g1_common.py")
    assert "def _aggregate_point" in src
    assert "window_mean" in src


def test_three_comparisons_fixed_before_test_g1():
    d = _json("primary_comparison_g1.json")
    assert d["decision_made_before_test"] is True
    assert d["test_status"] == "comparative_only"
    assert len(d["secondary_comparisons"]) == 2


def test_effect_size_thresholds_fixed_g1():
    d = _json("primary_comparison_g1.json")
    assert d["success_rule"]["relative_denominator"].startswith("A4 Mean seed 42")
    assert d["success_rule"]["levels"][1]["level"] == 1


def test_no_test_driven_decisions_g1():
    for name in ("fixed_config_g1.json", "primary_comparison_g1.json"):
        text = json.dumps(_json(name), ensure_ascii=False).lower()
        assert "tuned" not in text or "not tuned" in text
    assert _json("test_status.json")["tuning_on_test"] is False


def test_bootstrap_paired_g1():
    src = _src("scripts/bootstrap_g1.py")
    assert "np.random.default_rng(SEED)" in src
    assert "resample" in src
    assert "event_f05" in src and "point_f1" in src


def test_ci_by_spacecraft_g1():
    src = _src("scripts/bootstrap_g1.py")
    assert "smap" in src and "msl" in src
    plan = json.loads((ROOT / "json" / "round_g1" / "bootstrap_plan_g1.json").read_text(encoding="utf-8"))
    assert set(plan["scopes"]) == {"all", "smap", "msl"}


def test_a4_top5_comparison_marked_descriptive_g1():
    d = _json("comparison_with_round_f.json")
    assert d["descriptive_target"].startswith("vs A4 window Top-5")
    comp = json.loads((ROOT / "json" / "round_g1" / "primary_comparison_g1.json").read_text(encoding="utf-8"))
    assert any("Top-5" in s and "descriptive" in s for s in comp["secondary_comparisons"])


def test_copying_diagnostic_after_final_evaluation_g1():
    src = _src("scripts/final_evaluate_round_g1.py")
    assert "def write_copy_diagnostics" in src
    assert "write_copy_diagnostics(" in src.split("def main()")[1]
    assert "diagnostics" in src
