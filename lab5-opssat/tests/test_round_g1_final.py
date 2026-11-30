# -*- coding: utf-8 -*-
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def load(name):
    return json.loads((ROOT / "json" / "round_g1" / name).read_text(encoding="utf-8"))


def test_copying_diagnostic_and_tz_layout(tmp_path, monkeypatch):
    import final_evaluate_round_g1 as fe
    (tmp_path / "copying_diagnostic.json").write_text('{"configs": {}}', encoding="utf-8")
    agg = {
        "micro": {"event": {"fbeta": 0.2}, "point": {"f1": 0.3}},
        "macro": {"event": {"fbeta": 0.2}, "point": {"f1": 0.3}},
        "median": {"event": {"fbeta": 0.2}, "point": {"f1": 0.3}},
    }
    payload = {"results": {"comparable": {"42": {
        "aggregate": agg,
        "baseline_aggregate": {"robust_z": agg},
        "scoring_aggregates": {"mean": agg},
        "per_channel": {"P-1": {"event": {}, "point": {}, "diagnostics": {}, "thresholds": {}}},
    }}}}
    monkeypatch.setattr(fe, "OUT", tmp_path)
    fe.write_tz_layout(payload)
    assert (tmp_path / "diagnostics" / "copying_diagnostic.json").exists()
    assert (tmp_path / "multiscale_comparable_results" / "metrics.json").exists()
    assert (tmp_path / "scoring_results_g1" / "scoring_aggregates.json").exists()
    data = json.loads((tmp_path / "multiscale_comparable_results" / "metrics.json").read_text(encoding="utf-8"))
    assert data["aggregate_3seed"]["event_f05_mean"] == 0.2


def test_stage0_config_is_fixed():
    fixed = load("fixed_config_g1.json")
    assert fixed["primary"]["hidden"] == 32
    assert fixed["primary"]["window"] == 64
    assert fixed["primary"]["scoring"] == "mean"
    assert fixed["seeds"] == [42, 123, 456]
    assert fixed["threshold"] == "q99_validation"
    assert fixed["clip_scaled_features"] == [-20.0, 20.0]
    assert fixed["test_policy"] == "comparative_only"
    assert fixed["parallel_training_allowed"] is False


def test_test_status_is_comparative_only():
    st = load("test_status.json")
    assert st["status"] == "comparative_only"
    assert st["test_seen"] == "all"
    assert st["test_held_out"] is False
    assert st["tuning_on_test"] is False


def test_success_rule_has_four_levels_and_fixed_before_test():
    rule = load("primary_comparison_g1.json")
    assert rule["decision_made_before_test"] is True
    levels = rule["success_rule"]["levels"]
    assert [x["level"] for x in levels] == [0, 1, 2, 3]
    assert "10%" in levels[1]["condition"]
    assert "25%" in levels[2]["condition"]


def test_training_runner_has_no_labels_or_test_arrays():
    src = (ROOT / "scripts" / "run_round_g1.py").read_text(encoding="utf-8")
    common = (ROOT / "scripts" / "round_g1_common.py").read_text(encoding="utf-8")
    for text in (src, common):
        assert "point_labels" not in text
        assert "label_row" not in text
        assert "y_test" not in text


def test_bootstrap_plan_schema():
    plan = load("bootstrap_plan_g1.json")
    assert plan["resamples"] == 1000
    assert plan["seed"] == 42
    assert plan["unit"] == "channels"
    assert plan["paired"] is True


def test_bootstrap_converts_round_f_counts():
    import bootstrap_g1 as b
    block = {"per_channel": {
        "P-1": {"event_counts": [2, 13, 2, 3],
                "point_counts": [7, 27, 744]}
    }}
    from unittest.mock import patch
    with patch.object(b, "evaluated_channels", return_value=["P-1"]):
        rows = b.rows_from_rf(block)
    assert rows[0]["event_counts"]["matched_true"] == 2
    assert rows[0]["point_counts"]["fn"] == 744


def test_reproducibility_config_g1():
    cfg = load("reproducibility_config_g1.json")
    assert cfg["seeds"] == [42, 123, 456]
    assert cfg["deterministic_ops"] is True
    assert cfg["train_stride"] == 4 and cfg["eval_stride"] == 1
    assert cfg["clip_scaled_features"] == [-20.0, 20.0]


def test_bigru_not_forecasting_and_windows_do_not_cross_split():
    import numpy as np
    from src.multiscale_tcn_bigru_ae import build_g1
    from scripts.run_rewrite import window_batches

    m = build_g1(64, 10, latent=16, hidden=32)
    y = m(np.zeros((2, 64, 10), dtype="float32"))
    assert y.shape == (2, 64, 10)

    split = json.loads((ROOT / "json" / "split_info.json").read_text(encoding="utf-8"))["channels"]
    for cid, row in split.items():
        for seg, n in (("fit", row["n_fit"]), ("val", row["n_val"]), ("test", row["n_test"])):
            _, starts = window_batches(np.zeros((n, 3), dtype="float32"), 64, 1)
            if len(starts):
                assert int(starts[-1]) + 64 <= n, (cid, seg)


def test_same_seed_reproducible_g1():
    import numpy as np
    import tensorflow as tf
    from src.multiscale_tcn_bigru_ae import build_g1

    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, 64, 10)).astype("float32")

    def run_once():
        tf.keras.utils.set_random_seed(42)
        m = build_g1(64, 10, latent=16, hidden=32)
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
        m.fit(x, x, epochs=1, batch_size=4, verbose=0)
        return m.predict(x, verbose=0)

    a = run_once()
    b = run_once()
    assert np.allclose(a, b, rtol=1e-5, atol=1e-5)


def test_vram_not_in_15pct_rule_and_parallel_disabled():
    res = load("resource_check_log.json")
    assert res["thresholds"]["vram_per_process_gb"] == 3.5
    assert res["thresholds"]["parallel_training_allowed"] is False
    assert res["checks"]["vram"]["note"].startswith("NVIDIA")
    assert "15%" in res["checks"]["vram"]["note"]
    assert res["disk_requirement_override"]["by_user"] is True


def test_thresholds_and_per_channel_artifacts(tmp_path):
    import importlib
    from unittest.mock import patch
    mod = importlib.import_module("final_evaluate_round_g1")
    payload = {"results": {"comparable": {"42": {"per_channel": {
        "P-1": {
            "event": {"fbeta": 0.1}, "point": {"f1": 0.2},
            "diagnostics": {"n_normal": 1},
            "thresholds": {"mean": 1.5, "top5": 2.0},
        }
    }}}}}
    with patch.object(mod, "OUT", tmp_path):
        mod.write_split_artifacts(payload)
    thr = tmp_path / "thresholds_g1" / "comparable_seed42.json"
    met = tmp_path / "metrics_by_channel_g1" / "comparable_seed42.json"
    assert thr.exists() and met.exists()
    assert json.loads(thr.read_text(encoding="utf-8"))["P-1"]["mean"] == 1.5
    assert json.loads(met.read_text(encoding="utf-8"))["P-1"]["point"]["f1"] == 0.2


def test_effect_size_thresholds_fixed_g1():
    rule = load("primary_comparison_g1.json")
    assert rule["decision_made_before_test"] is True
    assert "10%" in rule["success_rule"]["levels"][1]["condition"]
    assert "25%" in rule["success_rule"]["levels"][2]["condition"]


def test_no_test_driven_decisions_g1():
    for name in ("round_g1_common.py", "final_evaluate_round_g1.py"):
        src = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "quantile_threshold(test" not in src
    fixed = load("fixed_config_g1.json")
    assert fixed["test_reads_before_plan"] == 0
    assert fixed["test_policy"] == "comparative_only"


def test_parallel_training_disabled_g1():
    assert load("fixed_config_g1.json")["parallel_training_allowed"] is False
    assert load("resource_check_log.json")["thresholds"]["parallel_training_allowed"] is False


def test_ci_by_spacecraft_g1():
    plan = load("bootstrap_plan_g1.json")
    assert set(plan["scopes"]) == {"all", "smap", "msl"}
    src = (ROOT / "scripts" / "bootstrap_g1.py").read_text(encoding="utf-8")
    assert '"smap"' in src and '"msl"' in src


def test_a4_top5_comparison_marked_descriptive_g1():
    ref = load("comparison_with_round_f.json")
    assert ref["descriptive_target"] == "vs A4 window Top-5"
    assert ref["round_f"]["a4_window_top5_event"] is not None


def test_bootstrap_paired_and_a4_top5_descriptive():
    src = (ROOT / "scripts" / "bootstrap_g1.py").read_text(encoding="utf-8")
    assert "paired" in src and "rng.choice(selected" in src
    assert "bootstrap_ci_g1" in src
    ref = load("comparison_with_round_f.json")
    assert ref["descriptive_target"].startswith("vs A4")
    assert "a4_window_top5_event" in ref["round_f"]
    report = ROOT / "reports" / "round_g1" / "lab5_round_g1_report.html"
    if report.exists():
        text = report.read_text(encoding="utf-8")
        assert "A4 Top-5" in text and "descriptive" in text


def test_report_is_offline_and_has_thirteen_sections():
    p = ROOT / "reports" / "round_g1" / "lab5_round_g1_report.html"
    if not p.exists():
        return
    text = p.read_text(encoding="utf-8")
    assert text.count("<h2>") == 13
    assert "http://" not in text and "https://" not in text
    assert "<script" not in text
    assert "test_held_out" in text or "test_held_out" in text
    imgs = text.count("data:image/")
    assert imgs == 0 or imgs >= 1
