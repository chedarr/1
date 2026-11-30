# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.multiscale_tcn_bigru_ae import build_g1
from src.denoising_g1 import build_denoising
from src.threshold import quantile_threshold
import round_g1_common as c


def test_split_boundaries_and_stride():
    import json
    info = json.loads((ROOT / "json" / "split_info.json").read_text(encoding="utf-8"))
    rows = list(info["channels"].values())
    assert len(rows) == 81
    for r in rows:
        assert r["val_start"] == r["n_fit"]
        assert r["test_start"] == r["n_train"]
        assert r["n_fit"] + r["n_val"] == r["n_train"]
        assert r["n_val"] - 64 + 1 > 0
    assert c.TRAIN_STRIDE == 4 and c.EVAL_STRIDE == 1


def test_training_loader_never_reads_test(monkeypatch, tmp_path):
    arr = np.zeros((300, 12), dtype=np.float32)
    class Z:
        def __getitem__(self, key):
            if key == "test":
                raise AssertionError("test array read in training path")
            return arr
        def close(self):
            pass
    monkeypatch.setattr(c.np, "load", lambda *a, **k: Z())
    out = c.prepared_train("X")
    assert out["fit"].shape[1] == 12
    assert "test" not in out


def test_model_shapes_and_fixed_params():
    for f, p32, p64 in ((175, 210783, 536671), (385, 365553, 846001)):
        m32 = build_g1(64, f, latent=16, hidden=32)
        m64 = build_g1(64, f, latent=16, hidden=64)
        assert m32.count_params() == p32
        assert m64.count_params() == p64
        assert m32(np.zeros((2, 64, f), dtype="float32")).shape == (2, 64, f)


def test_denoising_shapes_and_clean_validation():
    m = build_denoising(64, 175, latent=16, hidden=32, sigma=0.05)
    x = np.zeros((2, 64, 175), dtype="float32")
    assert m(x, training=False).shape == (2, 64, 175)
    a = m(x, training=False).numpy()
    b = m(x, training=False).numpy()
    assert np.allclose(a, b)


def test_threshold_uses_validation_only():
    val = np.arange(100, dtype=float)
    test = np.arange(100, dtype=float) * 1000
    t1 = quantile_threshold(val, 0.99)
    test[:] = -999
    t2 = quantile_threshold(val, 0.99)
    assert t1 == t2
    src = (ROOT / "scripts" / "round_g1_common.py").read_text(encoding="utf-8")
    assert "quantile_threshold(val_scores" in src or "quantile_threshold(val" in src


def test_g1_outputs_do_not_use_round_f_paths():
    src = (ROOT / "scripts" / "round_g1_common.py").read_text(encoding="utf-8")
    assert "json/round_f" not in src and "reports/round_f" not in src


def test_feature_norm_stats_transfer_from_validation():
    class ZeroModel:
        def predict(self, x, batch_size=64, verbose=0):
            return np.zeros_like(x)

    rng = np.random.default_rng(42)
    val = rng.normal(size=(100, 12)).astype("float32")
    test = rng.normal(loc=2.0, size=(100, 12)).astype("float32")
    model = ZeroModel()
    vb = c.score_point(model, val, {}, window=32, stride=1)
    tb = c.score_point(model, test, {}, window=32, stride=1,
                       norm_stats=(vb["norm_median"], vb["norm_mad"]))
    assert np.allclose(tb["norm_median"], vb["norm_median"])
    assert np.allclose(tb["norm_mad"], vb["norm_mad"])
    assert len(tb["window_mean"]) == len(tb["starts"]) == 100 - 32 + 1
    # Recomputing on test would give different statistics; the transfer is explicit.
    tb2 = c.score_point(model, test, {}, window=32, stride=1)
    assert not np.allclose(tb2["norm_median"], vb["norm_median"])


def test_baseline_pca_uses_test_windows():
    rng = np.random.default_rng(42)
    fit = rng.normal(size=(300, 12)).astype("float32")
    val = rng.normal(size=(100, 12)).astype("float32")
    test = rng.normal(size=(120, 12)).astype("float32")
    center, mad = c._stats(fit)
    data = {"fit": fit, "val": val, "center": center, "mad": mad}
    a = c.baseline_point_scores(data, test)["pca"]["test"]
    test2 = test.copy()
    test2[60:] += 5.0
    b = c.baseline_point_scores(data, test2)["pca"]["test"]
    assert len(a) == len(test) and len(b) == len(test2)
    assert not np.allclose(a, b)
    assert np.isfinite(b).all()
