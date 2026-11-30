#!/usr/bin/env python
"""Stage F - Nested Feature Screening v1.0 (OPSSAT-AD, AE-Optimization-v3).

Feature screening for the fixed AE on the existing nested split.
No Outer Evaluation, no holdout, no baseline mixing, no historical changes.

Stages:
    prepare    - snapshot inputs/SHA, verify population + nested split, build
                 feature registry, 64 configurations, raw feature matrix,
                 inner-fold input audit.
    screen     - 64 configs x 12 inner folds x seed 42 (resumable).
    finalists  - aggregate, rank, Pareto shortlist, seeds 123/456.
    report     - aggregation artifacts, selection, MD/HTML + 4 PNGs, audit.

Usage:
    python scripts/stage_f_feature_screening.py --stage prepare
    python scripts/stage_f_feature_screening.py --stage screen
    ...
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "PYTHONHASHSEED"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
JSON_V3 = PROJECT_ROOT / "json" / "opssat_ad_ae_optimization_v3"
REP_V3 = PROJECT_ROOT / "reports" / "opssat_ad_ae_optimization_v3"
OUT_J = JSON_V3 / "stage_f_feature_screening"
OUT_R = REP_V3 / "stage_f_feature_screening"
RUNS_DIR = OUT_J / "runs"
CKPT_DIR = OUT_J / "checkpoints"
CACHE_DIR = OUT_J / "_cache"

DATASET_CSV = PROJECT_ROOT / "data" / "raw" / "dataset.csv"
SEGMENTS_CSV = PROJECT_ROOT / "data" / "raw" / "segments.csv"

SPLIT_PATH = JSON_V3 / "nested_split_manifest.json"
CATALOG_PATH = JSON_V3 / "feature_catalog.json"
DATA_MANIFEST_PATH = JSON_V3 / "data_manifest.json"
EXPERIMENT_MANIFEST_PATH = JSON_V3 / "experiment_manifest.json"
SPLIT_SUMMARY_PATH = JSON_V3 / "nested_split_summary.json"
OVERLAP_AUDIT_PATH = JSON_V3 / "channel_temporal_overlap_audit.json"

STAGE = "Stage-F-Nested-Feature-Screening-v1.0"
COMPARABLE_TO_LAB5 = False

GROUP_ORDER = ["F1", "F2", "F3", "F4", "F5", "F6"]
F0_ORDER = [
    "mean", "var", "std", "len", "duration", "len_weighted", "gaps_squared",
    "n_peaks", "smooth10_n_peaks", "smooth20_n_peaks", "var_div_duration",
    "var_div_len", "diff_peaks", "diff2_peaks", "diff_var", "diff2_var",
    "kurtosis", "skew",
]

MODEL_CONFIG = {
    "architecture": "Input(d)->Dense(20,ReLU)->Dense(12,ReLU)->Dense(20,ReLU)->Dense(d,Linear)",
    "hidden": [20, 12, 20],
    "loss": "mse",
    "optimizer": "adam",
    "lr": 0.001,
    "batch_size": 64,
    "max_epochs": 200,
    "patience": 20,
    "restore_best": True,
    "device": "cpu",
    "deterministic": True,
    "threads": 1,
    "early_stopping_source": "normal inner-validation reconstruction MSE",
}

SEED_MAIN = 42
SEED_EXTRA = [123, 456]
F2_BETA = 2.0
EPS = 1e-12
CONST_STD_TOL = 1e-12


# --------------------------------------------------------------------------
# generic helpers
# --------------------------------------------------------------------------
def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical_sha(obj) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def ids_sha(ids) -> str:
    return sha256_bytes("\n".join(str(int(i)) for i in sorted(int(x) for x in ids)).encode("utf-8"))


def write_json(path: Path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(txt, encoding="utf-8")
    return sha256_bytes(txt.encode("utf-8"))


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def jnum(x):
    """JSON-safe float (no NaN/Inf)."""
    if x is None:
        return None
    if isinstance(x, (np.floating, float)):
        x = float(x)
        if math.isnan(x) or math.isinf(x):
            return None
    return x


# --------------------------------------------------------------------------
# feature definitions (F1..F6).  F0 comes from dataset.csv verbatim.
# --------------------------------------------------------------------------
FEATURE_DEFS = {
    # F1 distribution
    "q05": "5th percentile of segment values (numpy linear interpolation)",
    "q10": "10th percentile (linear)",
    "q25": "25th percentile (linear)",
    "q50": "50th percentile / median (linear)",
    "q75": "75th percentile (linear)",
    "q90": "90th percentile (linear)",
    "q95": "95th percentile (linear)",
    "iqr": "q75 - q25",
    "robust_range": "q95 - q05",
    "mad": "median(|x - median(x)|)",
    "trimmed_mean": "mean of values inside [q10, q90]",
    # F2 temporal dynamics
    "mean_diff": "mean(first difference)",
    "median_diff": "median(first difference)",
    "std_diff": "population std (ddof=0) of first difference",
    "mean_abs_diff": "mean(|first difference|)",
    "max_abs_jump": "max(|first difference|)",
    "second_diff_mean": "mean(second difference)",
    "second_diff_std": "population std (ddof=0) of second difference",
    "pos_neg_jump_ratio": "(n_positive_steps + 1) / (n_negative_steps + 1)",
    "slope": "least-squares slope of x vs normalized time index in [0,1]",
    "slope_change": "slope(second half) - slope(first half), normalized time index",
    # F3 local variability
    "rolling_var_mean": "mean of trailing-window (w=min(10,n)) population variance",
    "rolling_var_max": "max of trailing-window population variance",
    "rolling_mad_mean": "mean of trailing-window median absolute deviation",
    "local_mean_dev_max": "max over trailing windows of |window_mean - segment_mean|",
    "local_volatility": "mean(|rolling_std - mean(rolling_std)|)",
    "change_point_count": "count of |diff| > 3 * std(diff)",
    "change_point_magnitude": "mean(|diff|) over those change points (0 if none)",
    # F4 frequency
    "dominant_freq": "frequency of largest non-DC FFT bin (Hann window, Hz)",
    "spectral_entropy": "Shannon entropy of normalized non-DC power spectrum / log(n_bins)",
    "spectral_energy": "sum(non-DC power) / n",
    "low_high_energy_ratio": "energy(f < 0.1*Nyquist) / energy(f >= 0.1*Nyquist)",
    "spectral_centroid": "power-weighted mean frequency of non-DC bins (Hz)",
    "availability_flag": "1.0 if n >= 16 samples else 0.0 (spectral features NaN below 16)",
    # F5 distribution tails
    "kurtosis": "Fisher kurtosis, biased (scipy.stats.kurtosis fisher=True bias=True)",
    "skew": "biased skewness (scipy.stats.skew bias=True)",
    "tail_ratio": "|q95| / (|q05| + 1e-12)",
    "extreme_quantile_deviation": "max(|q99-q50|, |q01-q50|) / (iqr + 1e-12)",
    "upper_lower_tail_asymmetry": "((q95-q50) - (q50-q05)) / (iqr + 1e-12)",
    "outlier_fraction": "fraction of values outside [q25-1.5*iqr, q75+1.5*iqr]",
    # F6 shape / structure
    "local_extrema_count": "count of sign changes in consecutive non-zero first differences",
    "peak_density": "local_extrema_count / n",
    "peak_amplitude_dispersion": "population std of local-maximum amplitudes (0 if < 2 maxima)",
    "peak_interval_mean": "mean index distance between local maxima (0 if < 2 maxima)",
    "peak_interval_std": "population std of local-maximum index distances (0 if < 2 maxima)",
    "zero_crossing_rate": "fraction of steps crossing median(x)",
    "monotonic_run_max": "longest run of same-sign non-zero differences / n",
}

SPECTRAL_MIN_LEN = 16


def _slope(y: np.ndarray) -> float:
    n = len(y)
    if n < 2:
        return 0.0
    t = np.arange(n, dtype=np.float64) / (n - 1)
    t -= t.mean()
    yc = y - y.mean()
    den = float(np.dot(t, t))
    if den <= 0:
        return 0.0
    return float(np.dot(t, yc) / den)


def _spectral(x: np.ndarray, sampling: float) -> dict:
    n = len(x)
    keys = ["dominant_freq", "spectral_entropy", "spectral_energy",
            "low_high_energy_ratio", "spectral_centroid"]
    if n < SPECTRAL_MIN_LEN:
        out = {k: float("nan") for k in keys}
        out["availability_flag"] = 0.0
        return out
    xc = x - x.mean()
    w = np.hanning(n)
    spec = np.fft.rfft(xc * w)
    power = np.abs(spec) ** 2
    freqs = np.fft.rfftfreq(n, d=float(sampling))
    p = power[1:]
    f = freqs[1:]
    total = float(p.sum())
    if total <= 0 or len(p) == 0:
        out = {k: float("nan") for k in keys}
        out["availability_flag"] = 1.0
        return out
    prob = p / total
    nz = prob > 0
    entropy = float(-np.sum(prob[nz] * np.log(prob[nz])) / math.log(len(p))) if len(p) > 1 else 0.0
    nyq = float(freqs[-1])
    lo = f < 0.1 * nyq
    lo_e = float(p[lo].sum())
    hi_e = float(p[~lo].sum())
    out = {
        "dominant_freq": float(f[int(np.argmax(p))]),
        "spectral_entropy": entropy,
        "spectral_energy": total / n,
        "low_high_energy_ratio": lo_e / (hi_e + EPS),
        "spectral_centroid": float(np.sum(f * prob)),
        "availability_flag": 1.0,
    }
    return out


def compute_group_features(x: np.ndarray, sampling: float) -> dict:
    """All F1..F6 features for one segment (no cross-segment statistics)."""
    from scipy import stats as sstats

    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    out = {}

    q = np.quantile(x, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    q01, q05, q10, q25, q50, q75, q90, q95, q99 = (float(v) for v in q)
    iqr = q75 - q25
    med = q50
    # F1
    out.update({
        "q05": q05, "q10": q10, "q25": q25, "q50": q50, "q75": q75,
        "q90": q90, "q95": q95, "iqr": iqr, "robust_range": q95 - q05,
        "mad": float(np.median(np.abs(x - med))),
    })
    inside = x[(x >= q10) & (x <= q90)]
    out["trimmed_mean"] = float(inside.mean()) if inside.size else med

    # F2
    d = np.diff(x)
    d2 = np.diff(x, 2)
    if d.size:
        out.update({
            "mean_diff": float(d.mean()),
            "median_diff": float(np.median(d)),
            "std_diff": float(d.std(ddof=0)),
            "mean_abs_diff": float(np.abs(d).mean()),
            "max_abs_jump": float(np.abs(d).max()),
            "pos_neg_jump_ratio": float((np.sum(d > 0) + 1) / (np.sum(d < 0) + 1)),
        })
    else:
        out.update({"mean_diff": 0.0, "median_diff": 0.0, "std_diff": 0.0,
                    "mean_abs_diff": 0.0, "max_abs_jump": 0.0,
                    "pos_neg_jump_ratio": 1.0})
    if d2.size:
        out["second_diff_mean"] = float(d2.mean())
        out["second_diff_std"] = float(d2.std(ddof=0))
    else:
        out["second_diff_mean"] = 0.0
        out["second_diff_std"] = 0.0
    out["slope"] = _slope(x)
    h = n // 2
    if h >= 2:
        out["slope_change"] = _slope(x[h:]) - _slope(x[:h])
    else:
        out["slope_change"] = 0.0

    # F3
    w = int(min(10, n))
    if n >= 2 and w >= 2:
        W = np.lib.stride_tricks.sliding_window_view(x, w)
        rv = W.var(axis=1, ddof=0)
        med_w = np.median(W, axis=1)
        mad_w = np.median(np.abs(W - med_w[:, None]), axis=1)
        rstd = np.sqrt(rv)
        out.update({
            "rolling_var_mean": float(rv.mean()),
            "rolling_var_max": float(rv.max()),
            "rolling_mad_mean": float(mad_w.mean()),
            "local_mean_dev_max": float(np.max(np.abs(W.mean(axis=1) - x.mean()))),
            "local_volatility": float(np.mean(np.abs(rstd - rstd.mean()))),
        })
    else:
        out.update({"rolling_var_mean": 0.0, "rolling_var_max": 0.0,
                    "rolling_mad_mean": 0.0, "local_mean_dev_max": 0.0,
                    "local_volatility": 0.0})
    if d.size:
        sd = float(d.std(ddof=0))
        if sd > 0:
            mask = np.abs(d) > 3.0 * sd
        else:
            mask = np.zeros_like(d, dtype=bool)
        out["change_point_count"] = float(mask.sum())
        out["change_point_magnitude"] = float(np.abs(d[mask]).mean()) if mask.any() else 0.0
    else:
        out["change_point_count"] = 0.0
        out["change_point_magnitude"] = 0.0

    # F4
    out.update(_spectral(x, sampling))

    # F5
    out.update({
        "kurtosis": float(sstats.kurtosis(x, fisher=True, bias=True)),
        "skew": float(sstats.skew(x, bias=True)),
        "tail_ratio": float(abs(q95) / (abs(q05) + EPS)),
        "extreme_quantile_deviation": float(max(abs(q99 - q50), abs(q01 - q50)) / (iqr + EPS)),
        "upper_lower_tail_asymmetry": float(((q95 - q50) - (q50 - q05)) / (iqr + EPS)),
        "outlier_fraction": float(np.mean((x < q25 - 1.5 * iqr) | (x > q75 + 1.5 * iqr))),
    })

    # F6
    if d.size:
        sign = np.sign(d)
        nz = sign[sign != 0]
        extrema = int(np.sum(nz[1:] != nz[:-1])) if nz.size > 1 else 0
        maxima = np.where((d[:-1] > 0) & (d[1:] < 0))[0] + 1
        if maxima.size >= 2:
            amps = x[maxima]
            intervals = np.diff(maxima).astype(np.float64)
            out["peak_amplitude_dispersion"] = float(amps.std(ddof=0))
            out["peak_interval_mean"] = float(intervals.mean())
            out["peak_interval_std"] = float(intervals.std(ddof=0))
        else:
            out["peak_amplitude_dispersion"] = 0.0
            out["peak_interval_mean"] = 0.0
            out["peak_interval_std"] = 0.0
        out["local_extrema_count"] = float(extrema)
        out["peak_density"] = float(extrema / n)
        above = x > med
        out["zero_crossing_rate"] = float(np.mean(above[1:] != above[:-1])) if n > 1 else 0.0
        # longest same-sign non-zero run
        best = 0
        run = 0
        prev = 0
        for s in sign:
            if s == 0:
                run = 0
                prev = 0
                continue
            if s == prev:
                run += 1
            else:
                run = 1
                prev = s
            if run > best:
                best = run
        out["monotonic_run_max"] = float(best / n)
    else:
        out.update({"peak_amplitude_dispersion": 0.0, "peak_interval_mean": 0.0,
                    "peak_interval_std": 0.0, "local_extrema_count": 0.0,
                    "peak_density": 0.0, "zero_crossing_rate": 0.0,
                    "monotonic_run_max": 0.0})
    return out


# --------------------------------------------------------------------------
# registry + configurations
# --------------------------------------------------------------------------
def build_registry(catalog: dict) -> dict:
    orig = catalog["original_features"]
    if list(orig) != F0_ORDER:
        raise SystemExit("STOP: feature_catalog original_features != spec F0 order")
    groups = catalog["groups"]
    if groups["F0"]["features"] != "original_features":
        raise SystemExit("STOP: F0 group is not original_features")

    features = []
    for name in F0_ORDER:
        features.append({
            "column": f"F0.{name}",
            "group": "F0",
            "name": name,
            "definition": "original OPSSAT-AD dataset.csv feature (verbatim)",
            "source": "dataset.csv",
            "availability": "always",
            "dtype": "float64",
            "duplicate_semantics": None,
        })
    group_feature_lists = {"F0": F0_ORDER}
    for g in GROUP_ORDER:
        fl = list(groups[g]["features"])
        group_feature_lists[g] = fl
        for name in fl:
            if name not in FEATURE_DEFS:
                raise SystemExit(f"STOP: catalog feature {g}.{name} has no Stage F definition")
            dup = f"F0.{name}" if name in F0_ORDER else None
            features.append({
                "column": f"{g}.{name}",
                "group": g,
                "name": name,
                "definition": FEATURE_DEFS[name],
                "source": "segments.csv (per-segment, no cross-segment statistics)",
                "availability": groups[g]["availability"],
                "dtype": "float64",
                "duplicate_semantics": dup,
            })
    if len(features) != len({f["column"] for f in features}):
        raise SystemExit("STOP: duplicate feature column in registry")

    return {
        "artifact": "stage_f_feature_registry_snapshot",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "source_catalog": {
            "path": "json/opssat_ad_ae_optimization_v3/feature_catalog.json",
            "sha256": sha256_file(CATALOG_PATH),
        },
        "f0_order": F0_ORDER,
        "f0_count": len(F0_ORDER),
        "groups": {
            g: {
                "name": groups[g]["name"],
                "availability": groups[g]["availability"],
                "features": group_feature_lists[g],
                "count": len(group_feature_lists[g]),
            }
            for g in ["F0"] + GROUP_ORDER
        },
        "features": features,
        "feature_count_raw": len(features),
        "group_order": GROUP_ORDER,
        "notes": [
            "F0 values are taken verbatim from dataset.csv (original 18 features, fixed order).",
            "F1-F6 values are computed per segment from segments.csv; no dataset-level statistics are used.",
            "F5.kurtosis and F5.skew duplicate F0.kurtosis and F0.skew semantically (same biased scipy formula). "
            "They are kept as separate columns because the spec forbids pre-exclusion; duplication is disclosed here.",
            "No descriptive distribution statistics are stored in this registry (avoids any pre-split global statistics).",
        ],
        "duplicates": [f["column"] for f in features if f["duplicate_semantics"]],
    }


def build_configurations(registry: dict) -> dict:
    feat_by_group = {g: [f["column"] for f in registry["features"] if f["group"] == g]
                     for g in ["F0"] + GROUP_ORDER}
    configs = []
    for mask in range(64):
        groups = ["F0"] + [g for i, g in enumerate(GROUP_ORDER) if mask & (1 << i)]
        feats = []
        for g in groups:
            feats.extend(feat_by_group[g])
        cid = f"CFG{mask:02d}"
        payload = {"config_id": cid, "groups": groups, "features": feats}
        configs.append({
            "config_id": cid,
            "bitmask": mask,
            "subset": [g for i, g in enumerate(GROUP_ORDER) if mask & (1 << i)],
            "groups": groups,
            "label": "+".join(groups),
            "n_features": len(feats),
            "n_extra_features": len(feats) - len(F0_ORDER),
            "features": feats,
            "sha256": canonical_sha(payload),
        })
    if len(configs) != 64 or len({c["sha256"] for c in configs}) != 64:
        raise SystemExit("STOP: configuration set is not 64 unique configs")
    return {
        "artifact": "stage_f_feature_configurations",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "registry_sha256": canonical_sha(registry),
        "id_scheme": "CFG{bitmask:02d}; bit i (0..5) enables GROUP_ORDER[i] = F1..F6; bit 0 = F1",
        "group_order": GROUP_ORDER,
        "n_configs": 64,
        "n_expected_runs_seed42": 64 * 12,
        "configs": configs,
        "rules": {
            "no_pre_exclusion": True,
            "all_64_subsets_present": True,
            "immutable_ids": True,
            "feature_order": "F0 fixed order, then F1..F6 group order, catalog order inside group",
        },
    }


# --------------------------------------------------------------------------
# split loading / population verification
# --------------------------------------------------------------------------
def load_split():
    split = load_json(SPLIT_PATH)
    folds = []
    for o in split["outer_folds"]:
        for i in o["inner_folds"]:
            folds.append({
                "fold_id": i["fold_id"],
                "outer_fold": o["fold_id"],
                "outer_index": o["index"],
                "inner_index": i["index"],
                "train_ids": [int(x) for x in i["train"]["segment_ids"]],
                "val_ids": [int(x) for x in i["validation"]["segment_ids"]],
                "train_meta": i["train"],
                "val_meta": i["validation"],
                "outer_train_ids": [int(x) for x in o["train"]["segment_ids"]],
                "outer_val_ids": [int(x) for x in o["validation"]["segment_ids"]],
            })
    folds.sort(key=lambda f: (f["outer_index"], f["inner_index"]))
    return split, folds


def verify_population(split, folds, dataset: pd.DataFrame) -> dict:
    checks = {}
    pop_ids = sorted({int(s) for o in split["outer_folds"] for s in o["validation"]["segment_ids"]})
    pop = dataset[dataset.segment.isin(pop_ids)]
    checks["population_union_from_outer_validation"] = len(pop_ids)
    checks["population_union_is_1389"] = len(pop_ids) == 1389
    checks["population_rows_found_in_dataset"] = len(pop) == 1389
    checks["normal_1254"] = int((pop.anomaly == 0).sum()) == 1254
    checks["anomalous_135"] = int((pop.anomaly == 1).sum()) == 135
    checks["channels_8"] = pop.channel.nunique() == 8
    checks["no_cadc0884"] = "CADC0884" not in set(pop.channel)
    checks["all_segment_ids_unique"] = dataset.segment.is_unique
    # outer folds partition the population
    val_counts = {}
    for o in split["outer_folds"]:
        for s in o["validation"]["segment_ids"]:
            val_counts[int(s)] = val_counts.get(int(s), 0) + 1
    checks["outer_validation_partition_exact"] = (
        len(val_counts) == 1389 and set(val_counts.values()) == {1}
    )
    # inner folds
    checks["n_inner_folds_12"] = len(folds) == 12
    checks["n_outer_folds_4"] = len(split["outer_folds"]) == 4
    ok_disjoint = True
    ok_subset = True
    ok_counts = True
    ok_sha = True
    fold_rows = []
    for f in folds:
        tr, va = set(f["train_ids"]), set(f["val_ids"])
        if tr & va:
            ok_disjoint = False
        # inner validation must be inside the outer TRAIN part and never in outer validation
        if not va <= set(f["outer_train_ids"]):
            ok_subset = False
        if va & set(f["outer_val_ids"]):
            ok_subset = False
        sub_tr = dataset[dataset.segment.isin(tr)]
        sub_va = dataset[dataset.segment.isin(va)]
        exp_tr_n = f["train_meta"]["normal"]
        exp_va_n = f["validation_meta"]["normal"] if "validation_meta" in f else f["val_meta"]["normal"]
        if (int((sub_tr.anomaly == 0).sum()) != exp_tr_n or
                int((sub_va.anomaly == 0).sum()) != exp_va_n or
                int(sub_tr.anomaly.sum()) != f["train_meta"]["anomalous"] or
                int(sub_va.anomaly.sum()) != f["val_meta"]["anomalous"]):
            ok_counts = False
        if ids_sha(f["train_ids"]) != f["train_meta"]["ids_sha256"]:
            ok_sha = False
        if ids_sha(f["val_ids"]) != f["val_meta"]["ids_sha256"]:
            ok_sha = False
        fold_rows.append({
            "fold_id": f["fold_id"],
            "outer_fold": f["outer_fold"],
            "train_total": len(tr),
            "train_normal": exp_tr_n,
            "train_anomalous": f["train_meta"]["anomalous"],
            "val_total": len(va),
            "val_normal": exp_va_n,
            "val_anomalous": f["val_meta"]["anomalous"],
            "train_ids_sha256": ids_sha(f["train_ids"]),
            "val_ids_sha256": ids_sha(f["val_ids"]),
            "train_ids_sha_matches_manifest": ids_sha(f["train_ids"]) == f["train_meta"]["ids_sha256"],
            "val_ids_sha_matches_manifest": ids_sha(f["val_ids"]) == f["val_meta"]["ids_sha256"],
        })
    checks["inner_train_val_disjoint"] = ok_disjoint
    checks["inner_val_inside_outer_train"] = ok_subset
    checks["inner_counts_match_manifest"] = ok_counts
    checks["inner_ids_sha_match_manifest"] = ok_sha
    checks["no_holdout_ids_in_population"] = not any(
        int(s) in set(int(x) for x in split["holdout"]["ids_included"]) for s in pop_ids
    ) and split["holdout"]["used"] is False
    checks["population_matches_data_manifest_counts"] = (
        checks["normal_1254"] and checks["anomalous_135"] and checks["population_union_is_1389"]
    )
    return {"checks": checks, "population_ids": pop_ids, "folds": fold_rows}


# --------------------------------------------------------------------------
# raw feature matrix
# --------------------------------------------------------------------------
def build_feature_matrix(pop_ids, registry) -> pd.DataFrame:
    dataset = pd.read_csv(DATASET_CSV)
    dataset = dataset[dataset.segment.isin(set(pop_ids))].copy()
    dataset = dataset.set_index("segment").sort_index()
    cols = {}
    for name in F0_ORDER:
        cols[f"F0.{name}"] = dataset[name].astype(np.float64)

    seg = pd.read_csv(SEGMENTS_CSV, usecols=["segment", "timestamp", "value", "sampling"])
    seg = seg[seg.segment.isin(set(pop_ids))]
    seg["timestamp"] = pd.to_datetime(seg["timestamp"], utc=True)
    seg = seg.sort_values(["segment", "timestamp"], kind="mergesort")
    sampling_map = seg.groupby("segment")["sampling"].first()

    rows = {}
    for sid, g in seg.groupby("segment", sort=True):
        vals = g["value"].to_numpy(dtype=np.float64)
        rows[int(sid)] = compute_group_features(vals, float(sampling_map.loc[sid]))
    grp = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    for g in GROUP_ORDER:
        names = [f["name"] for f in registry["features"] if f["group"] == g]
        for name in names:
            cols[f"{g}.{name}"] = grp[name].astype(np.float64)
    mat = pd.DataFrame(cols).sort_index()
    mat.index.name = "segment"
    return mat


# --------------------------------------------------------------------------
# preprocessing (per inner fold / config)
# --------------------------------------------------------------------------
def preprocess(mat: pd.DataFrame, train_norm_ids, val_ids, features):
    """Fit imputer + scaler on normal inner-train only; transform both sides."""
    Xtr_raw = mat.loc[train_norm_ids, features].to_numpy(dtype=np.float64)
    Xva_raw = mat.loc[val_ids, features].to_numpy(dtype=np.float64)
    n_feat = len(features)

    def _count_inf(a):
        return int(np.isinf(a).sum())

    inf_tr = _count_inf(Xtr_raw)
    inf_va = _count_inf(Xva_raw)
    if inf_tr:
        Xtr_raw = np.where(np.isinf(Xtr_raw), np.nan, Xtr_raw)
    if inf_va:
        Xva_raw = np.where(np.isinf(Xva_raw), np.nan, Xva_raw)

    miss_tr = [int(v) for v in np.isnan(Xtr_raw).sum(axis=0)]
    miss_va = [int(v) for v in np.isnan(Xva_raw).sum(axis=0)]
    with np.errstate(all="ignore"):
        med = np.nanmedian(Xtr_raw, axis=0)
    all_nan = np.isnan(med)
    med = np.where(all_nan, 0.0, med)
    Xtr = np.where(np.isnan(Xtr_raw), med[None, :], Xtr_raw)
    Xva = np.where(np.isnan(Xva_raw), med[None, :], Xva_raw)

    std = Xtr.std(axis=0, ddof=0)
    keep = np.isfinite(std) & (std > CONST_STD_TOL)
    dropped = [
        {"column": features[j], "reason": "all_missing_in_inner_train" if all_nan[j] else "constant",
         "value": float(med[j]), "std": float(std[j]) if np.isfinite(std[j]) else None}
        for j in range(n_feat) if not keep[j]
    ]
    mean_k = Xtr[:, keep].mean(axis=0)
    scale_k = std[keep]
    Xtr_s = (Xtr[:, keep] - mean_k) / scale_k
    Xva_s = (Xva[:, keep] - mean_k) / scale_k
    meta = {
        "raw_dim": n_feat,
        "actual_dim": int(keep.sum()),
        "retained_columns": [features[j] for j in range(n_feat) if keep[j]],
        "dropped_columns": dropped,
        "n_missing_inner_train": int(sum(miss_tr)),
        "n_missing_inner_val": int(sum(miss_va)),
        "n_inf_inner_train": inf_tr,
        "n_inf_inner_val": inf_va,
        "missing_per_column_train": {features[j]: miss_tr[j] for j in range(n_feat) if miss_tr[j]},
        "missing_per_column_val": {features[j]: miss_va[j] for j in range(n_feat) if miss_va[j]},
        "imputer": {"strategy": "median", "fit_scope": "normal_inner_train", "medians": [float(v) for v in med]},
        "scaler": {"type": "StandardScaler(ddof=0)", "fit_scope": "normal_inner_train",
                   "mean": [float(v) for v in mean_k], "scale": [float(v) for v in scale_k]},
    }
    return Xtr_s, Xva_s, meta


def prep_sha(meta, config_id, fold_id) -> str:
    return canonical_sha({"config_id": config_id, "fold_id": fold_id,
                          "raw_dim": meta["raw_dim"], "actual_dim": meta["actual_dim"],
                          "retained_columns": meta["retained_columns"],
                          "dropped_columns": meta["dropped_columns"],
                          "imputer": meta["imputer"], "scaler": meta["scaler"]})


# --------------------------------------------------------------------------
# training / scoring / metrics
# --------------------------------------------------------------------------
def _torch():
    import torch
    from torch import nn
    torch.set_num_threads(1)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    return torch, nn


def train_ae(Xtr, Xval, seed, cfg):
    torch, nn = _torch()
    d = Xtr.shape[1]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    layers = []
    prev = d
    for h in cfg["hidden"]:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers += [nn.Linear(prev, d)]
    model = nn.Sequential(*layers)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    lossf = nn.MSELoss()
    Xtr_t = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32))
    Xval_t = torch.from_numpy(np.ascontiguousarray(Xval, dtype=np.float32))
    rng = np.random.default_rng(seed)
    n = len(Xtr_t)
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad = 0
    history = []
    t0 = time.perf_counter()
    for ep in range(1, cfg["max_epochs"] + 1):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            xb = Xtr_t[idx]
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = lossf(out, xb)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
        tr_loss = tot / n
        model.eval()
        with torch.no_grad():
            val_loss = float(lossf(model(Xval_t), Xval_t).item())
        history.append({"epoch": ep, "train_mse": tr_loss, "val_mse": val_loss})
        if val_loss < best_val - 1e-12:
            best_val = val_loss
            best_epoch = ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if best_state is None:
        raise RuntimeError("no best state recorded")
    model.load_state_dict(best_state)
    model.eval()
    elapsed = time.perf_counter() - t0
    return model, history, best_epoch, len(history), best_val, elapsed


def score_segments(model, X):
    torch, _ = _torch()
    with torch.no_grad():
        xb = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        rec = model(xb).numpy().astype(np.float64)
    return ((rec - X) ** 2).mean(axis=1)


def _fbeta(tp, fp, fn, beta=F2_BETA):
    b2 = beta * beta
    den = (1 + b2) * tp + b2 * fn + fp
    if den <= 0:
        return 0.0
    return float((1 + b2) * tp / den)


def select_threshold(scores, y, w):
    """Maximize length-weighted Point F2; tie -> higher precision; then higher threshold."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]
    yy = y[order]
    ww = w[order]
    tp_cum = np.cumsum(ww * yy)
    fp_cum = np.cumsum(ww * (1.0 - yy))
    P = float((w * y).sum())
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tp = tp_cum[last]
    fp = fp_cum[last]
    fn = P - tp
    f2 = (5.0 * tp) / (5.0 * tp + 4.0 * fn + fp + EPS)
    prec = tp / (tp + fp + EPS)
    best = None
    for k in range(len(last)):
        key = (round(float(f2[k]), 12), round(float(prec[k]), 12), float(s[last[k]]))
        if best is None or key > best[0]:
            best = (key, float(s[last[k]]), float(f2[k]), float(prec[k]))
    _, thr, f2v, precv = best
    pred = scores >= thr
    return {
        "threshold": thr,
        "n_candidate_thresholds": int(len(last)),
        "objective_point_f2": f2v,
        "objective_precision": precv,
        "predicted_positive": int(pred.sum()),
    }


def compute_metrics(scores, y, w, channels=None, threshold_info=None):
    """Segment + length-weighted point metrics; per-channel macro/micro."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    w = np.asarray(w, dtype=np.float64)
    out = {"n_segments": int(len(y)), "n_positive": int(y.sum()),
           "n_negative": int((y == 0).sum()), "n_points": float(w.sum())}

    if 0 < y.sum() < len(y):
        out["pr_auc"] = float(average_precision_score(y, scores))
        out["roc_auc"] = float(roc_auc_score(y, scores))
        out["pr_auc_undefined_reason"] = None
        out["roc_auc_undefined_reason"] = None
    else:
        out["pr_auc"] = None
        out["roc_auc"] = None
        out["pr_auc_undefined_reason"] = "single_class_in_inner_validation"
        out["roc_auc_undefined_reason"] = "single_class_in_inner_validation"

    thr = threshold_info["threshold"]
    pred = scores >= thr
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    wtp = float(np.sum(w[pred & (y == 1)]))
    wfp = float(np.sum(w[pred & (y == 0)]))
    wfn = float(np.sum(w[~pred & (y == 1)]))
    wtn = float(np.sum(w[~pred & (y == 0)]))
    out.update({
        "threshold": thr,
        "segment_tp": tp, "segment_fp": fp, "segment_fn": fn, "segment_tn": tn,
        "segment_precision": tp / (tp + fp) if tp + fp else 0.0,
        "segment_recall": tp / (tp + fn) if tp + fn else 0.0,
        "segment_f2": _fbeta(tp, fp, fn),
        "point_tp": wtp, "point_fp": wfp, "point_fn": wfn, "point_tn": wtn,
        "point_precision": wtp / (wtp + wfp) if wtp + wfp else 0.0,
        "point_recall": wtp / (wtp + wfn) if wtp + wfn else 0.0,
        "point_f2": _fbeta(wtp, wfp, wfn),
    })

    per_channel = {}
    if channels is not None:
        channels = np.asarray(channels)
        for ch in sorted(set(channels.tolist())):
            m = channels == ch
            ys = y[m]
            ss = scores[m]
            ws = w[m]
            entry = {"n_segments": int(m.sum()), "n_positive": int(ys.sum()),
                     "n_points": float(ws.sum()),
                     "pr_auc": None, "roc_auc": None, "point_f2": None,
                     "point_precision": None, "point_recall": None,
                     "segment_f2": None,
                     "undefined_reason": None}
            if 0 < ys.sum() < len(ys):
                entry["pr_auc"] = float(average_precision_score(ys, ss))
                entry["roc_auc"] = float(roc_auc_score(ys, ss))
            else:
                entry["undefined_reason"] = "zero_positive_or_single_class_in_channel"
            if ys.sum() == 0:
                # no positive segment in this channel for this fold: all F2/precision/recall are
                # undefined (kept as null with a reason, channel never dropped)
                entry["undefined_reason"] = "zero_positive_segments_in_channel"
                per_channel[ch] = entry
                continue
            pm = ss >= thr
            ctp = float(np.sum(ws[pm & (ys == 1)]))
            cfp = float(np.sum(ws[pm & (ys == 0)]))
            cfn = float(np.sum(ws[~pm & (ys == 1)]))
            stp = int(np.sum(pm & (ys == 1)))
            sfp = int(np.sum(pm & (ys == 0)))
            sfn = int(np.sum(~pm & (ys == 1)))
            entry["point_f2"] = _fbeta(ctp, cfp, cfn)
            entry["point_precision"] = ctp / (ctp + cfp) if ctp + cfp else 0.0
            entry["point_recall"] = ctp / (ctp + cfn) if ctp + cfn else 0.0
            entry["segment_f2"] = _fbeta(stp, sfp, sfn)
            per_channel[ch] = entry
        out["per_channel"] = per_channel
        defined_pr = [v["pr_auc"] for v in per_channel.values() if v["pr_auc"] is not None]
        defined_f2 = [v["point_f2"] for v in per_channel.values() if v["point_f2"] is not None]
        defined_roc = [v["roc_auc"] for v in per_channel.values() if v["roc_auc"] is not None]
        out["channel_macro"] = {
            "pr_auc": float(np.mean(defined_pr)) if defined_pr else None,
            "roc_auc": float(np.mean(defined_roc)) if defined_roc else None,
            "point_f2": float(np.mean(defined_f2)) if defined_f2 else None,
            "n_channels": len(per_channel),
            "n_defined_pr_auc": len(defined_pr),
            "n_defined_point_f2": len(defined_f2),
        }
        out["channel_micro"] = {
            "pr_auc": out["pr_auc"], "roc_auc": out["roc_auc"],
            "point_f2": out["point_f2"], "note": "micro = pooled over all inner-validation segments",
        }
    return out
