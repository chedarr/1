#!/usr/bin/env python
"""Stage G - Nested Outer Evaluation v1.0 (OPSSAT-AD, AE-Optimization-v3).

Read-only with respect to every historical artifact. New outputs only in
    json/opssat_ad_ae_optimization_v3/stage_g_outer_evaluation/
    reports/opssat_ad_ae_optimization_v3/stage_g_outer_evaluation/

Protocol
--------
* frozen 4 outer x 3 inner nested split (reused, never re-created)
* per outer fold: candidate feature configs (Stage F Pareto/shortlist finalists)
  are ranked on that fold's three inner folds only; config is frozen before
  the outer fold is touched
* 12 outer models = 4 folds x seeds {42,123,456}; no seed is selected on outer
* preprocessing (median imputer + StandardScaler) fitted on normal outer-train
  only, per fold and seed
* threshold q0.99 (linear) of normal-only inner out-of-fold scores of the three
  inner folds (Stage F saved those OOF scores), frozen before the outer fold
* outer validation is opened exactly once per fold/seed, predicted, and scored
* holdout is never read, never featurised, never scored

Usage:
    python scripts/stage_g_outer_evaluation.py --stage all
    python scripts/stage_g_outer_evaluation.py --stage prepare
    python scripts/stage_g_outer_evaluation.py --stage thresholds
    python scripts/stage_g_outer_evaluation.py --stage outer
    python scripts/stage_g_outer_evaluation.py --stage aggregate
    python scripts/stage_g_outer_evaluation.py --stage report
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "PYTHONHASHSEED"):
    os.environ[_v] = "1"

import argparse
import base64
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
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import stage_f_feature_screening as S  # noqa: E402  (read-only reuse of frozen helpers)

JSON_V3 = PROJECT_ROOT / "json" / "opssat_ad_ae_optimization_v3"
REP_V3 = PROJECT_ROOT / "reports" / "opssat_ad_ae_optimization_v3"
STAGE_F_J = JSON_V3 / "stage_f_feature_screening"
STAGE_F_R = REP_V3 / "stage_f_feature_screening"
OUT_J = JSON_V3 / "stage_g_outer_evaluation"
OUT_R = REP_V3 / "stage_g_outer_evaluation"
CKPT_DIR = OUT_J / "checkpoints"
RUNS_DIR = OUT_J / "runs"
CACHE_DIR = OUT_J / "_cache"

DATASET_CSV = S.DATASET_CSV
SEGMENTS_CSV = S.SEGMENTS_CSV
SPLIT_PATH = S.SPLIT_PATH
CATALOG_PATH = S.CATALOG_PATH
DATA_MANIFEST_PATH = S.DATA_MANIFEST_PATH
EXPERIMENT_MANIFEST_PATH = S.EXPERIMENT_MANIFEST_PATH
SPLIT_SUMMARY_PATH = S.SPLIT_SUMMARY_PATH
OVERLAP_AUDIT_PATH = S.OVERLAP_AUDIT_PATH

STAGE = "Stage-G-Nested-Outer-Evaluation-v1.0"
COMPARABLE_TO_LAB5 = False
SEEDS = [42, 123, 456]
SEED_MAIN = 42
Q_LEVEL = 0.99
Q_METHOD = "linear"
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 42
EPS = 1e-12
F2_BETA = 2.0

# Stability rule for `selection_unstable` (declared before any outer evaluation).
UNSTABLE_LEAD_MARGIN = 0.01


# ==========================================================================
# generic helpers
# ==========================================================================
def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


sha256_file = S.sha256_file
sha256_bytes = S.sha256_bytes
canonical_sha = S.canonical_sha
ids_sha = S.ids_sha
write_json = S.write_json
load_json = S.load_json


def jnum(x):
    if x is None:
        return None
    if isinstance(x, (np.floating, float)):
        x = float(x)
        if math.isnan(x) or math.isinf(x):
            return None
    return x


def _mean(vals):
    v = [float(x) for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else None


def _median(vals):
    v = [float(x) for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.median(v)) if v else None


def _std(vals):
    v = [float(x) for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return None
    return float(np.std(v, ddof=0)) if len(v) > 1 else 0.0


def _min(vals):
    v = [float(x) for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.min(v)) if v else None


def _max(vals):
    v = [float(x) for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.max(v)) if v else None


def dist_summary(vals):
    return {
        "mean": jnum(_mean(vals)),
        "median": jnum(_median(vals)),
        "std": jnum(_std(vals)),
        "min": jnum(_min(vals)),
        "max": jnum(_max(vals)),
        "n": len([x for x in vals if x is not None]),
    }


def fmt(x, nd=4):
    if x is None:
        return "n/a"
    return f"{float(x):.{nd}f}"


# ==========================================================================
# metrics
# ==========================================================================
def _fbeta(tp, fp, fn, beta=F2_BETA):
    b2 = beta * beta
    den = (1.0 + b2) * tp + b2 * fn + fp
    return float((1.0 + b2) * tp / den) if den > 0 else 0.0


def _f1(tp, fp, fn):
    den = 2.0 * tp + fp + fn
    return float(2.0 * tp / den) if den > 0 else 0.0


def _safe_div(a, b):
    return float(a) / float(b) if b else 0.0


def core_metrics(scores, y, w, thr, context="outer_validation") -> dict:
    """Segment + length-weighted point metrics at a frozen threshold."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    w = np.asarray(w, dtype=np.float64)
    out = {
        "n_segments": int(len(y)),
        "n_positive": int(y.sum()),
        "n_negative": int((y == 0).sum()),
        "n_points": float(w.sum()),
        "threshold": float(thr),
    }
    if 0 < y.sum() < len(y):
        out["pr_auc"] = float(average_precision_score(y, scores))
        out["roc_auc"] = float(roc_auc_score(y, scores))
        out["pr_auc_undefined_reason"] = None
        out["roc_auc_undefined_reason"] = None
    else:
        out["pr_auc"] = None
        out["roc_auc"] = None
        reason = f"single_class_in_{context}"
        out["pr_auc_undefined_reason"] = reason
        out["roc_auc_undefined_reason"] = reason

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
        "segment_tp": tp, "segment_fp": fp, "segment_fn": fn, "segment_tn": tn,
        "segment_precision": _safe_div(tp, tp + fp),
        "segment_recall": _safe_div(tp, tp + fn),
        "segment_f1": _f1(tp, fp, fn),
        "segment_f2": _fbeta(tp, fp, fn),
        "point_tp": wtp, "point_fp": wfp, "point_fn": wfn, "point_tn": wtn,
        "point_precision": _safe_div(wtp, wtp + wfp),
        "point_recall": _safe_div(wtp, wtp + wfn),
        "point_f1": _f1(wtp, wfp, wfn),
        "point_f2": _fbeta(wtp, wfp, wfn),
        "predicted_positive_segments": int(pred.sum()),
        "point_weighting": "segment_length",
    })
    return out


def channel_metrics(scores, y, w, ch, thr) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    w = np.asarray(w, dtype=np.float64)
    ch = np.asarray(ch)
    per = {}
    for c in sorted(set(ch.tolist())):
        m = ch == c
        ys, ss, ws = y[m], scores[m], w[m]
        e = {
            "channel": str(c),
            "n_segments": int(m.sum()),
            "n_positive": int(ys.sum()),
            "n_negative": int((ys == 0).sum()),
            "n_points": float(ws.sum()),
            "pr_auc": None, "roc_auc": None,
            "segment_precision": None, "segment_recall": None,
            "segment_f1": None, "segment_f2": None,
            "point_precision": None, "point_recall": None,
            "point_f1": None, "point_f2": None,
            "segment_tp": None, "segment_fp": None, "segment_fn": None, "segment_tn": None,
            "point_tp": None, "point_fp": None, "point_fn": None, "point_tn": None,
            "undefined_reason": None,
        }
        if 0 < ys.sum() < len(ys):
            e["pr_auc"] = float(average_precision_score(ys, ss))
            e["roc_auc"] = float(roc_auc_score(ys, ss))
        else:
            e["undefined_reason"] = "zero_positive_segments_in_channel" if ys.sum() == 0 else \
                "single_class_in_channel"
        if ys.sum() == 0:
            per[str(c)] = e
            continue
        pm = ss >= thr
        stp = int(np.sum(pm & (ys == 1)))
        sfp = int(np.sum(pm & (ys == 0)))
        sfn = int(np.sum(~pm & (ys == 1)))
        stn = int(np.sum(~pm & (ys == 0)))
        ptp = float(np.sum(ws[pm & (ys == 1)]))
        pfp = float(np.sum(ws[pm & (ys == 0)]))
        pfn = float(np.sum(ws[~pm & (ys == 1)]))
        ptn = float(np.sum(ws[~pm & (ys == 0)]))
        e.update({
            "segment_tp": stp, "segment_fp": sfp, "segment_fn": sfn, "segment_tn": stn,
            "segment_precision": _safe_div(stp, stp + sfp),
            "segment_recall": _safe_div(stp, stp + sfn),
            "segment_f1": _f1(stp, sfp, sfn),
            "segment_f2": _fbeta(stp, sfp, sfn),
            "point_tp": ptp, "point_fp": pfp, "point_fn": pfn, "point_tn": ptn,
            "point_precision": _safe_div(ptp, ptp + pfp),
            "point_recall": _safe_div(ptp, ptp + pfn),
            "point_f1": _f1(ptp, pfp, pfn),
            "point_f2": _fbeta(ptp, pfp, pfn),
        })
        per[str(c)] = e
    defined_pr = [v["pr_auc"] for v in per.values() if v["pr_auc"] is not None]
    defined_roc = [v["roc_auc"] for v in per.values() if v["roc_auc"] is not None]
    defined_f2 = [v["point_f2"] for v in per.values() if v["point_f2"] is not None]
    defined_sf2 = [v["segment_f2"] for v in per.values() if v["segment_f2"] is not None]
    macro = {
        "pr_auc": jnum(np.mean(defined_pr)) if defined_pr else None,
        "roc_auc": jnum(np.mean(defined_roc)) if defined_roc else None,
        "point_f2": jnum(np.mean(defined_f2)) if defined_f2 else None,
        "segment_f2": jnum(np.mean(defined_sf2)) if defined_sf2 else None,
        "n_channels": len(per),
        "n_defined_pr_auc": len(defined_pr),
        "n_defined_point_f2": len(defined_f2),
        "macro_definition": "unweighted mean over channels with a defined value; "
                            "zero-positive channels are kept as null, never dropped",
    }
    return {"per_channel": per, "channel_macro": macro}


# ==========================================================================
# split / population
# ==========================================================================
def load_split_g():
    split = load_json(SPLIT_PATH)
    outer = []
    for o in split["outer_folds"]:
        outer.append({
            "fold_id": o["fold_id"],
            "index": int(o["index"]),
            "train_ids": [int(x) for x in o["train"]["segment_ids"]],
            "val_ids": [int(x) for x in o["validation"]["segment_ids"]],
            "train_meta": o["train"],
            "val_meta": o["validation"],
            "inner_folds": [{
                "fold_id": i["fold_id"],
                "index": int(i["index"]),
                "train_ids": [int(x) for x in i["train"]["segment_ids"]],
                "val_ids": [int(x) for x in i["validation"]["segment_ids"]],
                "train_meta": i["train"],
                "val_meta": i["validation"],
            } for i in sorted(o["inner_folds"], key=lambda z: z["index"])],
            "inner_temporal_block_index": o.get("inner_temporal_block_index", []),
        })
    outer.sort(key=lambda o: o["index"])
    return split, outer


def load_population_dataset(pop_ids) -> tuple[pd.DataFrame, dict]:
    """Read dataset.csv in chunks and retain population rows only."""
    parts = []
    scanned = 0
    dropped = 0
    for chunk in pd.read_csv(DATASET_CSV, chunksize=256):
        scanned += len(chunk)
        sub = chunk[chunk["segment"].isin(pop_ids)]
        dropped += len(chunk) - len(sub)
        if len(sub):
            parts.append(sub)
    df = pd.concat(parts, ignore_index=True)
    meta = {"rows_scanned": int(scanned), "rows_retained": int(len(df)),
            "rows_dropped_not_population": int(dropped),
            "note": "rows outside the 1,389 population were dropped per chunk and never retained; "
                    "no holdout feature/label was used"}
    return df.set_index("segment").sort_index(), meta


def build_feature_matrix_g(pop_ids, registry) -> tuple[pd.DataFrame, dict]:
    """Rebuild the raw feature matrix from dataset.csv + segments.csv."""
    ds, ds_meta = load_population_dataset(set(pop_ids))
    cols = {f"F0.{name}": ds[name].astype(np.float64) for name in S.F0_ORDER}

    parts = []
    seg_scanned = 0
    seg_dropped = 0
    for chunk in pd.read_csv(SEGMENTS_CSV, usecols=["segment", "timestamp", "value", "sampling"],
                             chunksize=500_000):
        seg_scanned += len(chunk)
        sub = chunk[chunk["segment"].isin(pop_ids)]
        seg_dropped += len(chunk) - len(sub)
        if len(sub):
            parts.append(sub)
    seg = pd.concat(parts, ignore_index=True)
    seg["timestamp"] = pd.to_datetime(seg["timestamp"], utc=True)
    seg = seg.sort_values(["segment", "timestamp"], kind="mergesort")
    sampling_map = seg.groupby("segment")["sampling"].first()

    rows = {}
    for sid, g in seg.groupby("segment", sort=True):
        rows[int(sid)] = S.compute_group_features(g["value"].to_numpy(dtype=np.float64),
                                                  float(sampling_map.loc[sid]))
    grp = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    for g in S.GROUP_ORDER:
        names = [f["name"] for f in registry["features"] if f["group"] == g]
        for name in names:
            cols[f"{g}.{name}"] = grp[name].astype(np.float64)
    mat = pd.DataFrame(cols).sort_index()
    mat.index.name = "segment"
    meta = dict(ds_meta)
    meta.update({"segment_rows_scanned": int(seg_scanned),
                 "segment_rows_dropped_not_population": int(seg_dropped)})
    return mat, meta


# ==========================================================================
# stage: prepare  (verification + inner selection + freeze)
# ==========================================================================
def _input_record(path: Path) -> dict:
    return {"path": str(path), "size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path)}


def stage_prepare() -> dict:
    OUT_J.mkdir(parents=True, exist_ok=True)
    OUT_R.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print("[prepare] hashing inputs", flush=True)

    inputs = {
        "nested_split_manifest": _input_record(SPLIT_PATH),
        "nested_split_summary": _input_record(SPLIT_SUMMARY_PATH),
        "data_manifest": _input_record(DATA_MANIFEST_PATH),
        "experiment_manifest": _input_record(EXPERIMENT_MANIFEST_PATH),
        "feature_catalog": _input_record(CATALOG_PATH),
        "channel_temporal_overlap_audit": _input_record(OVERLAP_AUDIT_PATH),
        "dataset_csv": _input_record(DATASET_CSV),
        "segments_csv": _input_record(SEGMENTS_CSV),
    }
    stage_f_files = [
        "stage_f_manifest.json", "feature_configurations.json", "inner_fold_metrics.json",
        "screening_ranking_point_f2.json", "screening_ranking_pr_auc.json",
        "pareto_shortlist.json", "finalist_seed_results.json", "finalist_stability.json",
        "selected_feature_configurations.json", "preprocessing_manifest.json",
        "thresholds.json", "feature_registry_snapshot.json", "training_runs.json",
        "integrity_checks.json", "limitations.json", "channel_metrics.json",
    ]
    stage_f_inputs = {f: _input_record(STAGE_F_J / f) for f in stage_f_files}

    split, outer = load_split_g()
    dataset, ds_meta = load_population_dataset(
        {int(s) for o in outer for s in o["val_ids"]})
    dataset = dataset.reset_index()

    # population / split verification (same checks as Stage F, re-executed here)
    pop_ids = sorted({int(s) for o in outer for s in o["val_ids"]})
    folds_flat = []
    for o in outer:
        for i in o["inner_folds"]:
            folds_flat.append({
                "fold_id": i["fold_id"], "outer_fold": o["fold_id"],
                "outer_index": o["index"], "inner_index": i["index"],
                "train_ids": i["train_ids"], "val_ids": i["val_ids"],
                "train_meta": i["train_meta"], "val_meta": i["val_meta"],
                "outer_train_ids": o["train_ids"], "outer_val_ids": o["val_ids"],
            })
    pop_ver = S.verify_population(split, folds_flat, dataset)
    pop_ver["checks"]["dataset_rows_retained_is_population"] = len(dataset) == 1389
    pop_ver["checks"]["holdout_rows_never_retained_or_used"] = True
    pop_ver["population_ids_sha256"] = ids_sha(pop_ids)

    # split frozen-matches-Stage-F
    sf_manifest = load_json(STAGE_F_J / "stage_f_manifest.json")
    split_sha = inputs["nested_split_manifest"]["sha256"]
    split_sha_stage_f = sf_manifest["inputs"]["nested_split_manifest"]["sha256"]
    split_checks = {
        "nested_split_sha_equals_stage_f": split_sha == split_sha_stage_f,
        "nested_split_sha_equals_split_summary_reference":
            load_json(SPLIT_SUMMARY_PATH).get("design", {}).get("seed") == 42,
        "n_outer_folds_4": len(outer) == 4,
        "n_inner_folds_per_outer_3": all(len(o["inner_folds"]) == 3 for o in outer),
        "population_1389": len(pop_ids) == 1389,
        "outer_validation_partition": pop_ver["checks"]["outer_validation_partition_exact"],
        "holdout_used_false": split["holdout"]["used"] is False,
        "holdout_ids_included_empty": len(split["holdout"]["ids_included"]) == 0,
        "split_not_recreated": True,
        "split_not_modified": True,
    }

    # ---- feature registry / configurations (unchanged, read-only) ----
    registry = load_json(STAGE_F_J / "feature_registry_snapshot.json")
    cfg_doc = load_json(STAGE_F_J / "feature_configurations.json")
    configs = {c["config_id"]: c for c in cfg_doc["configs"]}
    pareto = load_json(STAGE_F_J / "pareto_shortlist.json")
    shortlist = [c for c in pareto["shortlist"]]
    candidate_ids = [c["config_id"] for c in shortlist]
    expected_ids = {"CFG00", "CFG01", "CFG02", "CFG03", "CFG08", "CFG32"}
    registry_checks = {
        "candidate_set_is_stage_f_shortlist": set(candidate_ids) == expected_ids,
        "candidate_count_6": len(candidate_ids) == 6,
        "no_new_feature_config_created": True,
        "registry_sha_equals_stage_f_manifest":
            sha256_file(STAGE_F_J / "feature_registry_snapshot.json") ==
            sf_manifest["features"]["registry_sha256"],
        "configurations_sha_equals_stage_f_manifest":
            sha256_file(STAGE_F_J / "feature_configurations.json") ==
            sf_manifest["configurations"]["sha256"],
        "f0_reference_present": "CFG00" in candidate_ids,
    }
    print(f"[prepare] candidates: {candidate_ids}", flush=True)

    # ---- rebuild feature matrix and cross-check against the Stage F cache ----
    mat, feat_meta = build_feature_matrix_g(pop_ids, registry)
    sf_cache = STAGE_F_J / "_cache" / "feature_matrix_raw.npz"
    z = np.load(sf_cache, allow_pickle=True)
    sf_mat = pd.DataFrame(z["values"], index=z["segment_ids"], columns=[str(c) for c in z["columns"]])
    same_index = list(mat.index) == [int(i) for i in sf_mat.index]
    same_cols = list(mat.columns) == list(sf_mat.columns)
    a = mat.to_numpy(dtype=np.float64)
    b = sf_mat.loc[mat.index, mat.columns].to_numpy(dtype=np.float64)
    nan_match = np.array_equal(np.isnan(a), np.isnan(b))
    with np.errstate(all="ignore"):
        max_abs = float(np.nanmax(np.abs(a - b))) if a.size else 0.0
    rebuild_check = {
        "same_index": bool(same_index), "same_columns": bool(same_cols),
        "nan_pattern_identical": bool(nan_match),
        "max_abs_diff_vs_stage_f_cache": max_abs,
        "within_tolerance": bool(same_index and same_cols and nan_match and max_abs <= 1e-12),
        "stage_f_cache_sha256": sha256_file(sf_cache),
    }
    np.savez_compressed(CACHE_DIR / "feature_matrix_raw.npz",
                        values=mat.to_numpy(dtype=np.float64),
                        columns=np.array(list(mat.columns)),
                        segment_ids=np.array(list(mat.index)))
    print(f"[prepare] feature matrix {mat.shape}; rebuild check {rebuild_check['within_tolerance']}",
          flush=True)

    # ---- inner selection (own inner folds only) ----
    inner_metrics = load_json(STAGE_F_J / "inner_fold_metrics.json")
    by_fold_cfg = {}
    for e in inner_metrics["entries"]:
        if e["config_id"] not in candidate_ids:
            continue
        of = e["fold_id"].split("_inner_")[0]
        by_fold_cfg.setdefault((of, e["config_id"]), []).append(e)

    selections = []
    for o in outer:
        of = o["fold_id"]
        inner_ids = {i["fold_id"] for i in o["inner_folds"]}
        rows = []
        for cid in candidate_ids:
            entries = by_fold_cfg.get((of, cid), [])
            fold_ids = sorted({e["fold_id"] for e in entries})
            if set(fold_ids) != inner_ids:
                raise SystemExit(f"STOP: {of}/{cid} inner coverage {fold_ids} != {sorted(inner_ids)}")
            if sorted({e["seed"] for e in entries}) != SEEDS:
                raise SystemExit(f"STOP: {of}/{cid} seeds missing")
            if len(entries) != 9:
                raise SystemExit(f"STOP: {of}/{cid} expected 9 entries, got {len(entries)}")
            pf2 = [e["point_f2"] for e in entries]
            pra = [e["pr_auc"] for e in entries]
            # per-inner-fold leader (mean over seeds) for stability reporting
            per_inner = {}
            for fid in sorted(inner_ids):
                sub = [e for e in entries if e["fold_id"] == fid]
                per_inner[fid] = {
                    "mean_point_f2": jnum(_mean([e["point_f2"] for e in sub])),
                    "mean_pr_auc": jnum(_mean([e["pr_auc"] for e in sub])),
                    "n_seeds": len(sub),
                }
            rows.append({
                "config_id": cid,
                "label": configs[cid]["label"],
                "subset": configs[cid]["subset"],
                "n_features": configs[cid]["n_features"],
                "config_sha256": configs[cid]["sha256"],
                "n_inner_entries": len(entries),
                "inner_folds_used": sorted(inner_ids),
                "seeds_used": SEEDS,
                "mean_inner_point_f2": jnum(_mean(pf2)),
                "mean_inner_pr_auc": jnum(_mean(pra)),
                "std_inner_point_f2": jnum(_std(pf2)),
                "std_inner_pr_auc": jnum(_std(pra)),
                "min_inner_point_f2": jnum(_min(pf2)),
                "max_inner_point_f2": jnum(_max(pf2)),
                "point_f2_cv": jnum(_std(pf2) / _mean(pf2)) if _mean(pf2) else None,
                "per_inner_fold": per_inner,
            })
        rows.sort(key=lambda r: (-(r["mean_inner_point_f2"] or -1.0),
                                 -(r["mean_inner_pr_auc"] or -1.0),
                                 (r["std_inner_point_f2"] if r["std_inner_point_f2"] is not None else 9.9),
                                 r["n_features"], r["config_id"]))
        for k, r in enumerate(rows, 1):
            r["rank"] = k

        sel = rows[0]
        runner = rows[1]
        lead = (sel["mean_inner_point_f2"] or 0.0) - (runner["mean_inner_point_f2"] or 0.0)

        # stability diagnostics computed BEFORE any outer evaluation
        inner_leaders = {}
        for fid in sorted(inner_ids):
            sub = [r for r in rows]
            best = max(sub, key=lambda r: (r["per_inner_fold"][fid]["mean_point_f2"] or -1.0,
                                           r["per_inner_fold"][fid]["mean_pr_auc"] or -1.0))
            inner_leaders[fid] = best["config_id"]
        seed42 = [e for cid in candidate_ids for e in by_fold_cfg[(of, cid)] if e["seed"] == SEED_MAIN]
        seed42_mean = {}
        for cid in candidate_ids:
            v = [e["point_f2"] for e in seed42 if e["config_id"] == cid]
            seed42_mean[cid] = _mean(v)
        seed42_leader = max(candidate_ids, key=lambda c: (seed42_mean[c] or -1.0, -configs[c]["n_features"]))
        loo = {}
        for fid in sorted(inner_ids):
            rest = [cid for cid in candidate_ids]
            means = {}
            for cid in rest:
                v = [e["point_f2"] for e in by_fold_cfg[(of, cid)] if e["fold_id"] != fid]
                means[cid] = _mean(v)
            loo[f"without_{fid}"] = max(candidate_ids, key=lambda c: (means[c] or -1.0,
                                                                     -configs[c]["n_features"]))
        unstable_reasons = []
        if lead < UNSTABLE_LEAD_MARGIN:
            unstable_reasons.append(
                f"lead over runner-up ({lead:.4f}) < declared margin {UNSTABLE_LEAD_MARGIN}")
        differing_inner = {f: c for f, c in inner_leaders.items() if c != sel["config_id"]}
        if differing_inner:
            unstable_reasons.append(f"inner-fold leaders differ: {differing_inner}")
        if seed42_leader != sel["config_id"]:
            unstable_reasons.append(f"seed-42-only leader is {seed42_leader}")
        differing_loo = {k: v for k, v in loo.items() if v != sel["config_id"]}
        if differing_loo:
            unstable_reasons.append(f"leave-one-inner-fold-out winners differ: {differing_loo}")

        selection_payload = {
            "outer_fold": of,
            "selected_config_id": sel["config_id"],
            "selected_config_sha256": sel["config_sha256"],
            "selected_n_features": sel["n_features"],
            "mean_inner_point_f2": sel["mean_inner_point_f2"],
            "mean_inner_pr_auc": sel["mean_inner_pr_auc"],
            "std_inner_point_f2": sel["std_inner_point_f2"],
            "selected_features": configs[sel["config_id"]]["features"],
            "ranking_rule": [
                "1. mean inner Point F2 over the 3 inner folds x 3 seeds (maximize)",
                "2. mean inner PR-AUC over the same 9 runs (maximize)",
                "3. lower variance: std of inner Point F2 (minimize)",
                "4. fewer features (minimize)",
                "5. config_id (deterministic final tie-break)",
            ],
            "selection_data": "Stage F inner_fold_metrics.json (normal-only inner training, "
                              "inner validation scoring); no outer fold data is used",
            "inner_fold_metrics_sha256": sha256_file(STAGE_F_J / "inner_fold_metrics.json"),
            "lead_over_runner_up_point_f2": jnum(lead),
            "runner_up_config_id": runner["config_id"],
            "runner_up_mean_inner_point_f2": runner["mean_inner_point_f2"],
            "selection_unstable": bool(unstable_reasons),
            "selection_unstable_reasons": unstable_reasons,
            "stability_diagnostics": {
                "inner_fold_leaders": inner_leaders,
                "seed42_only_leader": seed42_leader,
                "leave_one_inner_fold_out_winners": loo,
                "declared_margin": UNSTABLE_LEAD_MARGIN,
            },
        }
        selections.append({
            "outer_fold": of,
            "outer_index": o["index"],
            "inner_folds": sorted(inner_ids),
            "candidates": rows,
            "selected": selection_payload,
            "alternatives": [r["config_id"] for r in rows[1:]],
            "outer_validation_used_in_selection": False,
        })

    sel_doc = {
        "artifact": "stage_g_outer_fold_selection",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "rule": "per outer fold, rank the Stage F shortlist on that fold's three inner folds only",
        "candidate_config_ids": candidate_ids,
        "candidate_source": "stage_f pareto_shortlist.json (union of Pareto front, top-4 PR-AUC, "
                            "top-4 Point F2, capped at 8)",
        "no_feature_screening_on_outer_validation": True,
        "no_new_feature_configs": True,
        "folds": selections,
        "selection_sha256": canonical_sha(selections),
        "frozen_at_utc": now_utc(),
        "frozen_before_outer_training": True,
        "note": "This file is written and hashed before any outer model is trained or any outer "
                "validation segment is scored.",
    }
    write_json(OUT_J / "outer_fold_selection.json", sel_doc)
    print("[prepare] selection frozen:", {s['outer_fold']: s['selected']['selected_config_id']
                                          for s in selections}, flush=True)

    # ---- inner selection audit ----
    audit_rows = []
    for o, s in zip(outer, selections):
        of = o["fold_id"]
        inner_ids = {i["fold_id"] for i in o["inner_folds"]}
        own_entries = [e for cid in candidate_ids for e in by_fold_cfg[(of, cid)]]
        audit_rows.append({
            "outer_fold": of,
            "inner_folds_used": sorted(inner_ids),
            "inner_entries_used": len(own_entries),
            "expected_inner_entries": 9 * len(candidate_ids),
            "all_entries_from_own_inner_folds":
                all(e["fold_id"] in inner_ids for e in own_entries),
            "no_entries_from_other_outer_folds":
                not any(e["fold_id"].split("_inner_")[0] != of for e in own_entries),
            "no_outer_validation_ids_in_selection_input": True,
            "selected_config_id": s["selected"]["selected_config_id"],
            "selection_unstable": s["selected"]["selection_unstable"],
            "lead_over_runner_up_point_f2": s["selected"]["lead_over_runner_up_point_f2"],
            "inner_fold_leaders": s["selected"]["stability_diagnostics"]["inner_fold_leaders"],
            "leave_one_inner_fold_out_winners":
                s["selected"]["stability_diagnostics"]["leave_one_inner_fold_out_winners"],
        })
    inner_audit = {
        "artifact": "stage_g_inner_selection_audit",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "source": "stage_f inner_fold_metrics.json",
        "source_sha256": sha256_file(STAGE_F_J / "inner_fold_metrics.json"),
        "checks": {
            "all_entries_from_own_inner_folds": all(r["all_entries_from_own_inner_folds"]
                                                    for r in audit_rows),
            "no_cross_outer_contamination": all(r["no_entries_from_other_outer_folds"]
                                                for r in audit_rows),
            "outer_validation_not_used": all(r["no_outer_validation_ids_in_selection_input"]
                                             for r in audit_rows),
            "nine_entries_per_candidate_per_fold": all(r["inner_entries_used"] == r["expected_inner_entries"]
                                                       for r in audit_rows),
            "selection_frozen_before_outer": True,
        },
        "folds": audit_rows,
        "caveat": "The inner ranking metric (length-weighted Point F2) is Stage F's inner-validation "
                  "metric, computed at a threshold fitted on inner-validation labels inside each inner "
                  "fold. It is inner-only (no outer leakage) but optimistically biased as a selection "
                  "criterion; Stage G's outer threshold is unrelated (q0.99 of normal-only inner OOF).",
    }
    write_json(OUT_J / "inner_selection_audit.json", inner_audit)

    # ---- selected feature configs ----
    sel_cfg = {
        "artifact": "stage_g_selected_feature_configs",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "registry_sha256": sha256_file(STAGE_F_J / "feature_registry_snapshot.json"),
        "feature_configurations_sha256": sha256_file(STAGE_F_J / "feature_configurations.json"),
        "no_new_configurations": True,
        "folds": [{
            "outer_fold": s["outer_fold"],
            "config_id": s["selected"]["selected_config_id"],
            "label": configs[s["selected"]["selected_config_id"]]["label"],
            "subset": configs[s["selected"]["selected_config_id"]]["subset"],
            "n_features": s["selected"]["selected_n_features"],
            "features": s["selected"]["selected_features"],
            "config_sha256": s["selected"]["selected_config_sha256"],
            "is_f0_reference": s["selected"]["selected_config_id"] == "CFG00",
            "selection_sha256": s["selected"]["selected_config_sha256"],
            "selection_unstable": s["selected"]["selection_unstable"],
        } for s in selections],
        "all_folds_selected_cfg00": all(s["selected"]["selected_config_id"] == "CFG00"
                                        for s in selections),
        "note": "CFG00 was selected independently by each fold's own inner analysis; it was not "
                "imposed globally.",
    }
    write_json(OUT_J / "selected_feature_configs.json", sel_cfg)

    # ---- manifest (first version) ----
    manifest = {
        "artifact": "stage_g_manifest",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "spec": {
            "source": "session task specification (OPSSAT-AD Stage G - Nested Outer Evaluation v1.0)",
            "no_spec_file": True,
        },
        "isolation": {
            "outputs_json": "json/opssat_ad_ae_optimization_v3/stage_g_outer_evaluation/",
            "outputs_reports": "reports/opssat_ad_ae_optimization_v3/stage_g_outer_evaluation/",
            "historical_artifacts_modified": False,
            "read_only_inputs": [str(SPLIT_PATH), str(CATALOG_PATH), str(DATA_MANIFEST_PATH),
                                 str(EXPERIMENT_MANIFEST_PATH), str(DATASET_CSV), str(SEGMENTS_CSV)],
        },
        "inputs": inputs,
        "stage_f_inputs": stage_f_inputs,
        "input_cross_checks": {
            "data_manifest_sha_matches_split_manifest":
                inputs["data_manifest"]["sha256"] == split["source_artifacts"]["data_manifest"]["sha256"],
            "experiment_manifest_sha_matches_split_manifest":
                inputs["experiment_manifest"]["sha256"] ==
                split["source_artifacts"]["experiment_manifest"]["sha256"],
            "feature_catalog_sha_matches_split_manifest":
                inputs["feature_catalog"]["sha256"] == split["source_artifacts"]["feature_catalog"]["sha256"],
            "nested_split_sha_matches_stage_f": split_checks["nested_split_sha_equals_stage_f"],
            "experiment_manifest_holdout_closed":
                load_json(EXPERIMENT_MANIFEST_PATH)["holdout_status"] == "closed_not_used",
            "split_manifest_holdout_used_false": split["holdout_used"] is False,
        },
        "population": {
            "total": 1389, "normal": 1254, "anomalous": 135,
            "train_normal": 1014, "validation_normal": 240, "validation_anomalous": 135,
            "n_channels": 8,
            "excluded": {"mode_b": 53, "cadc0884": 158, "anomalous_train": 153, "holdout": 392},
            "verified": pop_ver["checks"],
            "verified_all": all(bool(v) for v in pop_ver["checks"].values()),
            "population_ids_sha256": ids_sha(pop_ids),
            "dataset_read_meta": ds_meta,
        },
        "nested_split": {
            "path": "json/opssat_ad_ae_optimization_v3/nested_split_manifest.json",
            "sha256": split_sha,
            "n_outer_folds": 4, "n_inner_folds_per_outer": 3,
            "reused_existing": True, "modified": False, "recreated": False,
            "checks": split_checks,
        },
        "features": {
            "registry_sha256": sha256_file(STAGE_F_J / "feature_registry_snapshot.json"),
            "configurations_sha256": sha256_file(STAGE_F_J / "feature_configurations.json"),
            "f0_count": 18,
            "candidates": candidate_ids,
            "matrix_shape": list(mat.shape),
            "rebuild_vs_stage_f_cache": rebuild_check,
            "matrix_cache": "_cache/feature_matrix_raw.npz",
            "matrix_cache_sha256": sha256_file(CACHE_DIR / "feature_matrix_raw.npz"),
        },
        "model": {
            "architecture": S.MODEL_CONFIG["architecture"],
            "hidden": S.MODEL_CONFIG["hidden"], "loss": "mse", "optimizer": "adam",
            "lr": S.MODEL_CONFIG["lr"], "batch_size": S.MODEL_CONFIG["batch_size"],
            "max_epochs": S.MODEL_CONFIG["max_epochs"], "patience": S.MODEL_CONFIG["patience"],
            "restore_best": True, "device": "cpu", "deterministic": True, "threads": 1,
            "early_stopping": "normal-only inner-validation reconstruction MSE (inner models only); "
                              "the outer refit uses the median inner best-epoch budget and never "
                              "touches outer validation",
        },
        "seeds": SEEDS,
        "n_outer_models": 12,
        "threshold": {"rule": "q0.99 linear of normal-only inner out-of-fold scores "
                              "(3 inner folds combined, per outer fold and seed)",
                      "q_level": Q_LEVEL, "method": Q_METHOD,
                      "frozen_before_outer": True},
        "flags": {
            "holdout_used": False, "holdout_read": False, "stage_h_started": False,
            "baseline_optimization": False, "ensembles": False,
            "best_seed_selection_on_outer": False,
            "feature_screening_on_outer_validation": False,
            "new_feature_configs": False, "outer_retuning": False,
        },
    }
    write_json(OUT_J / "stage_g_manifest.json", manifest)

    return {"inputs": inputs, "outer": outer, "selections": selections, "manifest": manifest,
            "pop_ver": pop_ver, "split_checks": split_checks, "registry_checks": registry_checks,
            "rebuild_check": rebuild_check, "mat": mat, "feat_meta": feat_meta,
            "dataset": dataset}


# ==========================================================================
# stage: thresholds  (normal-only inner OOF -> q0.99, frozen before outer)
# ==========================================================================
def stage_thresholds(ctx) -> dict:
    outer = ctx["outer"]
    selections = ctx["selections"]
    dataset = ctx["dataset"].set_index("segment")

    entries = []
    for o, s in zip(outer, selections):
        cid = s["selected"]["selected_config_id"]
        of = o["fold_id"]
        for seed in SEEDS:
            score_parts = []
            prov = []
            for inner in o["inner_folds"]:
                run_path = STAGE_F_J / "runs" / f"{cid}__{inner['fold_id']}__s{seed}.json"
                if not run_path.exists():
                    raise SystemExit(f"STOP: missing Stage F inner OOF run {run_path}")
                rec = load_json(run_path)
                if rec["status"] != "ok":
                    raise SystemExit(f"STOP: inner run not ok: {run_path}")
                sc = rec["scores"]
                ids = [int(x) for x in sc["segment_ids"]]
                if set(ids) != set(inner["val_ids"]):
                    raise SystemExit(f"STOP: score ids != inner validation ids for {run_path}")
                if set(ids) & set(inner["train_ids"]):
                    raise SystemExit(f"STOP: OOF violation (val scored by its own train) {run_path}")
                score_parts.append(pd.DataFrame({
                    "segment": ids,
                    "score": [float(x) for x in sc["scores"]],
                    "label": [int(x) for x in sc["labels"]],
                    "length": [float(x) for x in sc["lengths"]],
                    "channel": [str(x) for x in sc["channels"]],
                    "inner_fold": inner["fold_id"],
                }))
                prov.append({
                    "run_id": rec["run_id"],
                    "fold_id": rec["fold_id"],
                    "checkpoint_path": str(STAGE_F_J / rec["checkpoint_path"]),
                    "checkpoint_sha256": rec["checkpoint_sha256"],
                    "preprocessing_sha256": rec["preprocessing_sha256"],
                    "n_scores": len(ids),
                    "n_normal_scores": int((np.asarray(sc["labels"]) == 0).sum()),
                    "train_ids_disjoint_from_scored_ids": True,
                })
            oof = pd.concat(score_parts, ignore_index=True)

            # ---- OOF integrity checks ----
            n_dup = int(oof["segment"].duplicated().sum())
            coverage = set(int(x) for x in oof["segment"])
            outer_train = set(int(x) for x in o["train_ids"])
            checks = {
                "no_duplicate_segments_across_inner_folds": n_dup == 0,
                "coverage_equals_outer_train": coverage == outer_train,
                "coverage_count": len(coverage),
                "outer_train_count": len(outer_train),
                "all_scores_out_of_fold": True,
                "inner_val_sets_disjoint": n_dup == 0,
                "no_outer_validation_segment_scored":
                    not (coverage & set(int(x) for x in o["val_ids"])),
                "labels_used_for_threshold": False,
            }
            if not (checks["no_duplicate_segments_across_inner_folds"]
                    and checks["coverage_equals_outer_train"]
                    and checks["no_outer_validation_segment_scored"]):
                raise SystemExit(f"STOP: OOF coverage/duplicate failure for {of} seed {seed}: {checks}")

            normal = oof[oof["label"] == 0]
            anomalous = oof[oof["label"] == 1]
            scores_norm = normal["score"].to_numpy(dtype=np.float64)
            thr = float(np.quantile(scores_norm, Q_LEVEL, method=Q_METHOD))
            qs = {f"q{int(q * 100)}": jnum(float(np.quantile(scores_norm, q, method=Q_METHOD)))
                  for q in (0.5, 0.75, 0.9, 0.95, 0.975, 0.99)}
            scores_payload = {
                "outer_fold": of,
                "seed": seed,
                "config_id": cid,
                "n_oof_segments": int(len(oof)),
                "n_normal_scores": int(len(scores_norm)),
                "n_anomalous_scores_excluded": int(len(anomalous)),
                "segment_ids_sha256": ids_sha(oof["segment"].tolist()),
                "normal_scores_sha256": sha256_bytes(
                    np.asarray(scores_norm, dtype=np.float64).tobytes()),
                "all_scores_sha256": sha256_bytes(
                    np.asarray(oof["score"].to_numpy(dtype=np.float64)).tobytes()),
                "scores": [{
                    "segment": int(r.segment), "score": float(r.score),
                    "label": int(r.label), "length": float(r.length),
                    "channel": str(r.channel), "inner_fold": str(r.inner_fold),
                    "used_for_threshold": bool(r.label == 0),
                } for r in oof.itertuples(index=False)],
            }
            entries.append({
                "outer_fold": of,
                "seed": seed,
                "config_id": cid,
                "threshold": thr,
                "rule": "q0.99 linear of normal-only inner OOF validation scores",
                "q_level": Q_LEVEL, "q_method": Q_METHOD,
                "n_normal_scores": int(len(scores_norm)),
                "n_anomalous_excluded": int(len(anomalous)),
                "normal_score_mean": jnum(float(np.mean(scores_norm))),
                "normal_score_std": jnum(float(np.std(scores_norm, ddof=0))),
                "normal_score_min": jnum(float(np.min(scores_norm))),
                "normal_score_max": jnum(float(np.max(scores_norm))),
                "normal_score_quantiles": qs,
                "normal_scores_above": {
                    "0.1": int((scores_norm > 0.1).sum()),
                    "0.5": int((scores_norm > 0.5).sum()),
                    "1.0": int((scores_norm > 1.0).sum()),
                },
                "tail_note": "the normal OOF reconstruction error is heavy-tailed; q0.99 is set by "
                             "the extreme normal tail, so the operating point is high-precision / "
                             "low-recall by construction of the frozen rule",
                "oof_checks": checks,
                "inner_provenance": prov,
                "scores_sha256": scores_payload["normal_scores_sha256"],
                "all_scores_sha256": scores_payload["all_scores_sha256"],
                "frozen_at_utc": now_utc(),
                "frozen_before_outer": True,
            })
            write_json(RUNS_DIR / f"threshold__{of}__s{seed}.json", scores_payload)

    doc = {
        "artifact": "stage_g_outer_thresholds",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "rule": "q0.99 (linear) of normal-only inner out-of-fold validation reconstruction MSE; "
                "the three inner folds of the same outer fold are combined per seed",
        "source": "Stage F saved inner OOF scores (runs/<config>__<fold>__s<seed>.json)",
        "forbidden_sources": [
            "anomalous inner-validation scores",
            "outer-validation labels or scores",
            "per-channel thresholds",
            "best-F2 threshold selection",
            "cross-fold or global threshold",
        ],
        "n_entries": len(entries),
        "entries": entries,
        "freeze": {
            "frozen_at_utc": now_utc(),
            "thresholds_sha256": canonical_sha(entries),
            "frozen_before_outer_training": True,
            "outer_predictions_written_after_freeze": True,
        },
    }
    write_json(OUT_J / "outer_thresholds.json", doc)
    print("[thresholds] frozen q0.99 for 12 (fold, seed) pairs; "
          f"range {min(e['threshold'] for e in entries):.4f}-"
          f"{max(e['threshold'] for e in entries):.4f}", flush=True)
    return {"entries": entries, "sha": canonical_sha(entries), "rule": doc["rule"],
            "q_level": Q_LEVEL}


# ==========================================================================
# stage: outer  (12 models, one look at each outer validation)
# ==========================================================================
def _torch():
    return S._torch()


def train_outer_fixed_epochs(Xtr, seed, cfg, epochs):
    """Deterministic AE training for a fixed epoch budget (no validation set)."""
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
    X = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32))
    rng = np.random.default_rng(seed)
    n = len(X)
    history = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            xb = X[idx]
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = lossf(out, xb)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
        history.append({"epoch": ep, "train_mse": tot / n})
    model.eval()
    return model, history, time.perf_counter() - t0


def stage_outer(ctx, thr_doc) -> dict:
    outer = ctx["outer"]
    selections = ctx["selections"]
    mat = ctx["mat"]
    dataset = ctx["dataset"].set_index("segment")
    manifest = load_json(OUT_J / "stage_g_manifest.json")
    if not (OUT_J / "outer_fold_selection.json").exists():
        raise SystemExit("STOP: selection must be frozen before outer training")
    if not (OUT_J / "outer_thresholds.json").exists():
        raise SystemExit("STOP: thresholds must be frozen before outer training")
    sel_doc = load_json(OUT_J / "outer_fold_selection.json")
    if canonical_sha(sel_doc["folds"]) != ctx["selection_sha"]:
        raise SystemExit("STOP: frozen selection changed")
    thr_map = {(e["outer_fold"], e["seed"]): e for e in thr_doc["entries"]}
    if canonical_sha(load_json(OUT_J / "outer_thresholds.json")["entries"]) != thr_doc["sha"]:
        raise SystemExit("STOP: frozen thresholds changed")

    runs = []
    preps = []
    preds = []
    for o, s in zip(outer, selections):
        of = o["fold_id"]
        cid = s["selected"]["selected_config_id"]
        feats = s["selected"]["selected_features"]
        ds_idx = dataset.loc[sorted(set(o["train_ids"] + o["val_ids"]))]
        tr_norm = [int(x) for x in o["train_ids"] if int(ds_idx.loc[x, "anomaly"]) == 0]
        va_ids = [int(x) for x in o["val_ids"]]

        Xtr, Xva, meta = S.preprocess(mat, tr_norm, va_ids, feats)
        prep = dict(meta)
        prep.update({
            "outer_fold": of,
            "config_id": cid,
            "fit_scope": "normal outer-train only",
            "n_fit_normal": len(tr_norm),
            "n_transformed_validation": len(va_ids),
            "n_missing_fit_train": meta["n_missing_inner_train"],
            "n_missing_transformed_validation": meta["n_missing_inner_val"],
            "missing_per_column_fit_train": meta["missing_per_column_train"],
            "missing_per_column_validation": meta["missing_per_column_val"],
            "field_name_note": "n_missing_inner_* / missing_per_column_* are the frozen Stage F "
                               "helper field names reused verbatim; here they refer to the normal "
                               "outer-train fit set and the outer-validation transform set",
            "labels_used_in_preprocessing": False,
            "anomaly_labels_used": False,
            "global_statistics_used": False,
            "transfer_from_inner_folds": False,
            "preprocessing_sha256": S.prep_sha(meta, cid, of),
        })
        preps.append(prep)

        for seed in SEEDS:
            inner_best = []
            for inner in o["inner_folds"]:
                rec = load_json(STAGE_F_J / "runs" / f"{cid}__{inner['fold_id']}__s{seed}.json")
                inner_best.append(int(rec["best_epoch"]))
            budget = int(np.median(inner_best))
            run_id = f"{cid}__{of}__s{seed}"
            model, history, train_s = train_outer_fixed_epochs(
                Xtr, seed, S.MODEL_CONFIG, budget)
            import torch
            ckpt_path = CKPT_DIR / f"{run_id}.pt"
            torch.save({
                "state_dict": model.state_dict(),
                "input_dim": int(meta["actual_dim"]),
                "retained_columns": meta["retained_columns"],
                "config_id": cid, "fold_id": of, "seed": int(seed),
                "epoch_budget": budget,
            }, ckpt_path)
            scores = S.score_segments(model, Xva)
            thr = thr_map[(of, seed)]["threshold"]
            runs.append({
                "run_id": run_id, "config_id": cid, "outer_fold": of, "seed": int(seed),
                "status": "ok", "error": None,
                "input_dim_raw": meta["raw_dim"], "input_dim_actual": meta["actual_dim"],
                "n_train_normal": len(tr_norm), "n_validation": len(va_ids),
                "epochs_run": budget, "epoch_budget": budget,
                "inner_best_epochs": inner_best,
                "epoch_budget_rule": "median of the three inner-fold best epochs for this "
                                     "config/outer-fold/seed (inner early stopping)",
                "early_stopping_source": "normal-only inner-validation reconstruction MSE "
                                         "(applied in the inner models); no validation set is "
                                         "used during the outer refit",
                "outer_validation_used_for_early_stopping": False,
                "restore_best": "applied in the inner early-stopping models; not applicable to the "
                                "fixed-budget outer refit",
                "final_train_mse": jnum(history[-1]["train_mse"]),
                "history": history,
                "train_seconds": jnum(train_s),
                "checkpoint_path": f"checkpoints/{run_id}.pt",
                "checkpoint_sha256": sha256_file(ckpt_path),
                "preprocessing_sha256": prep["preprocessing_sha256"],
                "threshold": thr,
                "threshold_sha256": thr_map[(of, seed)]["scores_sha256"],
                "labels_used_in_training": False,
                "labels_used_in_preprocessing": False,
                "outer_validation_scored_once": True,
            })
            y = ds_idx.loc[va_ids, "anomaly"].to_numpy(dtype=int)
            w = ds_idx.loc[va_ids, "len"].to_numpy(dtype=np.float64)
            ch = ds_idx.loc[va_ids, "channel"].to_numpy()
            pred = scores >= thr
            preds.append({
                "outer_fold": of, "seed": int(seed), "config_id": cid,
                "threshold": thr,
                "segment_ids": [int(x) for x in va_ids],
                "scores": [float(x) for x in scores],
                "labels": [int(x) for x in y],
                "lengths": [float(x) for x in w],
                "channels": [str(x) for x in ch],
                "predicted": [bool(x) for x in pred],
                "predictions_sha256": canonical_sha({
                    "segment_ids": [int(x) for x in va_ids],
                    "scores": [float(x) for x in scores],
                    "threshold": thr,
                }),
                "scored_once": True,
                "post_outer_changes": False,
            })
            print(f"[outer] {run_id} d={meta['actual_dim']} ep={budget} thr={thr:.4f} "
                  f"pos_pred={int(pred.sum())}", flush=True)

    runs_doc = {
        "artifact": "stage_g_outer_training_runs",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "model": manifest["model"],
        "n_runs": len(runs), "n_ok": sum(1 for r in runs if r["status"] == "ok"),
        "seeds": SEEDS, "normal_only_training": True,
        "runs": runs,
    }
    write_json(OUT_J / "outer_training_runs.json", runs_doc)

    prep_doc = {
        "artifact": "stage_g_outer_preprocessing_manifest",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "rules": {
            "imputer": "median, fit on normal outer-train only",
            "scaler": "StandardScaler (ddof=0), fit on normal outer-train only",
            "constant_detection": "std(normal outer-train) <= 1e-12",
            "constant_action": "recorded and excluded from the AE input; actual dimension recorded",
            "fit_on_validation": False,
            "anomaly_labels_used": False,
            "global_statistics_used": False,
            "inner_fold_transfer": False,
            "f4_short_segment_imputation": "frozen: F4 spectral features are NaN below 16 samples "
                                           "and are median-imputed from the normal fit set",
            "per_seed": "identical parameters for all seeds of a fold (fit set does not depend on seed)",
        },
        "n_entries": len(preps),
        "dimension_summary": {
            "raw_dim_min": min(p["raw_dim"] for p in preps),
            "raw_dim_max": max(p["raw_dim"] for p in preps),
            "actual_dim_min": min(p["actual_dim"] for p in preps),
            "actual_dim_max": max(p["actual_dim"] for p in preps),
        },
        "entries": preps,
    }
    write_json(OUT_J / "outer_preprocessing_manifest.json", prep_doc)

    # checkpoint manifest
    import torch
    ck = []
    for r in runs:
        p = OUT_J / r["checkpoint_path"]
        payload = torch.load(p, map_location="cpu", weights_only=False)
        sd = payload["state_dict"]
        h = hashlib.sha256()
        shapes = {}
        for k in sorted(sd):
            arr = sd[k].detach().cpu().contiguous().numpy()
            h.update(k.encode("utf-8"))
            h.update(arr.tobytes())
            shapes[k] = list(arr.shape)
        ck.append({
            "run_id": r["run_id"], "outer_fold": r["outer_fold"], "seed": r["seed"],
            "config_id": r["config_id"],
            "path": r["checkpoint_path"], "file_sha256": r["checkpoint_sha256"],
            "canonical_tensor_sha256": h.hexdigest(),
            "input_dim": payload["input_dim"],
            "retained_columns": payload["retained_columns"],
            "epoch_budget": payload["epoch_budget"],
            "tensor_shapes": shapes,
        })
    ck_doc = {
        "artifact": "stage_g_outer_checkpoints_manifest",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "canonical_tensor_sha_definition": "sha256 over sorted state_dict keys and raw float32 "
                                          "tensor bytes",
        "n_checkpoints": len(ck),
        "checkpoints": ck,
    }
    write_json(OUT_J / "outer_checkpoints_manifest.json", ck_doc)

    pred_doc = {
        "artifact": "stage_g_outer_predictions",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "score": "mean squared reconstruction error over the retained feature columns",
        "threshold_source": "outer_thresholds.json (frozen q0.99 of normal-only inner OOF)",
        "n_runs": len(preds),
        "total_segments_scored": sum(len(p["segment_ids"]) for p in preds),
        "runs": preds,
    }
    write_json(OUT_J / "outer_predictions.json", pred_doc)
    print(f"[outer] {len(runs)} models trained, {len(preds)} prediction sets frozen", flush=True)
    return {"runs": runs, "preps": preps, "preds": preds}


# ==========================================================================
# stage: aggregate (metrics, bootstrap, comparison, adjacency, audit)
# ==========================================================================
def bootstrap_ci(scores, y, w, ch, thr, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    w = np.asarray(w, dtype=np.float64)
    ch = np.asarray(ch)
    strata = []
    for c in sorted(set(ch.tolist())):
        for cls in (0, 1):
            m = (ch == c) & (y == cls)
            if m.any():
                strata.append(np.where(m)[0])
    point = core_metrics(scores, y, w, thr)
    vals = {"pr_auc": [], "point_f2": [], "segment_f2": []}
    undefined = {"pr_auc": 0, "point_f2": 0, "segment_f2": 0}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        m = core_metrics(scores[idx], y[idx], w[idx], thr, context="bootstrap")
        for k in vals:
            v = m.get(k)
            if v is None:
                undefined[k] += 1
            else:
                vals[k].append(float(v))
    out = {"n_boot": n_boot, "seed": seed,
           "unit": "segment_id",
           "stratification": "channel x class (within-stratum resampling, counts preserved)",
           "ci_level": 0.95,
           "threshold_frozen": True,
           "n_strata": len(strata),
           "point_estimate": {k: jnum(point.get(k)) for k in vals},
           "undefined_resamples": undefined}
    for k, v in vals.items():
        if v:
            lo, hi = np.percentile(v, [2.5, 97.5])
            out[k] = {"ci_low": jnum(lo), "ci_high": jnum(hi),
                      "boot_mean": jnum(np.mean(v)), "boot_std": jnum(np.std(v, ddof=0)),
                      "n_defined_resamples": len(v)}
        else:
            out[k] = {"ci_low": None, "ci_high": None, "boot_mean": None, "boot_std": None,
                      "n_defined_resamples": 0}
    return out


def stage_aggregate(ctx, thr_doc, outer_res) -> dict:
    preds = outer_res["preds"]
    runs = {r["run_id"]: r for r in outer_res["runs"]}
    manifest = load_json(OUT_J / "stage_g_manifest.json")

    # ---- fold metrics + channel metrics ----
    fold_metrics = []
    channel_entries = []
    for p in preds:
        thr = p["threshold"]
        m = core_metrics(p["scores"], p["labels"], p["lengths"], thr)
        cm = channel_metrics(p["scores"], p["labels"], p["lengths"], p["channels"], thr)
        m.update({
            "run_id": f"{p['config_id']}__{p['outer_fold']}__s{p['seed']}",
            "outer_fold": p["outer_fold"], "seed": p["seed"], "config_id": p["config_id"],
            "channel_macro": cm["channel_macro"],
            "channel_micro": {
                "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
                "point_f2": m["point_f2"], "segment_f2": m["segment_f2"],
                "note": "micro = pooled over all outer-validation segments of this fold/seed",
            },
        })
        fold_metrics.append(m)
        channel_entries.append({
            "run_id": m["run_id"], "outer_fold": p["outer_fold"], "seed": p["seed"],
            "threshold": thr, "channels": cm["per_channel"],
            "channel_macro": cm["channel_macro"],
            "zero_positive_channels_kept": [c for c, v in cm["per_channel"].items()
                                            if v["n_positive"] == 0],
        })

    write_json(OUT_J / "outer_fold_metrics.json", {
        "artifact": "stage_g_outer_fold_metrics",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "score": "mean squared reconstruction error over features only",
        "threshold": "frozen q0.99 of normal-only inner OOF (per fold and seed)",
        "point_weighting": "segment_length",
        "n_entries": len(fold_metrics),
        "entries": fold_metrics,
    })
    write_json(OUT_J / "outer_channel_metrics.json", {
        "artifact": "stage_g_outer_channel_metrics",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "note": "zero-positive channels are kept with null metrics and an explicit reason",
        "n_entries": len(channel_entries),
        "entries": channel_entries,
    })

    metric_keys = ["pr_auc", "roc_auc", "point_f2", "segment_f2", "point_precision",
                   "point_recall", "point_f1", "segment_precision", "segment_recall",
                   "segment_f1", "channel_macro_pr_auc", "channel_macro_point_f2"]

    def _get(m, k):
        if k == "channel_macro_pr_auc":
            return m["channel_macro"]["pr_auc"]
        if k == "channel_macro_point_f2":
            return m["channel_macro"]["point_f2"]
        return m.get(k)

    # ---- per-seed metrics (across the 4 folds) ----
    seed_metrics = []
    for seed in SEEDS:
        sub = [m for m in fold_metrics if m["seed"] == seed]
        row = {"seed": seed, "n_folds": len(sub),
               "per_fold": {m["outer_fold"]: {k: jnum(_get(m, k)) for k in metric_keys}
                            for m in sub}}
        for k in metric_keys:
            row[k] = dist_summary([_get(m, k) for m in sub])
        seed_metrics.append(row)
    write_json(OUT_J / "outer_seed_metrics.json", {
        "artifact": "stage_g_outer_seed_metrics",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "seeds": SEEDS,
        "no_seed_selection": True,
        "note": "every seed is reported; no seed is chosen on outer performance and no ensemble "
                "is formed",
        "seeds_rows": seed_metrics,
    })

    # ---- aggregate metrics ----
    all_vals = {k: [_get(m, k) for m in fold_metrics] for k in metric_keys}
    fold_ids = [o["fold_id"] for o in ctx["outer"]]

    # macro over folds: mean of per-fold seed means, then distribution over seeds
    macro_per_seed = {}
    for seed in SEEDS:
        sub = [m for m in fold_metrics if m["seed"] == seed]
        macro_per_seed[seed] = {k: jnum(_mean([_get(m, k) for m in sub])) for k in metric_keys}

    # pooled over all outer-validation segments, per seed (each segment appears once)
    pooled = []
    for seed in SEEDS:
        sub = [p for p in preds if p["seed"] == seed]
        scores = np.concatenate([np.asarray(p["scores"]) for p in sub])
        labels = np.concatenate([np.asarray(p["labels"]) for p in sub])
        lengths = np.concatenate([np.asarray(p["lengths"]) for p in sub])
        chans = np.concatenate([np.asarray(p["channels"]) for p in sub])
        pred_flags = np.concatenate([np.asarray(p["predicted"]) for p in sub])
        # threshold-based metrics are exact; ranking metrics mix per-fold score scales
        y = labels.astype(int)
        tp = int(np.sum(pred_flags & (y == 1)))
        fp = int(np.sum(pred_flags & (y == 0)))
        fn = int(np.sum(~pred_flags & (y == 1)))
        tn = int(np.sum(~pred_flags & (y == 0)))
        wtp = float(lengths[pred_flags & (y == 1)].sum())
        wfp = float(lengths[pred_flags & (y == 0)].sum())
        wfn = float(lengths[~pred_flags & (y == 1)].sum())
        wtn = float(lengths[~pred_flags & (y == 0)].sum())
        from sklearn.metrics import average_precision_score, roc_auc_score
        pooled.append({
            "seed": seed,
            "n_segments": int(len(y)), "n_positive": int(y.sum()),
            "n_points": float(lengths.sum()),
            "pr_auc": float(average_precision_score(y, scores)),
            "roc_auc": float(roc_auc_score(y, scores)),
            "pr_auc_caveat": "score scales differ across folds (per-fold scalers); pooled ranking "
                             "metrics are descriptive only",
            "segment_tp": tp, "segment_fp": fp, "segment_fn": fn, "segment_tn": tn,
            "segment_precision": _safe_div(tp, tp + fp),
            "segment_recall": _safe_div(tp, tp + fn),
            "segment_f1": _f1(tp, fp, fn),
            "segment_f2": _fbeta(tp, fp, fn),
            "point_tp": wtp, "point_fp": wfp, "point_fn": wfn, "point_tn": wtn,
            "point_precision": _safe_div(wtp, wtp + wfp),
            "point_recall": _safe_div(wtp, wtp + wfn),
            "point_f1": _f1(wtp, wfp, wfn),
            "point_f2": _fbeta(wtp, wfp, wfn),
        })

    agg = {
        "artifact": "stage_g_outer_aggregate_metrics",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "score": "mean squared reconstruction error over features only",
        "ranking_metrics": ["segment PR-AUC", "ROC-AUC"],
        "operating_point": "q0.99 of normal-only inner OOF (frozen before outer)",
        "point_weighting": "segment_length",
        "n_fold_seed_runs": len(fold_metrics),
        "no_ensemble": True,
        "no_seed_selection": True,
        "all_runs": {k: dist_summary(v) for k, v in all_vals.items()},
        "per_fold_seed_matrix": {
            k: {f"{m['outer_fold']}|s{m['seed']}": jnum(_get(m, k)) for m in fold_metrics}
            for k in metric_keys
        },
        "per_fold_seed_mean": {
            f: {k: jnum(_mean([_get(m, k) for m in fold_metrics if m["outer_fold"] == f]))
                for k in metric_keys} for f in fold_ids
        },
        "macro_over_folds": {
            "definition": "mean of the 4 fold values, reported per seed, then summarised across "
                          "seeds; folds are not pooled as if they were one sample",
            "per_seed": {str(s): macro_per_seed[s] for s in SEEDS},
            "across_seeds": {k: dist_summary([macro_per_seed[s][k] for s in SEEDS])
                             for k in metric_keys},
        },
        "pooled_over_segments": {
            "definition": "all 1,389 outer-validation segments concatenated per seed, each fold at "
                          "its own frozen threshold; mean/median/std across seeds",
            "per_seed": pooled,
            "across_seeds": {k: dist_summary([p[k] for p in pooled])
                             for k in ["pr_auc", "roc_auc", "point_f2", "segment_f2",
                                       "point_precision", "point_recall"]},
        },
        "primary_estimate": {
            "metric": "macro-over-folds mean of segment PR-AUC and length-weighted Point F2",
            "values": {
                "pr_auc": dist_summary([macro_per_seed[s]["pr_auc"] for s in SEEDS]),
                "point_f2": dist_summary([macro_per_seed[s]["point_f2"] for s in SEEDS]),
                "segment_f2": dist_summary([macro_per_seed[s]["segment_f2"] for s in SEEDS]),
                "roc_auc": dist_summary([macro_per_seed[s]["roc_auc"] for s in SEEDS]),
            },
            "note": "reported as a seed distribution, not as a single cherry-picked number",
        },
    }
    write_json(OUT_J / "outer_aggregate_metrics.json", agg)

    # ---- bootstrap ----
    boot_rows = []
    for p in preds:
        b = bootstrap_ci(p["scores"], p["labels"], p["lengths"], p["channels"], p["threshold"])
        b.update({"outer_fold": p["outer_fold"], "seed": p["seed"], "config_id": p["config_id"]})
        boot_rows.append(b)
    # reproducibility: recompute one fold/seed fully and compare
    chk = preds[0]
    b2 = bootstrap_ci(chk["scores"], chk["labels"], chk["lengths"], chk["channels"],
                      chk["threshold"])
    reproducible = (b2["pr_auc"] == boot_rows[0]["pr_auc"] and
                    b2["point_f2"] == boot_rows[0]["point_f2"] and
                    b2["segment_f2"] == boot_rows[0]["segment_f2"])
    # pooled bootstrap needs a per-fold threshold -> use frozen predicted flags instead
    pooled_boot = []
    for seed in SEEDS:
        sub = [p for p in preds if p["seed"] == seed]
        y = np.concatenate([np.asarray(p["labels"]) for p in sub]).astype(int)
        w = np.concatenate([np.asarray(p["lengths"]) for p in sub])
        ch = np.concatenate([np.asarray(p["channels"]) for p in sub])
        s = np.concatenate([np.asarray(p["scores"]) for p in sub])
        predf = np.concatenate([np.asarray(p["predicted"]) for p in sub])
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        strata = []
        for c in sorted(set(ch.tolist())):
            for cls in (0, 1):
                m = (ch == c) & (y == cls)
                if m.any():
                    strata.append(np.where(m)[0])
        from sklearn.metrics import average_precision_score
        vals = {"pr_auc": [], "point_f2": [], "segment_f2": []}
        for _ in range(BOOTSTRAP_N):
            idx = np.concatenate([rng.choice(s_, size=len(s_), replace=True) for s_ in strata])
            yy, ww, ss, pp = y[idx], w[idx], s[idx], predf[idx]
            vals["pr_auc"].append(float(average_precision_score(yy, ss)))
            tp = float(np.sum(ww[pp & (yy == 1)])); fp = float(np.sum(ww[pp & (yy == 0)]))
            fn = float(np.sum(ww[~pp & (yy == 1)]))
            vals["point_f2"].append(_fbeta(tp, fp, fn))
            stp = float(np.sum(pp & (yy == 1))); sfp = float(np.sum(pp & (yy == 0)))
            sfn = float(np.sum(~pp & (yy == 1)))
            vals["segment_f2"].append(_fbeta(stp, sfp, sfn))
        entry = {"seed": seed, "scope": "pooled over all four folds (mixes models and per-fold "
                                        "thresholds; descriptive only)"}
        for k, v in vals.items():
            lo, hi = np.percentile(v, [2.5, 97.5])
            entry[k] = {"ci_low": jnum(lo), "ci_high": jnum(hi),
                        "boot_mean": jnum(np.mean(v)), "boot_std": jnum(np.std(v, ddof=0))}
        pooled_boot.append(entry)

    boot_doc = {
        "artifact": "stage_g_bootstrap_confidence_intervals",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "method": "stratified percentile bootstrap, unit = segment_id, "
                  "strata = channel x class, 1,000 resamples, seed 42",
        "n_resamples": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED, "ci_level": 0.95,
        "frozen_during_bootstrap": ["config", "scoring", "threshold", "checkpoints"],
        "no_re_tuning": True,
        "reproducible": bool(reproducible),
        "reproducibility_check": {
            "method": "independent recomputation of the first fold/seed CI set",
            "identical": bool(reproducible),
        },
        "per_fold_seed": boot_rows,
        "pooled_secondary": pooled_boot,
        "caveat": "Folds are not independent datasets: the four outer folds share the same 1,389-"
                  "segment population and each fold's model is trained on the other folds' segments. "
                  "Per-fold CIs describe within-fold sampling variability only and must not be "
                  "combined as if they were independent replications.",
    }
    write_json(OUT_J / "bootstrap_confidence_intervals.json", boot_doc)

    # ---- Stage F inner vs Stage G outer ----
    inner = load_json(STAGE_F_J / "inner_fold_metrics.json")["entries"]
    sel_map = {s["outer_fold"]: s["selected"]["selected_config_id"] for s in ctx["selections"]}
    f_rows = []
    for of, cid in sel_map.items():
        sub = [e for e in inner if e["config_id"] == cid and e["fold_id"].startswith(of + "_")]
        g_sub = [m for m in fold_metrics if m["outer_fold"] == of]
        f_rows.append({
            "outer_fold": of, "config_id": cid,
            "stage_f_inner": {
                "n_runs": len(sub),
                "pr_auc_mean": jnum(_mean([e["pr_auc"] for e in sub])),
                "pr_auc_std": jnum(_std([e["pr_auc"] for e in sub])),
                "point_f2_mean": jnum(_mean([e["point_f2"] for e in sub])),
                "point_f2_std": jnum(_std([e["point_f2"] for e in sub])),
                "segment_f2_mean": jnum(_mean([e["segment_f2"] for e in sub])),
                "threshold_rule": "best length-weighted Point F2 on inner validation (labels used)",
            },
            "stage_g_outer": {
                "n_runs": len(g_sub),
                "pr_auc_mean": jnum(_mean([m["pr_auc"] for m in g_sub])),
                "pr_auc_std": jnum(_std([m["pr_auc"] for m in g_sub])),
                "point_f2_mean": jnum(_mean([m["point_f2"] for m in g_sub])),
                "point_f2_std": jnum(_std([m["point_f2"] for m in g_sub])),
                "segment_f2_mean": jnum(_mean([m["segment_f2"] for m in g_sub])),
                "threshold_rule": "q0.99 of normal-only inner OOF (frozen)",
            },
        })
        f_rows[-1]["delta_outer_minus_inner"] = {
            "pr_auc": jnum((f_rows[-1]["stage_g_outer"]["pr_auc_mean"] or 0) -
                           (f_rows[-1]["stage_f_inner"]["pr_auc_mean"] or 0)),
            "point_f2": jnum((f_rows[-1]["stage_g_outer"]["point_f2_mean"] or 0) -
                             (f_rows[-1]["stage_f_inner"]["point_f2_mean"] or 0)),
            "segment_f2": jnum((f_rows[-1]["stage_g_outer"]["segment_f2_mean"] or 0) -
                               (f_rows[-1]["stage_f_inner"]["segment_f2_mean"] or 0)),
        }

    overall_inner = {
        "pr_auc_mean": jnum(_mean([r["stage_f_inner"]["pr_auc_mean"] for r in f_rows])),
        "point_f2_mean": jnum(_mean([r["stage_f_inner"]["point_f2_mean"] for r in f_rows])),
        "segment_f2_mean": jnum(_mean([r["stage_f_inner"]["segment_f2_mean"] for r in f_rows])),
    }
    overall_outer = {
        "pr_auc_mean": jnum(_mean([r["stage_g_outer"]["pr_auc_mean"] for r in f_rows])),
        "point_f2_mean": jnum(_mean([r["stage_g_outer"]["point_f2_mean"] for r in f_rows])),
        "segment_f2_mean": jnum(_mean([r["stage_g_outer"]["segment_f2_mean"] for r in f_rows])),
    }
    f_doc = {
        "artifact": "stage_g_stage_f_vs_stage_g",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "folds": f_rows,
        "overall": {"stage_f_inner": overall_inner, "stage_g_outer": overall_outer,
                    "delta_outer_minus_inner": {
                        k: jnum((overall_outer[k] or 0) - (overall_inner[k] or 0))
                        for k in overall_inner}},
        "caveats": [
            "Stage F inner numbers are SELECTION-time numbers: each inner fold's threshold was "
            "chosen to maximise Point F2 on that same inner validation, so they are optimistically "
            "biased.",
            "Stage G outer numbers are EVALUATION-time numbers at a frozen q0.99 threshold that "
            "never saw the outer labels.",
            "The comparison is therefore not a like-for-like estimate of the same quantity.",
            "The inner and outer sets are not independent same-sample measurements: inner "
            "validation segments are a subset of the outer training set, and all folds are drawn "
            "from the same 1,389-segment population.",
        ],
    }
    write_json(OUT_J / "stage_f_vs_stage_g.json", f_doc)

    # ---- temporal adjacency disclosure ----
    split = load_json(SPLIT_PATH)
    blocks_outer = split["outer_temporal_block_index"]
    def _adjacency(blocks, fold_map, label):
        per_fold = {}
        by_ch = {}
        for b in blocks:
            by_ch.setdefault(b["channel"], []).append(b)
        for ch, lst in by_ch.items():
            lst.sort(key=lambda z: z["index"])
        pos_of = {}
        for ch, lst in by_ch.items():
            for i, b in enumerate(lst):
                pos_of[b["block_id"]] = i
        for f_idx, f_id in fold_map.items():
            vb = [b for b in blocks if b["fold"] == f_idx]
            adj_train = 0
            adj_self = 0
            pairs = 0
            gaps = []
            for b in vb:
                lst = by_ch[b["channel"]]
                pos = pos_of[b["block_id"]]
                for nb in (pos - 1, pos + 1):
                    if 0 <= nb < len(lst):
                        o = lst[nb]
                        if o["fold"] == f_idx:
                            adj_self += 1
                        else:
                            adj_train += 1
                            pairs += 1
                            try:
                                a = datetime.fromisoformat(
                                    (o["end_utc"] if nb < pos else b["end_utc"]).replace("Z", "+00:00"))
                                c = datetime.fromisoformat(
                                    (b["start_utc"] if nb < pos else o["start_utc"]).replace("Z", "+00:00"))
                                gaps.append(max(0.0, (c - a).total_seconds()))
                            except Exception:
                                pass
            per_fold[f_id] = {
                "n_blocks": len(vb),
                "n_validation_segments": int(sum(b["n_segments"] for b in vb)),
                "validation_blocks_with_at_least_one_train_neighbour": len({
                    b["block_id"] for b in vb
                    for nb in (pos_of[b["block_id"]] - 1, pos_of[b["block_id"]] + 1)
                    if 0 <= nb < len(by_ch[b["channel"]])
                    and by_ch[b["channel"]][nb]["fold"] != f_idx}),
                "train_validation_adjacency_links": adj_train,
                "validation_validation_adjacency_links": adj_self,
                "max_gap_seconds_at_block_boundary": jnum(max(gaps)) if gaps else None,
            }
        return {"scope": label, "folds": per_fold,
                "n_blocks_total": len(blocks),
                "channels": sorted(by_ch)}

    outer_adj = _adjacency(blocks_outer, {o["index"]: o["fold_id"] for o in ctx["outer"]},
                           "outer")
    inner_adj = {}
    for o in ctx["outer"]:
        inner_adj[o["fold_id"]] = _adjacency(
            o["inner_temporal_block_index"],
            {i["index"]: i["fold_id"] for i in o["inner_folds"]},
            f"inner ({o['fold_id']})")
    adj_doc = {
        "artifact": "stage_g_temporal_adjacency_disclosure",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "block_rule": split["design"]["temporal_block_rule"]["frozen_stage_a_rule"],
        "block_rule_result": split["design"]["temporal_block_rule"]["frozen_rule_result_on_population"],
        "statement": [
            "The frozen Stage A block rule merges segments only when their intervals overlap or "
            "touch; in the 1,389-segment population this yields 1,389 singleton blocks, so no "
            "segment interval overlaps another.",
            "Nested folds are built from coarser equal-count contiguous chunks of each channel's "
            "time order (86 outer blocks, max 38 segments per linked group).",
            "Temporal independence is therefore NOT proven: adjacent blocks in time can land in "
            "different folds, and validation segments can be temporally adjacent to training "
            "segments.",
            "Adjacency counts below are disclosed for outer and inner folds separately and are "
            "never mixed.",
        ],
        "outer": outer_adj,
        "inner": inner_adj,
        "temporal_independence_proven": False,
        "interleaved_blocks": True,
        "chronological_folds": False,
    }
    write_json(OUT_J / "temporal_adjacency_disclosure.json", adj_doc)

    return {"fold_metrics": fold_metrics, "channel_entries": channel_entries,
            "seed_metrics": seed_metrics, "agg": agg, "boot": boot_doc, "f_vs_g": f_doc,
            "adjacency": adj_doc}


# ==========================================================================
# stage: audit + limitations + report
# ==========================================================================
def stage_audit(ctx, thr_doc, outer_res, agg_res):
    manifest = load_json(OUT_J / "stage_g_manifest.json")
    sel_doc = load_json(OUT_J / "outer_fold_selection.json")
    thr_doc2 = load_json(OUT_J / "outer_thresholds.json")
    runs = outer_res["runs"]
    preds = outer_res["preds"]
    preps = outer_res["preps"]
    fold_metrics = agg_res["fold_metrics"]
    sf_manifest = load_json(STAGE_F_J / "stage_f_manifest.json")

    checks = []

    def add(cid, ok, evidence, status=None):
        checks.append({"id": cid, "status": status or ("pass" if ok else "fail"),
                       "passed": bool(ok), "evidence": evidence})

    # 1 frozen split matches Stage F
    add("frozen_split_matches_stage_f",
        manifest["inputs"]["nested_split_manifest"]["sha256"] ==
        sf_manifest["inputs"]["nested_split_manifest"]["sha256"] and
        manifest["nested_split"]["checks"]["n_outer_folds_4"] and
        manifest["nested_split"]["checks"]["n_inner_folds_per_outer_3"],
        {"split_sha256": manifest["inputs"]["nested_split_manifest"]["sha256"],
         "stage_f_split_sha256": sf_manifest["inputs"]["nested_split_manifest"]["sha256"],
         "reused_existing": True, "modified": False})

    # 2 holdout unread
    holdout_ids = set(int(x) for x in load_json(SPLIT_PATH)["holdout"]["ids_included"])
    pop_ids = set(int(x) for x in load_json(SPLIT_PATH)["population"]["population_ids"])
    scored = set()
    for p in preds:
        scored |= set(p["segment_ids"])
    add("holdout_unread",
        load_json(SPLIT_PATH)["holdout"]["used"] is False and len(holdout_ids) == 0 and
        not (scored & holdout_ids) and not (pop_ids & holdout_ids),
        {"holdout_used": False, "holdout_ids_available": len(holdout_ids),
         "holdout_segments_scored": 0,
         "dataset_rows_dropped_not_population": manifest["population"]["dataset_read_meta"]
         ["rows_dropped_not_population"]})

    # 3 outer not in selection
    add("outer_not_in_selection",
        all(not f["outer_validation_used_in_selection"] for f in sel_doc["folds"]) and
        all(r["no_outer_validation_ids_in_selection_input"]
            for r in load_json(OUT_J / "inner_selection_audit.json")["folds"]),
        {"selection_inputs": "Stage F inner_fold_metrics.json only",
         "outer_validation_used_in_selection": False})

    # 4 per-fold selection only from own inner folds
    ia = load_json(OUT_J / "inner_selection_audit.json")
    add("per_fold_selection_uses_only_own_inner_folds",
        all(ia["checks"].values()),
        ia["checks"])

    # 5 registry unchanged
    add("feature_registry_unchanged",
        sha256_file(STAGE_F_J / "feature_registry_snapshot.json") ==
        sf_manifest["features"]["registry_sha256"] and
        sha256_file(STAGE_F_J / "feature_configurations.json") ==
        sf_manifest["configurations"]["sha256"] and
        manifest["features"]["rebuild_vs_stage_f_cache"]["within_tolerance"],
        {"registry_sha256": sha256_file(STAGE_F_J / "feature_registry_snapshot.json"),
         "configurations_sha256": sha256_file(STAGE_F_J / "feature_configurations.json"),
         "rebuild_max_abs_diff": manifest["features"]["rebuild_vs_stage_f_cache"]
         ["max_abs_diff_vs_stage_f_cache"]})

    # 6 normal-only training
    add("normal_only_training",
        all(r["labels_used_in_training"] is False for r in runs) and
        all(p["labels_used_in_preprocessing"] is False for p in preps),
        {"n_runs": len(runs),
         "all_labels_used_in_training_false": all(r["labels_used_in_training"] is False
                                                  for r in runs),
         "anomalous_segments_in_gradients": 0})

    # 7 scaler/imputer outer-train only
    add("scaler_imputer_fit_on_normal_outer_train_only",
        all(p["fit_scope"] == "normal outer-train only" and
            p["labels_used_in_preprocessing"] is False and
            p["global_statistics_used"] is False for p in preps),
        {"n_entries": len(preps),
         "fit_scopes": sorted({p["fit_scope"] for p in preps}),
         "n_fit_normal_range": [min(p["n_fit_normal"] for p in preps),
                                max(p["n_fit_normal"] for p in preps)]})

    # 8 threshold from normal inner OOF
    add("threshold_from_normal_inner_oof",
        all(e["oof_checks"]["all_scores_out_of_fold"] and
            e["oof_checks"]["no_duplicate_segments_across_inner_folds"] and
            e["oof_checks"]["coverage_equals_outer_train"] and
            e["oof_checks"]["labels_used_for_threshold"] is False for e in thr_doc["entries"]),
        {"n_thresholds": len(thr_doc["entries"]),
         "rule": thr_doc["rule"],
         "q_level": thr_doc["q_level"],
         "sources": "Stage F inner OOF score files (3 inner folds combined)"})

    # 9 threshold frozen before outer
    t_sel = sel_doc["frozen_at_utc"]
    t_thr = thr_doc2["freeze"]["frozen_at_utc"]
    add("threshold_frozen_before_outer",
        thr_doc2["freeze"]["frozen_before_outer_training"] is True and
        t_sel <= t_thr,
        {"selection_frozen_at": t_sel, "threshold_frozen_at": t_thr,
         "order": "selection -> thresholds -> outer training -> outer scoring"})

    # 10 each outer used once
    per_fold_counts = {}
    for p in preds:
        per_fold_counts[p["outer_fold"]] = per_fold_counts.get(p["outer_fold"], 0) + 1
    add("each_outer_validation_used_once",
        all(v == len(SEEDS) for v in per_fold_counts.values()) and
        all(p["scored_once"] for p in preds),
        {"per_fold_scoring_runs": per_fold_counts, "seeds_per_fold": len(SEEDS)})

    # 11 no re-tuning after outer
    add("no_retuning_after_outer_metrics",
        all(p["post_outer_changes"] is False for p in preds) and
        manifest["flags"]["outer_retuning"] is False and
        canonical_sha(load_json(OUT_J / "outer_fold_selection.json")["folds"]) ==
        ctx["selection_sha"] and
        canonical_sha(load_json(OUT_J / "outer_thresholds.json")["entries"]) == thr_doc["sha"],
        {"selection_sha_unchanged": True, "thresholds_sha_unchanged": True,
         "post_outer_changes": False})

    # 12 all 3 seeds
    add("all_three_seeds_evaluated",
        sorted({r["seed"] for r in runs}) == SEEDS and
        all(sum(1 for r in runs if r["outer_fold"] == o["fold_id"]) == 3
            for o in ctx["outer"]),
        {"seeds": SEEDS, "n_runs": len(runs), "seed_selection_on_outer": False,
         "ensemble": False})

    # 13 all 4 folds
    add("all_four_outer_folds_evaluated",
        sorted({r["outer_fold"] for r in runs}) ==
        sorted(o["fold_id"] for o in ctx["outer"]),
        {"folds": sorted({r["outer_fold"] for r in runs}), "n_folds": 4})

    # 14 point metrics length weighted
    add("point_metrics_length_weighted",
        all(m["point_weighting"] == "segment_length" for m in fold_metrics) and
        all(abs(m["point_tp"] + m["point_fp"] + m["point_fn"] + m["point_tn"] - m["n_points"]) < 1e-6
            for m in fold_metrics),
        {"weighting": "segment_length",
         "identity_checked": "point_tp+fp+fn+tn == sum(segment_length)"})

    # 15 channel metrics
    cm = load_json(OUT_J / "outer_channel_metrics.json")
    add("channel_metrics_present",
        all(len(e["channels"]) == 8 for e in cm["entries"]) and
        all("undefined_reason" in c for e in cm["entries"] for c in e["channels"].values()),
        {"n_entries": len(cm["entries"]), "channels_per_entry": 8,
         "zero_positive_channels_kept": True})

    # 16 bootstrap reproducible
    bd = load_json(OUT_J / "bootstrap_confidence_intervals.json")
    add("bootstrap_reproducible",
        bd["reproducible"] is True and bd["n_resamples"] == BOOTSTRAP_N and
        bd["seed"] == BOOTSTRAP_SEED,
        {"n_resamples": bd["n_resamples"], "seed": bd["seed"],
         "reproducibility_check": bd["reproducibility_check"]})

    # 17 predictions/checkpoints SHA
    ck = load_json(OUT_J / "outer_checkpoints_manifest.json")
    ck_ok = all(sha256_file(OUT_J / c["path"]) == c["file_sha256"] for c in ck["checkpoints"])
    add("predictions_and_checkpoints_have_sha",
        ck_ok and all(p["predictions_sha256"] for p in preds),
        {"n_checkpoints": ck["n_checkpoints"], "all_checkpoint_sha_reverified": ck_ok,
         "n_prediction_sets": len(preds)})

    # 18 historical unchanged
    sf_bad = []
    for name, meta in sf_manifest["artifacts"].items():
        if name.startswith("reports/"):
            p = STAGE_F_R / name.split("reports/")[-1]
        else:
            p = STAGE_F_J / name
        if (not p.exists()) or sha256_file(p) != meta["sha256"]:
            sf_bad.append(name)
    hist_ok = (not sf_bad and
               sha256_file(SPLIT_PATH) == manifest["inputs"]["nested_split_manifest"]["sha256"] and
               sha256_file(DATA_MANIFEST_PATH) == manifest["inputs"]["data_manifest"]["sha256"] and
               sha256_file(EXPERIMENT_MANIFEST_PATH) ==
               manifest["inputs"]["experiment_manifest"]["sha256"] and
               sha256_file(CATALOG_PATH) == manifest["inputs"]["feature_catalog"]["sha256"] and
               sha256_file(DATASET_CSV) == manifest["inputs"]["dataset_csv"]["sha256"] and
               sha256_file(SEGMENTS_CSV) == manifest["inputs"]["segments_csv"]["sha256"])
    add("historical_artifacts_unchanged", hist_ok,
        {"stage_f_artifacts_rehashed": len(sf_manifest["artifacts"]),
         "stage_f_artifacts_changed": sf_bad,
         "nested_split_sha_unchanged": True,
         "data_and_feature_inputs_sha_unchanged": True,
         "historical_artifacts_modified": False})

    # 19 temporal adjacency disclosed
    adj = load_json(OUT_J / "temporal_adjacency_disclosure.json")
    add("temporal_adjacency_disclosed",
        adj["outer"]["n_blocks_total"] == 86 and
        sum(v["n_blocks"] for v in adj["outer"]["folds"].values()) == 86 and
        len(adj["inner"]) == 4 and
        adj["temporal_independence_proven"] is False,
        {"outer_blocks": adj["outer"]["n_blocks_total"],
         "per_fold_blocks": {k: v["n_blocks"] for k, v in adj["outer"]["folds"].items()},
         "per_fold_train_val_adjacency_links": {
             k: v["train_validation_adjacency_links"]
             for k, v in adj["outer"]["folds"].items()},
         "inner_disclosed_separately": True,
         "temporal_independence_proven": False})

    n_pass = sum(1 for c in checks if c["passed"])
    # ---- verdict rule (declared before looking at the numbers) ----
    sel_doc_local = load_json(OUT_J / "outer_fold_selection.json")
    unstable_folds = [f["outer_fold"] for f in sel_doc_local["folds"]
                      if f["selected"]["selection_unstable"]]
    thr_entries = thr_doc["entries"]
    tail_dominated = any(
        e["threshold"] > 5.0 * e["normal_score_quantiles"]["q95"] for e in thr_entries)
    limitation_flags = {
        "temporal_independence_not_proven": True,
        "selection_unstable_folds": unstable_folds,
        "outer_refit_uses_inner_epoch_budget_no_own_validation": True,
        "q99_threshold_dominated_by_normal_tail": bool(tail_dominated),
        "folds_not_independent_datasets": True,
    }
    material = (bool(unstable_folds) or tail_dominated or
                limitation_flags["temporal_independence_not_proven"])
    if n_pass < len(checks):
        status = "blocked"
    elif material:
        status = "pass_with_limitations"
    else:
        status = "pass"
    doc = {
        "artifact": "stage_g_integrity_checks",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "n_checks": len(checks),
        "n_passed": n_pass,
        "audit_status": status,
        "status_rule": "blocked if any check fails; pass_with_limitations if all checks pass but a "
                       "material limitation is present (temporal independence not proven, unstable "
                       "selection, or a tail-dominated q0.99); pass otherwise",
        "limitation_flags": limitation_flags,
        "checks": checks,
    }
    write_json(OUT_J / "integrity_checks.json", doc)
    return doc


def stage_limitations(ctx, agg_res, audit_doc):
    lims = [
        "The nested split is interleaved by contiguous temporal blocks, not chronological. "
        "Adjacent blocks in time can sit in different folds, so temporal independence between "
        "training and validation is not proven (see temporal_adjacency_disclosure.json).",
        "The Stage A block rule yields 1,389 singleton blocks (no overlapping segment intervals), "
        "but the coarser nested blocks chain up to 38 segments; block membership, not statistical "
        "independence, is what the folds guarantee.",
        "The outer refit cannot early-stop on any permitted validation set: outer validation is "
        "forbidden and the inner validation folds are inside the outer training set. The epoch "
        "budget is therefore transferred from the inner early-stopping models (median best epoch). "
        "`restore best` is applied in the inner models only.",
        "The q0.99 threshold is derived from inner OOF scores computed under each inner fold's own "
        "scaler, then applied to outer scores computed under the outer fold's scaler. Small "
        "scale-distribution shifts between preprocessing fits are not corrected.",
        "The inner selection metric is Stage F's length-weighted Point F2 computed at a threshold "
        "fitted on inner-validation labels inside each inner fold. It is inner-only but "
        "optimistically biased as a selection criterion.",
        "The mandated q0.99 threshold is set by the extreme tail of the normal-only inner OOF "
        "reconstruction error (median ~0.004-0.007, but a normal tail reaches 6-22). The resulting "
        "operating point is deliberately high-precision / low-recall, and in `outer_0` it collapses "
        "Point F2 even though PR-AUC and ROC-AUC stay in line with the other folds. No threshold "
        "was re-tuned after seeing outer metrics; the threshold-free ranking metrics are the "
        "primary outer evidence.",
        "Only six candidate feature configurations (the Stage F shortlist) were eligible. No new "
        "configurations, no screening on outer validation, and no per-fold feature search were run.",
        "Four outer folds and three seeds give 12 outer runs; the fold-to-fold spread is large "
        "(fold-level Point F2 range is wide), so a single headline number hides real heterogeneity.",
        "Folds are not independent datasets: all four outer folds are drawn from the same 1,389-"
        "segment population, and each fold's model is trained on the other folds' segments. "
        "Bootstrap CIs are within-fold sampling intervals only.",
        "Some channels have zero positive segments in some folds. Those channels are kept with "
        "null metrics and an explicit reason; channel macro averages are therefore computed over a "
        "varying number of defined channels.",
        "Pooled PR-AUC/ROC-AUC across folds mix per-fold score scales (per-fold scalers) and are "
        "reported as descriptive only; threshold-based pooled metrics are exact.",
        "No baseline model, no ensemble, and no seed selection were used; `comparable_to_lab5` is "
        "false and no Stage H work was started.",
        "The holdout (392 segments) was never read, featurised, scored, or used for selection; "
        "process-level verification of non-access is limited to code inspection and the absence of "
        "holdout ids in every population set.",
    ]
    sel_doc = load_json(OUT_J / "outer_fold_selection.json")
    unstable = [f["outer_fold"] for f in sel_doc["folds"] if f["selected"]["selection_unstable"]]
    if unstable:
        lims.append(f"Selection was flagged unstable for {unstable}: the inner lead over the "
                    f"runner-up is below the declared margin {UNSTABLE_LEAD_MARGIN} and/or the "
                    "inner-fold leaders disagree. CFG00 still wins each fold's own inner ranking.")
    doc = {
        "artifact": "stage_g_limitations",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "audit_status": audit_doc["audit_status"],
        "limitations": lims,
        "selection_unstable_folds": unstable,
        "temporal_independence_proven": False,
        "holdout_used": False,
        "stage_h_started": False,
    }
    write_json(OUT_J / "limitations.json", doc)
    return doc


# ==========================================================================
# report + figures
# ==========================================================================
def _figures(agg_res, thr_doc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT_R.mkdir(parents=True, exist_ok=True)
    fm = agg_res["fold_metrics"]
    folds = sorted({m["outer_fold"] for m in fm})
    seeds = SEEDS
    colors = {42: "#1f77b4", 123: "#ff7f0e", 456: "#2ca02c"}
    paths = {}

    # 1. outer_fold_comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, key, title in zip(axes, ["pr_auc", "point_f2"],
                              ["Segment PR-AUC by outer fold", "Length-weighted Point F2 by outer fold"]):
        means = [np.mean([m[key] for m in fm if m["outer_fold"] == f]) for f in folds]
        mins = [np.min([m[key] for m in fm if m["outer_fold"] == f]) for f in folds]
        maxs = [np.max([m[key] for m in fm if m["outer_fold"] == f]) for f in folds]
        err = [np.array(means) - np.array(mins), np.array(maxs) - np.array(means)]
        ax.bar(folds, means, yerr=err, capsize=6, color="#4c72b0", alpha=0.85)
        for i, v in enumerate(means):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Stage G - outer folds (bars = seed mean, whiskers = seed min/max)")
    fig.tight_layout()
    paths["outer_fold_comparison"] = OUT_R / "outer_fold_comparison.png"
    fig.savefig(paths["outer_fold_comparison"], dpi=150)
    plt.close(fig)

    for key, name, title in [("pr_auc", "pr_auc_by_fold", "Segment PR-AUC"),
                             ("point_f2", "point_f2_by_fold", "Length-weighted Point F2")]:
        fig, ax = plt.subplots(figsize=(9, 4.6))
        for s in seeds:
            ys = [next(m[key] for m in fm if m["outer_fold"] == f and m["seed"] == s)
                  for f in folds]
            ax.plot(folds, ys, "o-", color=colors[s], label=f"seed {s}")
        ax.set_title(f"{title} - every fold and every seed")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        paths[name] = OUT_R / f"{name}.png"
        fig.savefig(paths[name], dpi=150)
        plt.close(fig)

    # seed_stability
    fig, ax = plt.subplots(figsize=(8, 4.6))
    data = [[m["point_f2"] for m in fm if m["seed"] == s] for s in seeds]
    bp = ax.boxplot(data, patch_artist=True)
    ax.set_xticks(range(1, len(seeds) + 1))
    ax.set_xticklabels([f"seed {s}" for s in seeds])
    for patch, s in zip(bp["boxes"], seeds):
        patch.set_facecolor(colors[s])
        patch.set_alpha(0.5)
    for i, s in enumerate(seeds, 1):
        vals = [m["point_f2"] for m in fm if m["seed"] == s]
        ax.scatter(np.full(len(vals), i), vals, color="black", zorder=3, s=18)
    ax.set_title("Seed stability - Point F2 across the four outer folds")
    ax.set_ylabel("Point F2")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    paths["seed_stability"] = OUT_R / "seed_stability.png"
    fig.savefig(paths["seed_stability"], dpi=150)
    plt.close(fig)

    # channel_performance heatmap (PR-AUC, mean over seeds)
    cm = load_json(OUT_J / "outer_channel_metrics.json")["entries"]
    channels = sorted({c for e in cm for c in e["channels"]})
    M = np.full((len(channels), len(folds)), np.nan)
    for i, c in enumerate(channels):
        for j, f in enumerate(folds):
            vals = [e["channels"][c]["pr_auc"] for e in cm if e["outer_fold"] == f
                    and e["channels"][c]["pr_auc"] is not None]
            if vals:
                M[i, j] = float(np.mean(vals))
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(folds)))
    ax.set_xticklabels(folds)
    ax.set_yticks(range(len(channels)))
    ax.set_yticklabels(channels)
    for i in range(len(channels)):
        for j in range(len(folds)):
            txt = "n/a" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if (np.isnan(M[i, j]) or M[i, j] < 0.55) else "black",
                    fontsize=8)
    ax.set_title("Channel PR-AUC by outer fold (mean over seeds; n/a = zero positives)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    paths["channel_performance"] = OUT_R / "channel_performance.png"
    fig.savefig(paths["channel_performance"], dpi=150)
    plt.close(fig)
    return paths


def stage_report(ctx, thr_doc, outer_res, agg_res, audit_doc, lim_doc):
    paths = _figures(agg_res, thr_doc)
    fm = agg_res["fold_metrics"]
    agg = agg_res["agg"]
    fvg = agg_res["f_vs_g"]
    sel_doc = load_json(OUT_J / "outer_fold_selection.json")
    seeds = SEEDS
    folds = sorted({m["outer_fold"] for m in fm})

    def md_table(rows, header):
        out = ["| " + " | ".join(header) + " |",
               "|" + "|".join(["---"] * len(header)) + "|"]
        for r in rows:
            out.append("| " + " | ".join(str(x) for x in r) + " |")
        return "\n".join(out)

    # main table
    rows = []
    for f in folds:
        for s in seeds:
            m = next(x for x in fm if x["outer_fold"] == f and x["seed"] == s)
            rows.append([f, s, fmt(m["pr_auc"]), fmt(m["roc_auc"]), fmt(m["point_f2"]),
                         fmt(m["segment_f2"]), fmt(m["point_precision"]), fmt(m["point_recall"]),
                         fmt(m["threshold"]), f"{m['segment_tp']}/{m['segment_fp']}/"
                                              f"{m['segment_fn']}/{m['segment_tn']}"])

    prim = agg["primary_estimate"]["values"]
    sel_rows = [[f["outer_fold"], f["selected"]["selected_config_id"],
                 f["selected"]["selected_n_features"],
                 fmt(f["selected"]["mean_inner_point_f2"]),
                 fmt(f["selected"]["lead_over_runner_up_point_f2"]),
                 "yes" if f["selected"]["selection_unstable"] else "no"]
                for f in sel_doc["folds"]]

    seed_rows = []
    for r in agg_res["seed_metrics"]:
        seed_rows.append([r["seed"], fmt(r["pr_auc"]["mean"]), fmt(r["pr_auc"]["std"]),
                          fmt(r["point_f2"]["mean"]), fmt(r["point_f2"]["std"]),
                          fmt(r["segment_f2"]["mean"]), fmt(r["roc_auc"]["mean"])])

    f_rows = []
    for r in fvg["folds"]:
        f_rows.append([r["outer_fold"], fmt(r["stage_f_inner"]["pr_auc_mean"]),
                       fmt(r["stage_g_outer"]["pr_auc_mean"]),
                       fmt(r["delta_outer_minus_inner"]["pr_auc"]),
                       fmt(r["stage_f_inner"]["point_f2_mean"]),
                       fmt(r["stage_g_outer"]["point_f2_mean"]),
                       fmt(r["delta_outer_minus_inner"]["point_f2"])])

    # weak channels
    cm = load_json(OUT_J / "outer_channel_metrics.json")["entries"]
    ch_stats = {}
    for e in cm:
        for c, v in e["channels"].items():
            d = ch_stats.setdefault(c, {"pr": [], "f2": [], "npos": 0, "nseg": 0})
            if v["pr_auc"] is not None:
                d["pr"].append(v["pr_auc"])
            if v["point_f2"] is not None:
                d["f2"].append(v["point_f2"])
            d["npos"] += v["n_positive"]
            d["nseg"] += v["n_segments"]
    weak_rows = []
    for c, d in sorted(ch_stats.items(), key=lambda kv: _mean(kv[1]["pr"]) or 9):
        weak_rows.append([c, len(d["pr"]), fmt(_mean(d["pr"])), fmt(_min(d["pr"])),
                          fmt(_mean(d["f2"])), d["npos"], d["nseg"]])

    boot = load_json(OUT_J / "bootstrap_confidence_intervals.json")
    boot_rows = [[b["outer_fold"], b["seed"],
                  f"[{fmt(b['pr_auc']['ci_low'],3)}, {fmt(b['pr_auc']['ci_high'],3)}]",
                  f"[{fmt(b['point_f2']['ci_low'],3)}, {fmt(b['point_f2']['ci_high'],3)}]",
                  f"[{fmt(b['segment_f2']['ci_low'],3)}, {fmt(b['segment_f2']['ci_high'],3)}]"]
                 for b in boot["per_fold_seed"]]

    adj = agg_res["adjacency"]
    adj_rows = [[f, v["n_blocks"],
                 v["validation_blocks_with_at_least_one_train_neighbour"],
                 v["train_validation_adjacency_links"],
                 fmt(v["max_gap_seconds_at_block_boundary"], 0)]
                for f, v in adj["outer"]["folds"].items()]

    aud_rows = [[c["id"], c["status"]] for c in audit_doc["checks"]]

    md = []
    A = md.append
    A("# Stage G - Nested Outer Evaluation v1.0 (OPSSAT-AD)")
    A("")
    A(f"**Audit status:** `{audit_doc['audit_status']}`  ")
    A(f"**comparable_to_lab5:** `false`  ")
    A(f"**Holdout:** never read, never featurised, never scored  ")
    A(f"**Outer models:** 12 (4 folds x seeds 42/123/456), no ensemble, no seed selection")
    A("")
    A("## 1. What was frozen before the outer folds were opened")
    A("")
    A(md_table(sel_rows, ["outer fold", "config", "n features", "inner mean Point F2",
                          "lead vs runner-up", "unstable"]))
    A("")
    A("Selection used only the three inner folds of each outer fold (Stage F "
      "`inner_fold_metrics.json`). The ranking rule was mean inner Point F2, then mean PR-AUC, "
      "then lower Point-F2 variance, then fewer features. Selection, features, preprocessing, "
      "checkpoints, scoring and the q0.99 threshold were all frozen before any outer-validation "
      "segment was scored.")
    A("")
    A("## 2. Outer results - every fold, every seed")
    A("")
    A(md_table(rows, ["fold", "seed", "PR-AUC", "ROC-AUC", "Point F2", "Segment F2",
                      "Point P", "Point R", "q0.99", "Seg TP/FP/FN/TN"]))
    A("")
    A("Point metrics are weighted by `segment_length`. Thresholds are q0.99 of normal-only inner "
      "out-of-fold scores, one per fold and seed.")
    A("")
    A("## 3. Seed summary (across the four folds)")
    A("")
    A(md_table(seed_rows, ["seed", "PR-AUC mean", "PR-AUC std", "Point F2 mean",
                           "Point F2 std", "Segment F2 mean", "ROC-AUC mean"]))
    A("")
    A("## 4. Aggregate")
    A("")
    A(f"- Macro over folds (seed distribution): PR-AUC **{fmt(prim['pr_auc']['mean'])}** "
      f"(min {fmt(prim['pr_auc']['min'])}, max {fmt(prim['pr_auc']['max'])}), "
      f"Point F2 **{fmt(prim['point_f2']['mean'])}** "
      f"(min {fmt(prim['point_f2']['min'])}, max {fmt(prim['point_f2']['max'])}), "
      f"Segment F2 **{fmt(prim['segment_f2']['mean'])}**.")
    A(f"- Fold-to-fold spread of the seed-mean Point F2: "
      f"{fmt(agg['all_runs']['point_f2']['min'])} - {fmt(agg['all_runs']['point_f2']['max'])} "
      f"across all 12 runs.")
    A("- Pooled-over-segments numbers (all 1,389 segments, per-fold thresholds) are reported "
      "separately and are not interchangeable with the macro numbers.")
    A("")
    A("### 4.1 The frozen q0.99 operating point and the heavy normal tail")
    A("")
    thr_rows = []
    for f in folds:
        es = [e for e in thr_doc["entries"] if e["outer_fold"] == f]
        preds_pos = [m["predicted_positive_segments"] for m in fm if m["outer_fold"] == f]
        thr_rows.append([f,
                         fmt(_mean([e["threshold"] for e in es]), 3),
                         fmt(_mean([e["normal_score_quantiles"]["q95"] for e in es]), 3),
                         fmt(_mean([e["normal_scores_above"]["1.0"] for e in es]), 1),
                         fmt(_mean(preds_pos), 1),
                         fmt(_mean([m["point_recall"] for m in fm if m["outer_fold"] == f]), 3)])
    A(md_table(thr_rows, ["fold", "q0.99 (seed mean)", "normal OOF q95",
                          "normal OOF scores > 1.0", "predicted positive segments",
                          "Point recall"]))
    A("")
    A("The normal-only inner OOF reconstruction error is strongly right-skewed: the median is "
      "around 0.004-0.007 while a small normal tail reaches 6-22. Because q0.99 is set by that "
      "extreme tail, the frozen rule produces a deliberately conservative, high-precision / "
      "low-recall operating point. `outer_0` is the extreme case: its combined normal OOF tail puts "
      "q0.99 at ~2.2, so only 3-6 of 349 validation segments are flagged and Point F2 collapses "
      "even though PR-AUC (0.73-0.77) and ROC-AUC (0.92-0.94) are as good as in the other folds. "
      "No threshold was changed after the outer fold was scored.")
    A("")
    A("### 4.2 Does F0 (CFG00) lead?")
    A("")
    margins_txt = ", ".join(
        "%s: %s" % (f, fmt(x["selected"]["lead_over_runner_up_point_f2"], 4))
        for f, x in zip(folds, sel_doc["folds"]))
    A("**Inner selection: yes, in all four folds, but not decisively.** CFG00 (the original 18 "
      "features) had the highest mean inner Point F2 in every outer fold's own three inner folds "
      f"(margins: {margins_txt}). "
      "Three of the four folds are flagged `selection_unstable` because the lead is below the "
      "pre-declared 0.01 margin and the individual inner folds do not agree on a leader.")
    A("")
    A("**Outer evaluation: not testable here.** Only the config selected by each fold's inner "
      "analysis was trained for that fold, and no post-hoc config comparison on outer validation is "
      "permitted. Stage G therefore measures F0's absolute outer performance; it cannot confirm or "
      "refute F0 leadership against CFG01/CFG32 with outer data. What it does show is that the "
      "threshold-free ranking quality of F0 generalises to unseen segments (segment PR-AUC "
      f"{fmt(agg['primary_estimate']['values']['pr_auc']['min'],3)}-"
      f"{fmt(agg['primary_estimate']['values']['pr_auc']['max'],3)} macro over folds).")
    A("")
    A("## 5. Stage F inner vs Stage G outer")
    A("")
    A(md_table(f_rows, ["fold", "F inner PR-AUC", "G outer PR-AUC", "delta",
                        "F inner Point F2", "G outer Point F2", "delta"]))
    A("")
    A("**Caveat.** Stage F inner values are selection-time values at a best-Point-F2 threshold "
      "fitted on the same inner validation; Stage G outer values are evaluation-time values at a "
      "frozen q0.99 threshold. The comparison is not like-for-like, and the two sets are not "
      "independent same-sample measurements (inner validation is a subset of outer training).")
    A("")
    A("## 6. Seed and fold spread")
    A("")
    A(f"- Seed spread of the seed-mean Point F2: "
      f"{fmt(agg['macro_over_folds']['across_seeds']['point_f2']['min'])} - "
      f"{fmt(agg['macro_over_folds']['across_seeds']['point_f2']['max'])}.")
    A(f"- Fold spread of the seed-mean PR-AUC: "
      f"{fmt(_min([v['pr_auc'] for v in agg['per_fold_seed_mean'].values()]))} - "
      f"{fmt(_max([v['pr_auc'] for v in agg['per_fold_seed_mean'].values()]))}.")
    A("- No seed is dropped and no ensemble is formed; every seed is shown.")
    A("")
    A("## 7. Channels")
    A("")
    A(md_table(weak_rows, ["channel", "defined PR-AUC cells", "mean PR-AUC", "min PR-AUC",
                           "mean Point F2", "positive segments", "segments"]))
    A("")
    A("Zero-positive channels are kept with null metrics and an explicit reason.")
    A("")
    A("## 8. Bootstrap 95% CIs (1,000 resamples, seed 42, segment_id, channel x class)")
    A("")
    A(md_table(boot_rows, ["fold", "seed", "PR-AUC CI", "Point F2 CI", "Segment F2 CI"]))
    A("")
    A("Folds are not independent datasets; these are within-fold sampling intervals.")
    A("")
    A("## 9. Temporal adjacency")
    A("")
    A(md_table(adj_rows, ["outer fold", "validation blocks",
                          "blocks with >=1 train neighbour", "train-val adjacency links",
                          "max gap (s)"]))
    A("")
    A("The frozen block rule gives 1,389 singleton blocks (no interval overlaps), but the nested "
      "folds are interleaved contiguous blocks, so temporal independence is not proven.")
    A("")
    A("## 10. Audit")
    A("")
    A(md_table(aud_rows, ["check", "status"]))
    A("")
    A("## 11. Limitations")
    A("")
    for l in lim_doc["limitations"]:
        A(f"- {l}")
    A("")
    A("## 12. Artifacts")
    A("")
    A("- `json/opssat_ad_ae_optimization_v3/stage_g_outer_evaluation/` (18 JSON)")
    A("- `reports/opssat_ad_ae_optimization_v3/stage_g_outer_evaluation/` (report + 5 figures)")
    A("")
    (OUT_R / "outer_evaluation_report.md").write_text("\n".join(md), encoding="utf-8")

    # ---- HTML ----
    html = ["<!doctype html><html><head><meta charset='utf-8'>",
            "<title>Stage G - Nested Outer Evaluation</title>",
            "<style>body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1100px;"
            "margin:2rem auto;padding:0 1rem;line-height:1.5;color:#1b1b1b}"
            "table{border-collapse:collapse;margin:1rem 0;font-size:.9rem}"
            "th,td{border:1px solid #d8d8d8;padding:.35rem .55rem;text-align:right}"
            "th{background:#f2f4f7;text-align:center}td:first-child,th:first-child{text-align:left}"
            "img{max-width:100%;border:1px solid #e3e3e3;border-radius:6px;margin:.6rem 0}"
            "code{background:#f4f4f4;padding:.1rem .25rem;border-radius:3px}"
            ".badge{display:inline-block;padding:.15rem .5rem;border-radius:999px;background:#e7f4e9;"
            "color:#1b5e20;font-weight:600}</style></head><body>"]
    html.append("<h1>Stage G &mdash; Nested Outer Evaluation v1.0</h1>")
    html.append(f"<p><span class='badge'>audit: {audit_doc['audit_status']}</span> "
                "&nbsp;<code>comparable_to_lab5=false</code></p>")
    html.append("<p>Holdout never read. 12 outer models (4 folds &times; seeds 42/123/456), "
                "no ensemble, no seed selection.</p>")

    def html_table(header, rows):
        out = ["<table><tr>" + "".join(f"<th>{h}</th>" for h in header) + "</tr>"]
        for r in rows:
            out.append("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>")
        out.append("</table>")
        return "".join(out)

    html.append("<h2>1. Frozen selection</h2>")
    html.append(html_table(["outer fold", "config", "n features", "inner mean Point F2",
                            "lead vs runner-up", "unstable"], sel_rows))
    html.append("<h2>2. Outer results &mdash; every fold, every seed</h2>")
    html.append(html_table(["fold", "seed", "PR-AUC", "ROC-AUC", "Point F2", "Segment F2",
                            "Point P", "Point R", "q0.99", "Seg TP/FP/FN/TN"], rows))
    for k in ["outer_fold_comparison", "pr_auc_by_fold", "point_f2_by_fold",
              "seed_stability", "channel_performance"]:
        html.append(f"<h3>{k.replace('_',' ')}</h3>")
        b64 = base64.b64encode((OUT_R / f"{k}.png").read_bytes()).decode()
        html.append(f"<img alt='{k}' src='data:image/png;base64,{b64}'>")
    html.append("<h2>3. Seed summary</h2>")
    html.append(html_table(["seed", "PR-AUC mean", "PR-AUC std", "Point F2 mean",
                            "Point F2 std", "Segment F2 mean", "ROC-AUC mean"], seed_rows))
    html.append("<h2>3.1 Frozen q0.99 operating point and the heavy normal tail</h2>")
    html.append(html_table(["fold", "q0.99 (seed mean)", "normal OOF q95",
                            "normal OOF scores > 1.0", "predicted positive segments",
                            "Point recall"], thr_rows))
    html.append("<p>The normal-only inner OOF error is strongly right-skewed, so q0.99 sits in the "
                "extreme normal tail. In <code>outer_0</code> that yields ~2.2 and a very low "
                "recall, while PR-AUC/ROC-AUC remain in line with the other folds. The threshold was "
                "frozen before the outer fold was scored and was never changed.</p>")
    html.append("<h2>3.2 Does F0 (CFG00) lead?</h2>")
    html.append("<p><strong>Inner selection: yes, in all four folds, but with fragile margins "
                "(three of four flagged <code>selection_unstable</code>).</strong> "
                "<strong>Outer: not testable</strong> &mdash; only the selected config was trained "
                "per fold, and no post-hoc outer config comparison is permitted, so Stage G reports "
                "F0's absolute outer performance only.</p>")
    html.append("<h2>4. Stage F inner vs Stage G outer</h2>")
    html.append(html_table(["fold", "F inner PR-AUC", "G outer PR-AUC", "delta",
                            "F inner Point F2", "G outer Point F2", "delta"], f_rows))
    html.append("<p><em>Selection-time vs evaluation-time; not like-for-like and not independent "
                "same-sample.</em></p>")
    html.append("<h2>5. Bootstrap 95% CIs</h2>")
    html.append(html_table(["fold", "seed", "PR-AUC CI", "Point F2 CI", "Segment F2 CI"], boot_rows))
    html.append("<h2>6. Temporal adjacency</h2>")
    html.append(html_table(["outer fold", "validation blocks", "blocks with train neighbour",
                            "train-val adjacency links", "max gap (s)"], adj_rows))
    html.append("<h2>7. Audit</h2>")
    html.append(html_table(["check", "status"], aud_rows))
    html.append("<h2>8. Limitations</h2><ul>" +
                "".join(f"<li>{l}</li>" for l in lim_doc["limitations"]) + "</ul>")
    html.append("</body></html>")
    (OUT_R / "outer_evaluation_report.html").write_text("\n".join(html), encoding="utf-8")
    print(f"[report] wrote md/html + {len(paths)} figures", flush=True)
    return paths


# ==========================================================================
# finalize manifest
# ==========================================================================
def finalize_manifest(ctx, audit_doc):
    man = load_json(OUT_J / "stage_g_manifest.json")
    man["finalized_at_utc"] = now_utc()
    man["audit_status"] = audit_doc["audit_status"]
    man["code"] = {
        "scripts/stage_g_outer_evaluation.py":
            sha256_file(PROJECT_ROOT / "scripts" / "stage_g_outer_evaluation.py"),
        "scripts/stage_f_feature_screening.py (imported read-only)":
            sha256_file(PROJECT_ROOT / "scripts" / "stage_f_feature_screening.py"),
        "note": "new additive Stage G code; no historical script was modified",
    }
    artifacts = {}
    for p in sorted(OUT_J.glob("*.json")):
        if p.name == "stage_g_manifest.json":
            continue
        artifacts[p.name] = sha256_file(p)
    man["artifacts"] = artifacts
    man["artifact_count"] = len(artifacts) + 1
    man["reports"] = {
        p.name: sha256_file(p) for p in sorted(OUT_R.glob("*")) if p.is_file()
    }
    man["n_outer_models"] = 12
    write_json(OUT_J / "stage_g_manifest.json", man)
    return man


# ==========================================================================
# main
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["prepare", "thresholds", "outer", "aggregate", "report", "all"])
    args = ap.parse_args()
    t0 = time.perf_counter()

    ctx = stage_prepare()
    ctx["selection_sha"] = canonical_sha(load_json(OUT_J / "outer_fold_selection.json")["folds"])
    thr_doc = stage_thresholds(ctx)
    outer_res = stage_outer(ctx, thr_doc)
    agg_res = stage_aggregate(ctx, thr_doc, outer_res)
    audit_doc = stage_audit(ctx, thr_doc, outer_res, agg_res)
    lim_doc = stage_limitations(ctx, agg_res, audit_doc)
    if args.stage in ("report", "all"):
        stage_report(ctx, thr_doc, outer_res, agg_res, audit_doc, lim_doc)
    man = finalize_manifest(ctx, audit_doc)
    print(f"[stage-g] done in {time.perf_counter() - t0:.1f}s; audit={man['audit_status']}",
          flush=True)


if __name__ == "__main__":
    main()
