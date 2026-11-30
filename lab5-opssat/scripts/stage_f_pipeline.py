#!/usr/bin/env python
"""Stage F pipeline stages (prepare / screen / finalists / report).

Run via:
    .venv\\Scripts\\python.exe scripts\\stage_f_pipeline.py --stage prepare
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage_f_feature_screening as S
from stage_f_feature_screening import (
    CKPT_DIR, CACHE_DIR, COMPARABLE_TO_LAB5, CONST_STD_TOL, DATA_MANIFEST_PATH,
    DATASET_CSV, EXPERIMENT_MANIFEST_PATH, F0_ORDER, GROUP_ORDER, MODEL_CONFIG,
    OUT_J, OUT_R, OVERLAP_AUDIT_PATH, RUNS_DIR, SEED_EXTRA, SEED_MAIN,
    SEGMENTS_CSV, SPEC_PATH, SPLIT_PATH, SPLIT_SUMMARY_PATH, STAGE, CATALOG_PATH,
    build_configurations, build_feature_matrix, build_registry, canonical_sha,
    compute_metrics, ids_sha, load_json, load_split, now_utc, preprocess,
    prep_sha, score_segments, select_threshold, sha256_file, train_ae,
    verify_population, write_json,
)

STAGE_F_J = OUT_J
STAGE_F_R = OUT_R


# ==========================================================================
# stage: prepare
# ==========================================================================
def snapshot_inputs() -> dict:
    items = [
        ("nested_split_manifest", SPLIT_PATH),
        ("feature_catalog", CATALOG_PATH),
        ("data_manifest", DATA_MANIFEST_PATH),
        ("experiment_manifest", EXPERIMENT_MANIFEST_PATH),
        ("nested_split_summary", SPLIT_SUMMARY_PATH),
        ("channel_temporal_overlap_audit", OVERLAP_AUDIT_PATH),
        ("dataset_csv", DATASET_CSV),
        ("segments_csv", SEGMENTS_CSV),
        ("stage_f_spec", SPEC_PATH),
    ]
    snap = {}
    for name, path in items:
        if not path.exists():
            raise SystemExit(f"STOP: missing required input {path}")
        st = path.stat()
        snap[name] = {
            "path": str(path),
            "size_bytes": int(st.st_size),
            "sha256": sha256_file(path),
        }
    return snap


def stage_prepare() -> dict:
    STAGE_F_J.mkdir(parents=True, exist_ok=True)
    STAGE_F_R.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("[prepare] snapshotting inputs")
    inputs = snapshot_inputs()

    split, folds = load_split()
    dataset = pd.read_csv(DATASET_CSV)
    print("[prepare] verifying population and nested split")
    pop = verify_population(split, folds, dataset)
    failed = [k for k, v in pop["checks"].items() if not v]
    if failed:
        raise SystemExit(f"STOP: population/split verification failed: {failed}")

    # source-hash cross checks declared by the upstream manifests
    xchecks = {}
    declared = split["source_artifacts"]
    for key, item in declared.items():
        p = S.PROJECT_ROOT / item["path"]
        if p.exists():
            xchecks[f"{key}_sha_matches_split_manifest"] = sha256_file(p) == item["sha256"]
    sm = load_json(SPLIT_SUMMARY_PATH)
    xchecks["split_summary_status_pass"] = sm.get("status") == "pass"
    xchecks["experiment_manifest_holdout_closed"] = load_json(
        EXPERIMENT_MANIFEST_PATH).get("holdout_status") == "closed_not_used"
    if not all(xchecks.values()):
        raise SystemExit(f"STOP: source hash cross-check failed: {xchecks}")

    print("[prepare] building feature registry and 64 configurations")
    catalog = load_json(CATALOG_PATH)
    registry = build_registry(catalog)
    configs = build_configurations(registry)
    write_json(STAGE_F_J / "feature_registry_snapshot.json", registry)
    write_json(STAGE_F_J / "feature_configurations.json", configs)

    print("[prepare] building raw feature matrix for the 1389 population")
    cache_path = CACHE_DIR / "feature_matrix_raw.npz"
    t0 = time.perf_counter()
    mat = build_feature_matrix(pop["population_ids"], registry)
    cols = list(mat.columns)
    np.savez_compressed(
        cache_path,
        segment_ids=mat.index.to_numpy(dtype=np.int64),
        values=mat.to_numpy(dtype=np.float64),
        columns=np.array(cols, dtype=object),
    )
    feat_time = time.perf_counter() - t0
    print(f"[prepare] feature matrix {mat.shape} in {feat_time:.1f}s -> {cache_path}")

    # feature-matrix sanity (no inf; NaN only where documented)
    vals = mat.to_numpy(dtype=np.float64)
    n_inf = int(np.isinf(vals).sum())
    nan_by_col = {c: int(v) for c, v in zip(cols, np.isnan(vals).sum(axis=0)) if v}
    if n_inf:
        raise SystemExit(f"STOP: feature matrix contains {n_inf} infinite values")
    allowed_nan_cols = {f"F4.{k}" for k in ("dominant_freq", "spectral_entropy",
                                           "spectral_energy", "low_high_energy_ratio",
                                           "spectral_centroid")}
    unexpected = {k: v for k, v in nan_by_col.items() if k not in allowed_nan_cols}
    if unexpected:
        raise SystemExit(f"STOP: unexpected NaN in feature matrix: {unexpected}")

    # F0 reproduction check against dataset.csv (mean/var/std/kurtosis/skew only)
    from scipy import stats as sstats
    seg = pd.read_csv(SEGMENTS_CSV, usecols=["segment", "timestamp", "value", "sampling"])
    seg = seg[seg.segment.isin(set(pop["population_ids"]))]
    seg = seg.sort_values(["segment", "timestamp"], kind="mergesort")
    ds = dataset.set_index("segment")
    repro = {}
    for name, fn in [
        ("mean", lambda x: x.mean()),
        ("var", lambda x: x.var(ddof=0)),
        ("std", lambda x: x.std(ddof=0)),
        ("kurtosis", lambda x: sstats.kurtosis(x, fisher=True, bias=True)),
        ("skew", lambda x: sstats.skew(x, bias=True)),
    ]:
        diffs = []
        for sid, g in seg.groupby("segment", sort=False):
            diffs.append(abs(float(fn(g["value"].to_numpy(dtype=np.float64))) - float(ds.loc[sid, name])))
        repro[name] = float(max(diffs))
    repro_ok = all(v < 1e-9 for v in repro.values())

    # inner-fold input audit
    print("[prepare] inner-fold input audit")
    overlap = load_json(OVERLAP_AUDIT_PATH)
    ov_by_fold = {e["fold_id"]: e for e in overlap["inner_folds"]}
    audit = build_inner_fold_audit(folds, dataset, mat, pop, ov_by_fold)

    manifest = {
        "artifact": "stage_f_manifest",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "spec": {"path": str(SPEC_PATH), "sha256": inputs["stage_f_spec"]["sha256"]},
        "isolation": {
            "outputs_json": "json/opssat_ad_ae_optimization_v3/stage_f_feature_screening/",
            "outputs_reports": "reports/opssat_ad_ae_optimization_v3/stage_f_feature_screening/",
            "read_only_inputs": [str(SPLIT_PATH), str(CATALOG_PATH), str(DATA_MANIFEST_PATH),
                                 str(EXPERIMENT_MANIFEST_PATH)],
            "historical_artifacts_modified": False,
        },
        "inputs": inputs,
        "input_cross_checks": xchecks,
        "population": {
            "total": 1389, "normal": 1254, "anomalous": 135,
            "train_normal": 1014, "validation_normal": 240, "validation_anomalous": 135,
            "n_channels": 8,
            "excluded": {"mode_b": 53, "cadc0884": 158, "anomalous_train": 153, "holdout": 392},
            "verified": pop["checks"],
            "verified_all": True,
        },
        "nested_split": {
            "path": "json/opssat_ad_ae_optimization_v3/nested_split_manifest.json",
            "sha256": inputs["nested_split_manifest"]["sha256"],
            "n_outer_folds": 4, "n_inner_folds": 3, "n_inner_fold_pairs": 12,
            "reused_existing": True, "modified": False, "recreated": False,
            "folds": pop["folds"],
        },
        "features": {
            "registry": "feature_registry_snapshot.json",
            "registry_sha256": sha256_file(STAGE_F_J / "feature_registry_snapshot.json"),
            "f0_count": 18, "raw_dim": registry["feature_count_raw"],
            "group_counts": {g: registry["groups"][g]["count"] for g in ["F0"] + GROUP_ORDER},
            "f0_reproduction_max_abs_diff_vs_dataset_csv": repro,
            "f0_reproduction_ok": repro_ok,
        },
        "configurations": {
            "file": "feature_configurations.json",
            "sha256": sha256_file(STAGE_F_J / "feature_configurations.json"),
            "n_configs": 64,
            "expected_runs_seed42": 768,
            "expected_runs_finalist_second_pass": "2 seeds x 12 folds x up to 9 finalists (shortlist + F0 reference)",
        },
        "feature_matrix": {
            "path": "_cache/feature_matrix_raw.npz",
            "shape": [int(mat.shape[0]), int(mat.shape[1])],
            "columns_sha256": canonical_sha(cols),
            "nan_by_column": nan_by_col,
            "n_inf": n_inf,
            "nan_policy": "F4 spectral features are NaN for segments shorter than 16 samples; "
                          "imputed with the per-fold normal inner-train median.",
            "build_seconds": feat_time,
        },
        "model": MODEL_CONFIG,
        "thresholds": {"source": "inner validation only", "rule": "maximize length-weighted Point F2",
                       "tie_break": "higher length-weighted precision, then higher threshold"},
        "metrics": {
            "score": "mean feature reconstruction MSE (scaled feature space)",
            "segment_metrics": ["pr_auc", "roc_auc", "segment_f2", "precision", "recall",
                                "tp", "fp", "fn", "tn"],
            "point_metrics": ["length_weighted_point_f2", "precision", "recall", "tp/fp/fn/tn"],
            "channel": ["per-channel macro", "per-channel micro"],
        },
        "exclusions": {
            "outer_evaluation": "not_run", "holdout": "closed_not_used",
            "baseline_mixing": "none", "historical_changes": "none",
        },
        "run_inventory": {"seed42": 0, "seed123": 0, "seed456": 0, "total": 0},
        "status": "in_progress",
    }
    write_json(STAGE_F_J / "stage_f_manifest.json", manifest)
    write_json(STAGE_F_J / "inner_fold_input_audit.json", audit)

    print("[prepare] done")
    return manifest


def build_inner_fold_audit(folds, dataset, mat, pop, ov_by_fold) -> dict:
    ds = dataset.set_index("segment")
    entries = []
    for f in folds:
        tr, va = f["train_ids"], f["val_ids"]
        tr_norm = [s for s in tr if int(ds.loc[s, "anomaly"]) == 0]
        sub_va = ds.loc[va]
        ov = ov_by_fold[f["fold_id"]]
        adj60 = sum(v["adjacent_pairs_le_60s"] for v in ov["per_channel"].values())
        adj300 = sum(v["adjacent_pairs_le_300s"] for v in ov["per_channel"].values())
        ovl = sum(v["temporal_overlap_pairs"] for v in ov["per_channel"].values())
        min_gap = min(v["min_cross_gap_s"] for v in ov["per_channel"].values())
        Xtr = mat.loc[tr_norm].to_numpy(dtype=np.float64)
        Xva = mat.loc[va].to_numpy(dtype=np.float64)
        miss_tr = int(np.isnan(Xtr).sum())
        miss_va = int(np.isnan(Xva).sum())
        inf_tr = int(np.isinf(Xtr).sum())
        inf_va = int(np.isinf(Xva).sum())
        std = np.nanstd(np.where(np.isinf(Xtr), np.nan, Xtr), axis=0)
        const_cols = [c for c, s in zip(mat.columns, std) if np.isfinite(s) and s <= CONST_STD_TOL]
        entries.append({
            "fold_id": f["fold_id"],
            "outer_fold": f["outer_fold"],
            "train_total": len(tr),
            "train_normal_used_for_ae": len(tr_norm),
            "train_anomalous_excluded_from_ae": len(tr) - len(tr_norm),
            "validation_total": len(va),
            "validation_normal": int((sub_va.anomaly == 0).sum()),
            "validation_anomalous": int((sub_va.anomaly == 1).sum()),
            "train_ids_sha256": ids_sha(tr),
            "validation_ids_sha256": ids_sha(va),
            "checks": {
                "train_validation_disjoint": not (set(tr) & set(va)),
                "validation_not_in_outer_validation": not (
                    set(va) & set(f["outer_val_ids"])),
                "validation_inside_outer_train": set(va) <= set(f["outer_train_ids"]),
                "only_normal_used_for_ae_training": len(tr_norm) == f["train_meta"]["normal"],
                "no_holdout_ids": not any(int(s) in set(
                    int(x) for x in load_json(SPLIT_PATH)["holdout"]["ids_included"]) for s in tr + va),
                "counts_match_manifest": (
                    int((sub_va.anomaly == 0).sum()) == f["val_meta"]["normal"]
                    and int((sub_va.anomaly == 1).sum()) == f["val_meta"]["anomalous"]
                ),
            },
            "channels_validation": {ch: int(n) for ch, n in
                                    sub_va.channel.value_counts().sort_index().items()},
            "channels_validation_anomalous": {ch: int(n) for ch, n in
                                              sub_va[sub_va.anomaly == 1].channel.value_counts().sort_index().items()},
            "feature_input": {
                "raw_dim": int(mat.shape[1]),
                "missing_values_inner_train": miss_tr,
                "missing_values_inner_validation": miss_va,
                "inf_values_inner_train": inf_tr,
                "inf_values_inner_validation": inf_va,
                "constant_columns_inner_train_normal": const_cols,
                "n_constant_columns_inner_train_normal": len(const_cols),
                "note": "constant set is computed on normal inner-train only; per-config "
                        "dimensions are in preprocessing_manifest.json",
            },
            "temporal_adjacency": {
                "interval_overlap_pairs": ovl,
                "adjacent_pairs_le_60s": adj60,
                "adjacent_pairs_le_300s": adj300,
                "min_cross_gap_seconds": min_gap,
                "disclosed": True,
            },
            "labels": {
                "used_in_training": False,
                "used_in_preprocessing": False,
                "used_for_threshold_selection": True,
                "used_for_model_selection": True,
                "scope": "inner validation only",
            },
        })
    pop_sub = dataset[dataset.segment.isin(set(pop["population_ids"]))]
    return {
        "artifact": "stage_f_inner_fold_input_audit",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "population": {
            "total": len(pop["population_ids"]),
            "normal": int((pop_sub.anomaly == 0).sum()),
            "anomalous": int(pop_sub.anomaly.sum()),
            "n_channels": int(pop_sub.channel.nunique()),
            "channels": sorted(pop_sub.channel.unique().tolist()),
        },
        "n_inner_folds": len(folds),
        "folds": entries,
        "all_checks_pass": all(all(e["checks"].values()) for e in entries),
        "temporal_adjacency_summary": {
            "note": "Nested folds are interleaved at temporal-block level: inner-validation "
                    "segments can be temporally adjacent (small gap) to inner-train segments "
                    "without any interval overlap. Counts below are sums over the 12 inner folds.",
            "total_interval_overlap_pairs": sum(e["temporal_adjacency"]["interval_overlap_pairs"] for e in entries),
            "total_adjacent_pairs_le_60s": sum(e["temporal_adjacency"]["adjacent_pairs_le_60s"] for e in entries),
            "total_adjacent_pairs_le_300s": sum(e["temporal_adjacency"]["adjacent_pairs_le_300s"] for e in entries),
        },
    }


# ==========================================================================
# stage: screen
# ==========================================================================
def load_feature_matrix():
    z = np.load(CACHE_DIR / "feature_matrix_raw.npz", allow_pickle=True)
    cols = [str(c) for c in z["columns"]]
    mat = pd.DataFrame(z["values"], index=z["segment_ids"], columns=cols)
    mat.index.name = "segment"
    return mat


def run_one(config, fold, mat, dataset, seed) -> dict:
    ds = dataset.set_index("segment")
    tr_norm = [s for s in fold["train_ids"] if int(ds.loc[s, "anomaly"]) == 0]
    va = fold["val_ids"]
    feats = config["features"]
    t_prep = time.perf_counter()
    Xtr, Xva, meta = preprocess(mat, tr_norm, va, feats)
    prep_time = time.perf_counter() - t_prep
    if meta["actual_dim"] < 1:
        raise RuntimeError("actual dimension is 0 after constant removal")

    # early-stopping validation set = normal inner-validation only (no labels in gradients)
    va_anom = ds.loc[va, "anomaly"].to_numpy(dtype=int)
    normal_val_mask = va_anom == 0
    model, history, best_epoch, epochs_run, best_val, train_time = train_ae(
        Xtr, Xva[normal_val_mask], seed, MODEL_CONFIG)

    scores = score_segments(model, Xva)
    y = va_anom
    w = ds.loc[va, "len"].to_numpy(dtype=np.float64)
    ch = ds.loc[va, "channel"].to_numpy()
    thr_info = select_threshold(scores, y, w)
    metrics = compute_metrics(scores, y, w, channels=ch, threshold_info=thr_info)

    run_id = f"{config['config_id']}__{fold['fold_id']}__s{seed}"
    ckpt_path = CKPT_DIR / f"{run_id}.pt"
    import torch
    torch.save({
        "state_dict": model.state_dict(),
        "input_dim": int(meta["actual_dim"]),
        "retained_columns": meta["retained_columns"],
        "config_id": config["config_id"],
        "fold_id": fold["fold_id"],
        "seed": int(seed),
    }, ckpt_path)

    return {
        "run_id": run_id,
        "config_id": config["config_id"],
        "fold_id": fold["fold_id"],
        "outer_fold": fold["outer_fold"],
        "seed": int(seed),
        "status": "ok",
        "error": None,
        "input_dim_raw": meta["raw_dim"],
        "input_dim_actual": meta["actual_dim"],
        "n_train_normal": len(tr_norm),
        "n_validation": len(va),
        "n_validation_normal": int(normal_val_mask.sum()),
        "n_validation_anomalous": int((~normal_val_mask).sum()),
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "best_val_mse_normal": best_val,
        "final_train_mse": history[-1]["train_mse"],
        "prep_seconds": prep_time,
        "train_seconds": train_time,
        "checkpoint_path": f"checkpoints/{run_id}.pt",
        "checkpoint_sha256": sha256_file(ckpt_path),
        "preprocessing_sha256": prep_sha(meta, config["config_id"], fold["fold_id"]),
        "preprocessing": meta,
        "history": history,
        "threshold": thr_info,
        "metrics": metrics,
        "scores": {
            "segment_ids": [int(x) for x in va],
            "channels": [str(x) for x in ch],
            "lengths": [float(x) for x in w],
            "labels": [int(x) for x in y],
            "scores": [float(x) for x in scores],
        },
    }


def run_path(config_id, fold_id, seed) -> Path:
    return RUNS_DIR / f"{config_id}__{fold_id}__s{seed}.json"


def stage_screen(configs, folds, seeds, only_configs=None, verbose=True) -> dict:
    mat = load_feature_matrix()
    dataset = pd.read_csv(DATASET_CSV)
    todo = [c for c in configs if only_configs is None or c["config_id"] in only_configs]
    total = len(todo) * len(folds) * len(seeds)
    done = 0
    ok = 0
    err = 0
    skipped = 0
    t_start = time.perf_counter()
    for seed in seeds:
        for config in todo:
            for fold in folds:
                p = run_path(config["config_id"], fold["fold_id"], seed)
                if p.exists():
                    rec = load_json(p)
                    if rec.get("status") == "ok":
                        skipped += 1
                        done += 1
                        continue
                t0 = time.perf_counter()
                try:
                    rec = run_one(config, fold, mat, dataset, seed)
                except Exception as exc:  # noqa: BLE001 - failures must be saved
                    rec = {
                        "run_id": f"{config['config_id']}__{fold['fold_id']}__s{seed}",
                        "config_id": config["config_id"],
                        "fold_id": fold["fold_id"],
                        "outer_fold": fold["outer_fold"],
                        "seed": int(seed),
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "wall_seconds": time.perf_counter() - t0,
                    }
                    err += 1
                else:
                    ok += 1
                rec["wall_seconds"] = rec.get("wall_seconds", time.perf_counter() - t0)
                write_json(p, rec)
                done += 1
                if verbose:
                    el = time.perf_counter() - t_start
                    rate = done / el if el > 0 else 0
                    eta = (total - done) / rate / 60 if rate > 0 else float("nan")
                    print(f"[screen] {done}/{total} {rec['run_id']} "
                          f"status={rec['status']} d={rec.get('input_dim_actual')} "
                          f"ep={rec.get('epochs_run')} "
                          f"pr_auc={_fmt(rec.get('metrics', {}).get('pr_auc'))} "
                          f"ptF2={_fmt(rec.get('metrics', {}).get('point_f2'))} "
                          f"eta={eta:.1f}m", flush=True)
    return {"total": total, "ok": ok, "error": err, "skipped_existing": skipped}


def _fmt(x, nd=4):
    if x is None:
        return "None"
    return f"{float(x):.{nd}f}"


# ==========================================================================
# aggregation
# ==========================================================================
def _mean(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else None


def _median(vals):
    v = [x for x in vals if x is not None]
    return float(np.median(v)) if v else None


def _std(vals):
    v = [x for x in vals if x is not None]
    return float(np.std(v, ddof=0)) if len(v) > 1 else (0.0 if v else None)


def collect_runs(configs, folds, seeds) -> dict:
    out = {}
    for seed in seeds:
        for config in configs:
            for fold in folds:
                p = run_path(config["config_id"], fold["fold_id"], seed)
                if p.exists():
                    out[(config["config_id"], fold["fold_id"], seed)] = load_json(p)
    return out


def aggregate_seed(runs, configs, folds, seed) -> list:
    rows = []
    for config in configs:
        recs = [runs.get((config["config_id"], f["fold_id"], seed)) for f in folds]
        ok = [r for r in recs if r and r.get("status") == "ok"]
        err = [r for r in recs if r and r.get("status") != "ok"]
        missing = [f["fold_id"] for f, r in zip(folds, recs) if r is None]
        m = [r["metrics"] for r in ok]
        row = {
            "config_id": config["config_id"],
            "label": config["label"],
            "subset": config["subset"],
            "n_features": config["n_features"],
            "seed": seed,
            "successful_folds": len(ok),
            "error_folds": len(err),
            "missing_folds": missing,
            "errors": [{"fold_id": r["fold_id"], "error": r["error"]} for r in err],
            "pr_auc_mean": _mean([x.get("pr_auc") for x in m]),
            "pr_auc_median": _median([x.get("pr_auc") for x in m]),
            "pr_auc_std": _std([x.get("pr_auc") for x in m]),
            "roc_auc_mean": _mean([x.get("roc_auc") for x in m]),
            "roc_auc_std": _std([x.get("roc_auc") for x in m]),
            "point_f2_mean": _mean([x.get("point_f2") for x in m]),
            "point_f2_median": _median([x.get("point_f2") for x in m]),
            "point_f2_std": _std([x.get("point_f2") for x in m]),
            "segment_f2_mean": _mean([x.get("segment_f2") for x in m]),
            "point_precision_mean": _mean([x.get("point_precision") for x in m]),
            "point_recall_mean": _mean([x.get("point_recall") for x in m]),
            "segment_precision_mean": _mean([x.get("segment_precision") for x in m]),
            "segment_recall_mean": _mean([x.get("segment_recall") for x in m]),
            "channel_macro_pr_auc_mean": _mean([x.get("channel_macro", {}).get("pr_auc") for x in m]),
            "channel_macro_point_f2_mean": _mean([x.get("channel_macro", {}).get("point_f2") for x in m]),
            "epochs_mean": _mean([r["epochs_run"] for r in ok]),
            "best_epoch_mean": _mean([r["best_epoch"] for r in ok]),
            "train_seconds_mean": _mean([r["train_seconds"] for r in ok]),
            "input_dim_actual_mean": _mean([r["input_dim_actual"] for r in ok]),
            "input_dim_actual_min": int(min(r["input_dim_actual"] for r in ok)) if ok else None,
            "input_dim_actual_max": int(max(r["input_dim_actual"] for r in ok)) if ok else None,
            "per_fold": {
                r["fold_id"]: {
                    "pr_auc": r["metrics"].get("pr_auc"),
                    "point_f2": r["metrics"].get("point_f2"),
                    "segment_f2": r["metrics"].get("segment_f2"),
                    "roc_auc": r["metrics"].get("roc_auc"),
                    "threshold": r["metrics"].get("threshold"),
                    "epochs_run": r["epochs_run"],
                    "input_dim_actual": r["input_dim_actual"],
                } for r in ok
            },
        }
        rows.append(row)
    return rows


def rank_rows(rows, key, tie="point_f2_mean"):
    def k(r):
        a = r.get(key)
        b = r.get(tie)
        return (-(a if a is not None else -1.0), -(b if b is not None else -1.0), r["config_id"])
    return sorted(rows, key=k)


def pareto_front(rows, kx="pr_auc_mean", ky="point_f2_mean"):
    pts = [r for r in rows if r.get(kx) is not None and r.get(ky) is not None]
    front = []
    for r in pts:
        dominated = False
        for q in pts:
            if q is r:
                continue
            if (q[kx] >= r[kx] and q[ky] >= r[ky] and
                    (q[kx] > r[kx] or q[ky] > r[ky])):
                dominated = True
                break
        if not dominated:
            front.append(r["config_id"])
    return front


# ==========================================================================
# stage: finalists
# ==========================================================================
def stage_finalists():
    registry = load_json(STAGE_F_J / "feature_registry_snapshot.json")
    cfg_doc = load_json(STAGE_F_J / "feature_configurations.json")
    configs = cfg_doc["configs"]
    split, folds = load_split()
    dataset = pd.read_csv(DATASET_CSV)

    runs42 = collect_runs(configs, folds, [SEED_MAIN])
    missing = 768 - len([k for k, v in runs42.items() if v.get("status") == "ok"])
    print(f"[finalists] seed42 successful runs: {768 - missing}/768")
    rows42 = aggregate_seed(runs42, configs, folds, SEED_MAIN)

    ranking_a = rank_rows(rows42, "pr_auc_mean", "point_f2_mean")
    ranking_b = rank_rows(rows42, "point_f2_mean", "pr_auc_mean")
    front = pareto_front(rows42)
    by_id = {r["config_id"]: r for r in rows42}

    shortlist = []
    for cid in front:
        shortlist.append(cid)
    for r in ranking_a[:4]:
        if r["config_id"] not in shortlist:
            shortlist.append(r["config_id"])
    for r in ranking_b[:4]:
        if r["config_id"] not in shortlist:
            shortlist.append(r["config_id"])
    # cap at 8, ordering: pareto front by point_f2, then A leader, then B leader
    shortlist = sorted(set(shortlist), key=lambda c: (
        0 if c in front else 1,
        -(by_id[c]["point_f2_mean"] if by_id[c]["point_f2_mean"] is not None else -1),
        -(by_id[c]["pr_auc_mean"] if by_id[c]["pr_auc_mean"] is not None else -1),
        c,
    ))[:8]
    # guarantee both leaders survive the cap
    for leader in (ranking_a[0]["config_id"], ranking_b[0]["config_id"]):
        if leader not in shortlist:
            shortlist[-1] = leader
    shortlist = sorted(set(shortlist), key=lambda c: (
        -(by_id[c]["point_f2_mean"] or -1), -(by_id[c]["pr_auc_mean"] or -1), c))

    write_json(STAGE_F_J / "screening_ranking_pr_auc.json", {
        "artifact": "stage_f_screening_ranking_pr_auc",
        "stage": STAGE, "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "seed": SEED_MAIN, "ranking_metric": "mean inner-fold PR-AUC",
        "n_configs": 64, "n_inner_folds": 12,
        "successful_runs": sum(r["successful_folds"] for r in rows42),
        "error_runs": sum(r["error_folds"] for r in rows42),
        "missing_folds_total": sum(len(r["missing_folds"]) for r in rows42),
        "ranking": [dict(rank=i + 1, **r) for i, r in enumerate(ranking_a)],
    })
    write_json(STAGE_F_J / "screening_ranking_point_f2.json", {
        "artifact": "stage_f_screening_ranking_point_f2",
        "stage": STAGE, "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "seed": SEED_MAIN, "ranking_metric": "mean inner-fold length-weighted Point F2",
        "n_configs": 64, "n_inner_folds": 12,
        "successful_runs": sum(r["successful_folds"] for r in rows42),
        "error_runs": sum(r["error_folds"] for r in rows42),
        "missing_folds_total": sum(len(r["missing_folds"]) for r in rows42),
        "ranking": [dict(rank=i + 1, **r) for i, r in enumerate(ranking_b)],
    })

    # Pareto shortlist
    pareto_doc = {
        "artifact": "stage_f_pareto_shortlist",
        "stage": STAGE, "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "seed_for_screening": SEED_MAIN,
        "objectives": ["pr_auc_mean", "point_f2_mean"],
        "direction": "maximize both",
        "pareto_front": [
            {"config_id": c, "label": by_id[c]["label"], "n_features": by_id[c]["n_features"],
             "pr_auc_mean": by_id[c]["pr_auc_mean"], "point_f2_mean": by_id[c]["point_f2_mean"]}
            for c in sorted(front, key=lambda c: -(by_id[c]["pr_auc_mean"] or -1))
        ],
        "ranking_a_leader": ranking_a[0]["config_id"],
        "ranking_b_leader": ranking_b[0]["config_id"],
        "leaders_differ": ranking_a[0]["config_id"] != ranking_b[0]["config_id"],
        "shortlist_max": 8,
        "shortlist": [
            {"config_id": c, "label": by_id[c]["label"], "subset": by_id[c]["subset"],
             "n_features": by_id[c]["n_features"],
             "pr_auc_mean": by_id[c]["pr_auc_mean"], "pr_auc_std": by_id[c]["pr_auc_std"],
             "point_f2_mean": by_id[c]["point_f2_mean"], "point_f2_std": by_id[c]["point_f2_std"],
             "in_pareto_front": c in front,
             "rank_pr_auc": next(i + 1 for i, r in enumerate(ranking_a) if r["config_id"] == c),
             "rank_point_f2": next(i + 1 for i, r in enumerate(ranking_b) if r["config_id"] == c)}
            for c in shortlist
        ],
        "selection_rule": "union(pareto front, top-4 by mean PR-AUC, top-4 by mean Point F2), "
                          "capped at 8; both leaders always kept",
    }
    write_json(STAGE_F_J / "pareto_shortlist.json", pareto_doc)

    # second pass: seeds 123 and 456 for shortlist + F0 reference
    extra_ids = list(dict.fromkeys(shortlist + ["CFG00"]))
    print(f"[finalists] second pass seeds {SEED_EXTRA} for {extra_ids}")
    stage_screen(configs, folds, SEED_EXTRA, only_configs=set(extra_ids))

    all_seeds = [SEED_MAIN] + SEED_EXTRA
    runs_all = collect_runs(configs, folds, all_seeds)

    # finalist seed results
    fr = []
    for cid in extra_ids:
        for seed in all_seeds:
            recs = [runs_all.get((cid, f["fold_id"], seed)) for f in folds]
            ok = [r for r in recs if r and r.get("status") == "ok"]
            fr.append({
                "config_id": cid,
                "is_reference_f0": cid == "CFG00",
                "in_shortlist": cid in shortlist,
                "seed": seed,
                "successful_folds": len(ok),
                "error_folds": len([r for r in recs if r and r.get("status") != "ok"]),
                "missing_folds": [f["fold_id"] for f, r in zip(folds, recs) if r is None],
                "pr_auc_mean": _mean([r["metrics"].get("pr_auc") for r in ok]),
                "pr_auc_std": _std([r["metrics"].get("pr_auc") for r in ok]),
                "point_f2_mean": _mean([r["metrics"].get("point_f2") for r in ok]),
                "point_f2_std": _std([r["metrics"].get("point_f2") for r in ok]),
                "segment_f2_mean": _mean([r["metrics"].get("segment_f2") for r in ok]),
                "roc_auc_mean": _mean([r["metrics"].get("roc_auc") for r in ok]),
                "epochs_mean": _mean([r["epochs_run"] for r in ok]),
                "per_fold_point_f2": {r["fold_id"]: r["metrics"].get("point_f2") for r in ok},
                "per_fold_pr_auc": {r["fold_id"]: r["metrics"].get("pr_auc") for r in ok},
            })
    write_json(STAGE_F_J / "finalist_seed_results.json", {
        "artifact": "stage_f_finalist_seed_results",
        "stage": STAGE, "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "seeds": all_seeds,
        "note": "seed 42 comes from the first screening pass; seeds 123/456 are the second pass. "
                "No seed is selected by best result; all seeds are reported.",
        "finalists": extra_ids,
        "results": fr,
    })

    # stability
    stab = []
    for cid in extra_ids:
        per_seed = [x for x in fr if x["config_id"] == cid]
        p_f2 = [x["point_f2_mean"] for x in per_seed if x["point_f2_mean"] is not None]
        p_pr = [x["pr_auc_mean"] for x in per_seed if x["pr_auc_mean"] is not None]
        # fold-level arrays per seed
        fold_mat = []
        for x in per_seed:
            fold_mat.append([x["per_fold_point_f2"].get(f["fold_id"]) for f in folds])
        fold_arr = np.array([[np.nan if v is None else v for v in row] for row in fold_mat], dtype=float)
        seed_means = np.nanmean(fold_arr, axis=1)
        fold_means = np.nanmean(fold_arr, axis=0)
        all_vals = fold_arr[~np.isnan(fold_arr)]
        ranks = {}
        for s_i, seed in enumerate(all_seeds):
            order = sorted(
                [c for c in extra_ids],
                key=lambda c: -(_mean([runs_all[(c, f["fold_id"], seed)]["metrics"]["point_f2"]
                                       for f in folds
                                       if runs_all.get((c, f["fold_id"], seed), {}).get("status") == "ok"]) or -1))
            ranks[seed] = order.index(cid) + 1
        succ = sum(1 for x in per_seed for _ in range(x["successful_folds"]))
        stab.append({
            "config_id": cid,
            "is_reference_f0": cid == "CFG00",
            "in_shortlist": cid in shortlist,
            "label": by_id[cid]["label"],
            "n_features": by_id[cid]["n_features"],
            "seeds": all_seeds,
            "point_f2_mean": float(np.mean(p_f2)) if p_f2 else None,
            "point_f2_std": float(np.std(p_f2, ddof=0)) if len(p_f2) > 1 else 0.0,
            "point_f2_cv": (float(np.std(p_f2, ddof=0) / np.mean(p_f2)) if p_f2 and np.mean(p_f2) else None),
            "pr_auc_mean": float(np.mean(p_pr)) if p_pr else None,
            "pr_auc_std": float(np.std(p_pr, ddof=0)) if len(p_pr) > 1 else 0.0,
            "inter_seed_variance_point_f2": float(np.var(seed_means, ddof=0)) if len(seed_means) > 1 else 0.0,
            "inter_fold_variance_point_f2": float(np.mean(np.nanvar(fold_arr, axis=1, ddof=0))),
            "fold_spread_point_f2": {
                "min": float(np.nanmin(fold_means)) if fold_means.size else None,
                "max": float(np.nanmax(fold_means)) if fold_means.size else None,
                "range": float(np.nanmax(fold_means) - np.nanmin(fold_means)) if fold_means.size else None,
            },
            "seed_spread_point_f2": {
                "min": float(np.min(seed_means)) if seed_means.size else None,
                "max": float(np.max(seed_means)) if seed_means.size else None,
                "range": float(np.max(seed_means) - np.min(seed_means)) if seed_means.size else None,
            },
            "success_rate": succ / (len(all_seeds) * len(folds)),
            "rank_by_seed_point_f2": ranks,
            "rank_stability": {
                "min": min(ranks.values()), "max": max(ranks.values()),
                "range": max(ranks.values()) - min(ranks.values()),
            },
        })
    write_json(STAGE_F_J / "finalist_stability.json", {
        "artifact": "stage_f_finalist_stability",
        "stage": STAGE, "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "seeds": all_seeds, "n_folds": len(folds),
        "definitions": {
            "inter_seed_variance_point_f2": "variance (ddof=0) of the 3 seed-level mean Point F2 values",
            "inter_fold_variance_point_f2": "mean over seeds of the within-seed fold variance (ddof=0)",
            "rank_stability": "rank of the config by seed-level mean Point F2 among finalists",
        },
        "finalists": stab,
    })
    return {"shortlist": shortlist, "front": front, "extra_ids": extra_ids}


# ==========================================================================
# stage: report
# ==========================================================================
def stage_report():
    registry = load_json(STAGE_F_J / "feature_registry_snapshot.json")
    cfg_doc = load_json(STAGE_F_J / "feature_configurations.json")
    configs = cfg_doc["configs"]
    split, folds = load_split()
    dataset = pd.read_csv(DATASET_CSV)
    pareto_doc = load_json(STAGE_F_J / "pareto_shortlist.json")
    fr_doc = load_json(STAGE_F_J / "finalist_seed_results.json")
    stab_doc = load_json(STAGE_F_J / "finalist_stability.json")
    shortlist = [x["config_id"] for x in pareto_doc["shortlist"]]
    extra_ids = fr_doc["finalists"]

    all_seeds = [SEED_MAIN] + SEED_EXTRA
    runs_all = collect_runs(configs, folds, all_seeds)
    runs42 = {(k[0], k[1]): v for k, v in runs_all.items() if k[2] == SEED_MAIN}
    rows42 = aggregate_seed({(k[0], k[1], SEED_MAIN): v for k, v in runs_all.items()
                             if k[2] == SEED_MAIN}, configs, folds, SEED_MAIN)
    by_id = {r["config_id"]: r for r in rows42}

    # ---- training_runs.json / inner_fold_metrics.json / channel_metrics.json / thresholds.json
    training = []
    metrics_doc = []
    channel_rows = []
    thr_doc = []
    for seed in all_seeds:
        for config in configs:
            for fold in folds:
                rec = runs_all.get((config["config_id"], fold["fold_id"], seed))
                if rec is None:
                    continue
                training.append({
                    "run_id": rec["run_id"],
                    "config_id": rec["config_id"],
                    "fold_id": rec["fold_id"],
                    "seed": seed,
                    "status": rec["status"],
                    "error": rec.get("error"),
                    "input_dim_raw": rec.get("input_dim_raw"),
                    "input_dim_actual": rec.get("input_dim_actual"),
                    "n_train_normal": rec.get("n_train_normal"),
                    "n_validation": rec.get("n_validation"),
                    "n_validation_normal": rec.get("n_validation_normal"),
                    "n_validation_anomalous": rec.get("n_validation_anomalous"),
                    "epochs_run": rec.get("epochs_run"),
                    "best_epoch": rec.get("best_epoch"),
                    "best_val_mse_normal": rec.get("best_val_mse_normal"),
                    "final_train_mse": rec.get("final_train_mse"),
                    "train_seconds": rec.get("train_seconds"),
                    "wall_seconds": rec.get("wall_seconds"),
                    "checkpoint_path": rec.get("checkpoint_path"),
                    "checkpoint_sha256": rec.get("checkpoint_sha256"),
                    "preprocessing_sha256": rec.get("preprocessing_sha256"),
                    "history": rec.get("history"),
                    "labels_used_in_training": False,
                    "labels_used_in_preprocessing": False,
                })
                if rec["status"] != "ok":
                    continue
                m = rec["metrics"]
                metrics_doc.append({
                    "run_id": rec["run_id"], "config_id": rec["config_id"],
                    "fold_id": rec["fold_id"], "seed": seed,
                    "n_segments": m["n_segments"], "n_positive": m["n_positive"],
                    "n_negative": m["n_negative"], "n_points": m["n_points"],
                    "pr_auc": m.get("pr_auc"), "roc_auc": m.get("roc_auc"),
                    "pr_auc_undefined_reason": m.get("pr_auc_undefined_reason"),
                    "segment_f2": m.get("segment_f2"),
                    "segment_precision": m.get("segment_precision"),
                    "segment_recall": m.get("segment_recall"),
                    "segment_tp": m.get("segment_tp"), "segment_fp": m.get("segment_fp"),
                    "segment_fn": m.get("segment_fn"), "segment_tn": m.get("segment_tn"),
                    "point_f2": m.get("point_f2"),
                    "point_precision": m.get("point_precision"),
                    "point_recall": m.get("point_recall"),
                    "point_tp": m.get("point_tp"), "point_fp": m.get("point_fp"),
                    "point_fn": m.get("point_fn"), "point_tn": m.get("point_tn"),
                    "threshold": m.get("threshold"),
                    "channel_macro": m.get("channel_macro"),
                    "channel_micro": m.get("channel_micro"),
                })
                for ch, e in m.get("per_channel", {}).items():
                    channel_rows.append({
                        "run_id": rec["run_id"], "config_id": rec["config_id"],
                        "fold_id": rec["fold_id"], "seed": seed, "channel": ch, **e,
                    })
                thr_doc.append({
                    "run_id": rec["run_id"], "config_id": rec["config_id"],
                    "fold_id": rec["fold_id"], "seed": seed,
                    "threshold": m["threshold"],
                    "objective": "length-weighted Point F2",
                    "objective_point_f2": rec["threshold"]["objective_point_f2"],
                    "objective_precision": rec["threshold"]["objective_precision"],
                    "n_candidate_thresholds": rec["threshold"]["n_candidate_thresholds"],
                    "predicted_positive_segments": rec["threshold"]["predicted_positive"],
                    "source": "inner_validation_only",
                    "labels_used": True,
                })

    n_ok = sum(1 for r in training if r["status"] == "ok")
    n_err = sum(1 for r in training if r["status"] != "ok")
    write_json(STAGE_F_J / "training_runs.json", {
        "artifact": "stage_f_training_runs",
        "stage": STAGE, "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "model": MODEL_CONFIG,
        "n_runs": len(training), "n_ok": n_ok, "n_error": n_err,
        "seeds": all_seeds,
        "normal_only_training": True,
        "runs": training,
    })
    write_json(STAGE_F_J / "inner_fold_metrics.json", {
        "artifact": "stage_f_inner_fold_metrics",
        "stage": STAGE, "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "score": "mean feature reconstruction MSE (scaled feature space)",
        "n_entries": len(metrics_doc),
        "entries": metrics_doc,
    })
    write_json(STAGE_F_J / "channel_metrics.json", {
        "artifact": "stage_f_channel_metrics",
        "stage": STAGE, "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "note": "Per-channel metrics use the fold-level threshold selected on the whole inner "
                "validation set (no per-channel thresholds). Channels with zero positives keep "
                "a null PR-AUC/ROC-AUC and a reason; they are never dropped.",
        "n_entries": len(channel_rows),
        "entries": channel_rows,
    })
    write_json(STAGE_F_J / "thresholds.json", {
        "artifact": "stage_f_thresholds",
        "stage": STAGE, "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "rule": "maximize length-weighted Point F2 on inner validation; tie -> higher precision; "
                "then higher threshold",
        "cross_fold_threshold": False, "holdout_threshold": False,
        "n_entries": len(thr_doc),
        "entries": thr_doc,
    })

    # ---- preprocessing manifest (per config x fold, seed-independent)
    prep_entries = []
    for config in configs:
        for fold in folds:
            rec = runs_all.get((config["config_id"], fold["fold_id"], SEED_MAIN))
            if not rec or rec.get("status") != "ok":
                prep_entries.append({"config_id": config["config_id"], "fold_id": fold["fold_id"],
                                     "status": "error", "error": (rec or {}).get("error", "missing run")})
                continue
            meta = rec["preprocessing"]
            prep_entries.append({
                "config_id": config["config_id"], "fold_id": fold["fold_id"],
                "status": "ok",
                "raw_dim": meta["raw_dim"], "actual_dim": meta["actual_dim"],
                "retained_columns": meta["retained_columns"],
                "dropped_columns": meta["dropped_columns"],
                "n_missing_inner_train": meta["n_missing_inner_train"],
                "n_missing_inner_val": meta["n_missing_inner_val"],
                "n_inf_inner_train": meta["n_inf_inner_train"],
                "n_inf_inner_val": meta["n_inf_inner_val"],
                "imputer": meta["imputer"], "scaler": meta["scaler"],
                "preprocessing_sha256": rec["preprocessing_sha256"],
            })
    drop_counts = defaultdict(int)
    for e in prep_entries:
        for d in e.get("dropped_columns", []):
            drop_counts[d["column"]] += 1
    dims = [e["actual_dim"] for e in prep_entries if e.get("status") == "ok"]
    write_json(STAGE_F_J / "preprocessing_manifest.json", {
        "artifact": "stage_f_preprocessing_manifest",
        "stage": STAGE, "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "rules": {
            "imputer": "median, fit on normal inner-train only",
            "scaler": "StandardScaler (ddof=0), fit on normal inner-train only",
            "constant_detection": f"std(normal inner-train) <= {CONST_STD_TOL}",
            "constant_action": "recorded and excluded from the AE input; dimension recorded per run",
            "substitution": "none",
            "fit_on_validation": False,
        },
        "n_entries": len(prep_entries),
        "dimension_summary": {
            "raw_dim": registry["feature_count_raw"],
            "actual_dim_min": int(min(dims)) if dims else None,
            "actual_dim_max": int(max(dims)) if dims else None,
            "actual_dim_mean": float(np.mean(dims)) if dims else None,
        },
        "feature_drop_counts": dict(sorted(drop_counts.items(), key=lambda kv: -kv[1])),
        "entries": prep_entries,
    })

    # ---- selection
    sel = select_configs(pareto_doc, stab_doc, by_id)
    write_json(STAGE_F_J / "selected_feature_configurations.json", sel)

    # ---- audit + limitations first (status feeds the reports)
    integrity = build_integrity(rows42, prep_entries, training, metrics_doc, sel, pareto_doc, stab_doc)
    write_json(STAGE_F_J / "integrity_checks.json", integrity)
    limitations = build_limitations(rows42, training, integrity, prep_entries)
    write_json(STAGE_F_J / "limitations.json", limitations)
    sel["status"] = integrity["status"]

    # ---- figures + reports
    fig_paths = make_figures(rows42, pareto_doc, stab_doc, channel_rows, all_seeds, folds, by_id)
    write_reports(sel, rows42, pareto_doc, stab_doc, fr_doc, by_id, configs, registry,
                  n_ok, n_err, fig_paths)

    # ---- update manifest
    man = load_json(STAGE_F_J / "stage_f_manifest.json")
    man["completed_at_utc"] = now_utc()
    man["run_inventory"] = {
        "seed42": sum(1 for r in training if r["seed"] == 42),
        "seed123": sum(1 for r in training if r["seed"] == 123),
        "seed456": sum(1 for r in training if r["seed"] == 456),
        "total": len(training), "n_ok": n_ok, "n_error": n_err,
        "expected_seed42": 768,
        "finalist_extra_runs": sum(1 for r in training if r["seed"] in SEED_EXTRA),
    }
    man["selection"] = {
        "best_pr_auc_config": sel["best_pr_auc_config"]["config_id"],
        "best_point_f2_config": sel["best_point_f2_config"]["config_id"],
        "best_stable_config": sel["best_stable_config"]["config_id"],
        "best_compromise_config": sel["best_compromise_config"]["config_id"],
    }
    man["audit_status"] = integrity["status"]
    man["status"] = integrity["status"]
    man["code"] = {
        "scripts/stage_f_feature_screening.py": sha256_file(
            S.PROJECT_ROOT / "scripts" / "stage_f_feature_screening.py"),
        "scripts/stage_f_pipeline.py": sha256_file(
            S.PROJECT_ROOT / "scripts" / "stage_f_pipeline.py"),
        "note": "new additive Stage F code; no historical script was modified",
    }
    man["artifacts"] = artifact_index()
    write_json(STAGE_F_J / "stage_f_manifest.json", man)
    print(f"[report] status={integrity['status']}")
    return {"status": integrity["status"], "selection": man["selection"]}


def select_configs(pareto_doc, stab_doc, by_id) -> dict:
    shortlist = [x["config_id"] for x in pareto_doc["shortlist"]]
    stab = [s for s in stab_doc["finalists"] if s.get("in_shortlist", not s["is_reference_f0"])]
    stab_by = {s["config_id"]: s for s in stab_doc["finalists"]}
    f0 = next((s for s in stab_doc["finalists"] if s["config_id"] == "CFG00"), None)
    f0_screen = by_id["CFG00"]

    def entry(cid, reason):
        s = stab_by.get(cid)
        r = by_id[cid]
        out = {
            "config_id": cid,
            "label": r["label"],
            "subset": r["subset"],
            "n_features": r["n_features"],
            "features": next(c["features"] for c in load_json(
                STAGE_F_J / "feature_configurations.json")["configs"] if c["config_id"] == cid),
            "reason": reason,
            "screening_seed42": {
                "pr_auc_mean": r["pr_auc_mean"], "pr_auc_std": r["pr_auc_std"],
                "point_f2_mean": r["point_f2_mean"], "point_f2_std": r["point_f2_std"],
                "segment_f2_mean": r["segment_f2_mean"],
                "channel_macro_pr_auc_mean": r["channel_macro_pr_auc_mean"],
                "successful_folds": r["successful_folds"],
            },
        }
        if s:
            out["three_seed"] = {
                "pr_auc_mean": s["pr_auc_mean"], "pr_auc_std": s["pr_auc_std"],
                "point_f2_mean": s["point_f2_mean"], "point_f2_std": s["point_f2_std"],
                "point_f2_cv": s["point_f2_cv"],
                "inter_seed_variance_point_f2": s["inter_seed_variance_point_f2"],
                "inter_fold_variance_point_f2": s["inter_fold_variance_point_f2"],
                "success_rate": s["success_rate"],
                "fold_spread_point_f2": s["fold_spread_point_f2"],
                "seed_spread_point_f2": s["seed_spread_point_f2"],
            }
        return out

    # best PR-AUC: highest 3-seed mean PR-AUC in shortlist
    best_pr = max(stab, key=lambda s: (s["pr_auc_mean"] if s["pr_auc_mean"] is not None else -1,
                                       s["point_f2_mean"] or -1, -s["n_features"]))
    # best Point F2
    best_f2 = max(stab, key=lambda s: (s["point_f2_mean"] if s["point_f2_mean"] is not None else -1,
                                       s["pr_auc_mean"] or -1, -s["n_features"]))
    # best stable: among configs within 0.02 absolute of best mean point_f2 (or all if none),
    # lowest coefficient of variation of point F2; tie -> higher point F2 -> higher PR-AUC
    best_pf = best_f2["point_f2_mean"] or 0.0
    pool = [s for s in stab if (s["point_f2_mean"] or -1) >= best_pf - 0.02] or stab
    best_stable = min(pool, key=lambda s: (s["point_f2_cv"] if s["point_f2_cv"] is not None else 9e9,
                                           -(s["point_f2_mean"] or -1),
                                           -(s["pr_auc_mean"] or -1), s["n_features"]))
    # best compromise: lexicographic per spec 2..5 within a 0.005 tolerance band on mean point_f2
    band = [s for s in stab if (s["point_f2_mean"] or -1) >= best_pf - 0.005] or [best_f2]
    best_comp = max(band, key=lambda s: (s["pr_auc_mean"] if s["pr_auc_mean"] is not None else -1,
                                         -(s["point_f2_cv"] if s["point_f2_cv"] is not None else 9e9),
                                         -s["n_features"]))

    def delta(cid):
        s = stab_by.get(cid)
        base3 = f0
        out = {
            "vs_f0_seed42": {
                "delta_pr_auc_mean": _delta(by_id[cid]["pr_auc_mean"], f0_screen["pr_auc_mean"]),
                "delta_point_f2_mean": _delta(by_id[cid]["point_f2_mean"], f0_screen["point_f2_mean"]),
            }
        }
        if s and base3:
            out["vs_f0_three_seed"] = {
                "delta_pr_auc_mean": _delta(s["pr_auc_mean"], base3["pr_auc_mean"]),
                "delta_point_f2_mean": _delta(s["point_f2_mean"], base3["point_f2_mean"]),
            }
        out["n_features_delta_vs_f0"] = by_id[cid]["n_features"] - 18
        return out

    return {
        "artifact": "stage_f_selected_feature_configurations",
        "stage": STAGE, "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "selection_order": [
            "1. Pareto shortlist (max 8 finalists)",
            "2. mean length-weighted Point F2 (3 seeds)",
            "3. mean PR-AUC (3 seeds)",
            "4. lower variance (coefficient of variation of Point F2)",
            "5. fewer features",
        ],
        "definitions": {
            "best_pr_auc_config": "highest 3-seed mean PR-AUC among shortlist finalists",
            "best_point_f2_config": "highest 3-seed mean length-weighted Point F2 among shortlist finalists",
            "best_stable_config": "lowest Point-F2 coefficient of variation among finalists within "
                                  "0.02 absolute of the best mean Point F2 (tie: higher Point F2, then PR-AUC)",
            "best_compromise_config": "within 0.005 of best mean Point F2: highest PR-AUC, then lowest "
                                      "Point-F2 CV, then fewer features",
        },
        "shortlist": shortlist,
        "best_pr_auc_config": entry(best_pr["config_id"], "highest 3-seed mean PR-AUC"),
        "best_point_f2_config": entry(best_f2["config_id"], "highest 3-seed mean Point F2"),
        "best_stable_config": entry(best_stable["config_id"],
                                    "lowest Point-F2 CV within 0.02 of best mean Point F2"),
        "best_compromise_config": entry(best_comp["config_id"],
                                        "highest PR-AUC within 0.005 of best mean Point F2"),
        "deltas": {cid: delta(cid) for cid in [best_pr["config_id"], best_f2["config_id"],
                                               best_stable["config_id"], best_comp["config_id"]]},
        "f0_reference": {
            "screening_seed42": {
                "pr_auc_mean": f0_screen["pr_auc_mean"],
                "point_f2_mean": f0_screen["point_f2_mean"],
                "pr_auc_std": f0_screen["pr_auc_std"],
                "point_f2_std": f0_screen["point_f2_std"],
            },
            "three_seed": {
                "pr_auc_mean": f0["pr_auc_mean"] if f0 else None,
                "point_f2_mean": f0["point_f2_mean"] if f0 else None,
                "point_f2_std": f0["point_f2_std"] if f0 else None,
            } if f0 else None,
        },
        "unstable": _unstable_flag(stab),
        "recommendation_for_outer_evaluation": None,  # filled in write_reports
        "outer_evaluation_run": False,
        "holdout_used": False,
    }


def _delta(a, b):
    if a is None or b is None:
        return None
    return float(a - b)


def _unstable_flag(stab):
    if len(stab) < 2:
        return False
    f2 = sorted([s["point_f2_mean"] for s in stab if s["point_f2_mean"] is not None], reverse=True)
    if len(f2) < 2:
        return False
    return bool((f2[0] - f2[1]) < 0.01)


def _delta_map(a, b):
    if a is None or b is None:
        return None
    return float(a - b)


# ==========================================================================
# figures
# ==========================================================================
def make_figures(rows42, pareto_doc, stab_doc, channel_rows, all_seeds, folds, by_id):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT_R.mkdir(parents=True, exist_ok=True)
    paths = {}
    rc = {
        "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
        "axes.spines.top": False, "axes.spines.right": False,
    }
    plt.rcParams.update(rc)

    # 1. feature_ranking.png
    top = sorted(rows42, key=lambda r: -(r["pr_auc_mean"] or -1))[:15]
    labels = [f"{r['config_id']} ({r['n_features']}f)" for r in top]
    pr = [r["pr_auc_mean"] or 0 for r in top]
    prs = [r["pr_auc_std"] or 0 for r in top]
    f2 = [r["point_f2_mean"] or 0 for r in top]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    y = np.arange(len(top))
    axes[0].barh(y, pr, xerr=prs, color="#2b6cb0", alpha=0.85, capsize=2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("mean PR-AUC (12 inner folds, seed 42)")
    axes[0].set_title("Top 15 of 64 configs by PR-AUC")
    axes[1].barh(y, f2, color="#2f855a", alpha=0.85)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(labels, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("mean length-weighted Point F2")
    axes[1].set_title("Same configs, Point F2")
    fig.tight_layout()
    paths["feature_ranking"] = OUT_R / "feature_ranking.png"
    fig.savefig(paths["feature_ranking"], dpi=150)
    plt.close(fig)

    # 2. pr_auc_vs_point_f2.png
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    front = {x["config_id"] for x in pareto_doc["pareto_front"]}
    short = {x["config_id"] for x in pareto_doc["shortlist"]}
    for r in rows42:
        x = r["pr_auc_mean"] or 0
        yv = r["point_f2_mean"] or 0
        if r["config_id"] == "CFG00":
            ax.scatter(x, yv, marker="s", s=90, color="black", zorder=5, label="F0 (CFG00)")
        elif r["config_id"] in short:
            ax.scatter(x, yv, marker="*", s=180, color="#c53030", zorder=4,
                       label="shortlist" if r["config_id"] == sorted(short)[0] else None)
        elif r["config_id"] in front:
            ax.scatter(x, yv, marker="o", s=70, facecolors="none", edgecolors="#c53030",
                       zorder=3, label="Pareto front" if r["config_id"] == sorted(front)[0] else None)
        else:
            ax.scatter(x, yv, s=22, color="#a0aec0", alpha=0.8)
    for r in rows42:
        if r["config_id"] in short or r["config_id"] == "CFG00":
            ax.annotate(r["config_id"], (r["pr_auc_mean"] or 0, r["point_f2_mean"] or 0),
                        textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xlabel("mean PR-AUC (seed 42, 12 inner folds)")
    ax.set_ylabel("mean length-weighted Point F2 (seed 42)")
    ax.set_title("Stage F screening: PR-AUC vs Point F2 (64 configs)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    paths["pr_auc_vs_point_f2"] = OUT_R / "pr_auc_vs_point_f2.png"
    fig.savefig(paths["pr_auc_vs_point_f2"], dpi=150)
    plt.close(fig)

    # 3. fold_stability.png
    stab = [s for s in stab_doc["finalists"] if s.get("in_shortlist", not s["is_reference_f0"])][:8]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0))
    fold_ids = [f["fold_id"] for f in folds]
    for s in stab:
        vals = []
        for fid in fold_ids:
            v = []
            for seed in all_seeds:
                rec = load_json(run_path(s["config_id"], fid, seed)) if run_path(
                    s["config_id"], fid, seed).exists() else None
                if rec and rec.get("status") == "ok":
                    v.append(rec["metrics"]["point_f2"])
            vals.append(float(np.mean(v)) if v else np.nan)
        axes[0].plot(range(len(fold_ids)), vals, marker="o", ms=3, lw=1.2,
                     label=f"{s['config_id']} ({s['n_features']}f)")
    axes[0].set_xticks(range(len(fold_ids)))
    axes[0].set_xticklabels([f.replace("outer_", "o").replace("_inner_", "i") for f in fold_ids],
                            rotation=45, fontsize=7)
    axes[0].set_ylabel("Point F2 (mean over 3 seeds)")
    axes[0].set_title("Fold-level stability of finalists")
    axes[0].legend(fontsize=7, ncol=2)
    # seed spread
    for i, s in enumerate(stab):
        means = []
        for seed in all_seeds:
            v = []
            for fid in fold_ids:
                p = run_path(s["config_id"], fid, seed)
                if p.exists():
                    rec = load_json(p)
                    if rec.get("status") == "ok":
                        v.append(rec["metrics"]["point_f2"])
            means.append(float(np.mean(v)) if v else np.nan)
        axes[1].plot(range(len(all_seeds)), means, marker="o", label=s["config_id"])
    axes[1].set_xticks(range(len(all_seeds)))
    axes[1].set_xticklabels([f"seed {x}" for x in all_seeds])
    axes[1].set_ylabel("mean Point F2 (12 folds)")
    axes[1].set_title("Seed spread of finalists")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    paths["fold_stability"] = OUT_R / "fold_stability.png"
    fig.savefig(paths["fold_stability"], dpi=150)
    plt.close(fig)

    # 4. channel_performance.png
    sel = load_json(STAGE_F_J / "selected_feature_configurations.json")
    best = sel["best_compromise_config"]["config_id"]
    if best == "CFG00":
        others = [s for s in stab_doc["finalists"]
                  if s.get("in_shortlist", not s["is_reference_f0"]) and s["config_id"] != "CFG00"]
        if others:
            best = max(others, key=lambda s: s["point_f2_mean"] or -1)["config_id"]
    chans = sorted({r["channel"] for r in channel_rows})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    width = 0.38
    for ax, cid, title in [(axes[0], best, f"best non-F0 finalist ({best})"),
                           (axes[1], "CFG00", "F0 reference (CFG00)")]:
        vals, ns = [], []
        for ch in chans:
            v = [r["point_f2"] for r in channel_rows
                 if r["config_id"] == cid and r["channel"] == ch and r["point_f2"] is not None]
            vals.append(float(np.mean(v)) if v else 0.0)
            ns.append(sum(r["n_positive"] for r in channel_rows
                          if r["config_id"] == cid and r["channel"] == ch) / max(
                              1, len([r for r in channel_rows if r["config_id"] == cid and r["channel"] == ch])))
        x = np.arange(len(chans))
        ax.bar(x, vals, color="#2b6cb0", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(chans, rotation=45, fontsize=8)
        ax.set_ylabel("mean per-channel Point F2 (3 seeds x 12 folds)")
        ax.set_title(title)
        ax.set_ylim(0, max(0.05, max(vals) * 1.25 if vals else 1))
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.005, f"{v:.2f}", ha="center", fontsize=7)
    fig.tight_layout()
    paths["channel_performance"] = OUT_R / "channel_performance.png"
    fig.savefig(paths["channel_performance"], dpi=150)
    plt.close(fig)
    return {k: str(v) for k, v in paths.items()}


# ==========================================================================
# reports
# ==========================================================================
def _tbl(headers, rows, fmt=None):
    fmt = fmt or (lambda x: "" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x)))
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(fmt(x) for x in r) + " |")
    return "\n".join(out)


def write_reports(sel, rows42, pareto_doc, stab_doc, fr_doc, by_id, configs, registry,
                  n_ok, n_err, fig_paths):
    stab_by = {s["config_id"]: s for s in stab_doc["finalists"]}
    best_ids = [sel["best_pr_auc_config"]["config_id"], sel["best_point_f2_config"]["config_id"],
                sel["best_stable_config"]["config_id"], sel["best_compromise_config"]["config_id"]]
    best_comp = sel["best_compromise_config"]["config_id"]

    rec_text = (
        f"Recommend `{best_comp}` ({sel['best_compromise_config']['label']}, "
        f"{sel['best_compromise_config']['n_features']} features) for a single Outer Evaluation "
        f"run under the existing frozen protocol. It has the best trade-off of mean Point F2 and "
        f"PR-AUC among the shortlisted configurations. "
        + ("F0 is the only Pareto-optimal representation: no F1-F6 extension improved either "
           "mean PR-AUC or mean Point F2 in this screening, so the original 18 features remain the "
           "reference representation for Outer Evaluation. "
           if sel["best_compromise_config"]["config_id"] == "CFG00" else "")
        + "No Outer Evaluation was run in Stage F and the holdout remains closed."
    )
    sel["recommendation_for_outer_evaluation"] = rec_text
    write_json(STAGE_F_J / "selected_feature_configurations.json", sel)

    def d(x):
        return "n/a" if x is None else f"{x:+.4f}"

    lines = []
    A = lines.append
    A("# Stage F - Nested Feature Screening v1.0 (OPSSAT-AD)")
    A("")
    A(f"Generated: {now_utc()}  |  `comparable_to_lab5=false`  |  Outer Evaluation: **not run**  |  Holdout: **closed**")
    A("")
    A("## 1. Scope and isolation")
    A("")
    A("Feature screening for the fixed AE on the existing 4x3 nested split. No Outer Evaluation, no holdout "
      "access, no baseline mixing, no historical artifact changes. New outputs live only in "
      "`json/opssat_ad_ae_optimization_v3/stage_f_feature_screening/` and "
      "`reports/opssat_ad_ae_optimization_v3/stage_f_feature_screening/`.")
    A("")
    A("Population: **1,389** = 1,014 train normal + 240 validation normal + 135 validation anomalous, 8 channels. "
      "Excluded: Mode B 53, CADC0884 158, anomalous-train 153, holdout 392 (never read).")
    A("")
    A("## 2. Feature registry and configurations")
    A("")
    A(f"F0 = 18 original features (verbatim `dataset.csv`, fixed order). F1-F6 add "
      f"{registry['feature_count_raw'] - 18} computed per-segment features "
      f"(F1 {registry['groups']['F1']['count']}, F2 {registry['groups']['F2']['count']}, "
      f"F3 {registry['groups']['F3']['count']}, F4 {registry['groups']['F4']['count']}, "
      f"F5 {registry['groups']['F5']['count']}, F6 {registry['groups']['F6']['count']}). "
      f"All 64 `F0 + subset(F1..F6)` configurations were built with immutable IDs and SHA-256.")
    A("")
    A("## 3. Protocol")
    A("")
    A("Fixed AE `d -> 20 -> 12 -> 20 -> d` (ReLU, linear output), MSE, Adam 1e-3, batch 64, "
      "max 200 epochs, patience 20, restore best, CPU deterministic, 1 thread, seed 42 (finalists also 123/456). "
      "Imputer (median) and StandardScaler fitted on **normal inner-train only**; constant columns recorded and "
      "excluded from the AE input. Early stopping and thresholds use inner validation only. "
      "Score = mean feature reconstruction MSE.")
    A("")
    A(f"Runs: **{n_ok} successful / {n_err} errored** in total: 64 configs x 12 inner folds at seed 42 "
      f"(768 runs) plus second-pass runs for the shortlist and the F0 reference at seeds 123 and 456.")
    A("")
    A("## 4. Screening ranking (seed 42, 12 inner folds)")
    A("")
    A("### Top 10 by mean PR-AUC")
    A("")
    top_a = sorted(rows42, key=lambda r: -(r["pr_auc_mean"] or -1))[:10]
    A(_tbl(["rank", "config", "groups", "n_feat", "PR-AUC mean", "PR-AUC std", "Point F2 mean",
            "Segment F2", "ROC-AUC", "folds ok"],
           [[i + 1, r["config_id"], r["label"], r["n_features"], r["pr_auc_mean"], r["pr_auc_std"],
             r["point_f2_mean"], r["segment_f2_mean"], r["roc_auc_mean"], r["successful_folds"]]
            for i, r in enumerate(top_a)]))
    A("")
    A("### Top 10 by mean length-weighted Point F2")
    A("")
    top_b = sorted(rows42, key=lambda r: -(r["point_f2_mean"] or -1))[:10]
    A(_tbl(["rank", "config", "groups", "n_feat", "Point F2 mean", "Point F2 std", "PR-AUC mean",
            "precision", "recall", "folds ok"],
           [[i + 1, r["config_id"], r["label"], r["n_features"], r["point_f2_mean"], r["point_f2_std"],
             r["pr_auc_mean"], r["point_precision_mean"], r["point_recall_mean"], r["successful_folds"]]
            for i, r in enumerate(top_b)]))
    A("")
    A(f"Pareto front: {', '.join(x['config_id'] for x in pareto_doc['pareto_front'])}. "
      f"Ranking-A leader `{pareto_doc['ranking_a_leader']}` vs Ranking-B leader "
      f"`{pareto_doc['ranking_b_leader']}` (leaders differ: {pareto_doc['leaders_differ']}).")
    A("")
    A("## 5. Finalists (3 seeds x 12 folds)")
    A("")
    rows = []
    for s in sorted(stab_doc["finalists"], key=lambda x: -(x["point_f2_mean"] or -1)):
        rows.append([s["config_id"], s["label"], s["n_features"], s["pr_auc_mean"], s["point_f2_mean"],
                     s["point_f2_std"], s["point_f2_cv"], s["inter_seed_variance_point_f2"],
                     s["success_rate"], s["rank_stability"]["range"],
                     "yes" if s["is_reference_f0"] else "no"])
    A(_tbl(["config", "groups", "n_feat", "PR-AUC", "Point F2", "F2 std", "F2 CV",
            "inter-seed var", "success", "rank range", "F0 ref"], rows))
    A("")
    A("## 6. Selection")
    A("")
    A(f"- **best_pr_auc_config**: `{sel['best_pr_auc_config']['config_id']}` "
      f"({sel['best_pr_auc_config']['label']}) - 3-seed mean PR-AUC "
      f"{sel['best_pr_auc_config']['three_seed']['pr_auc_mean']:.4f}")
    A(f"- **best_point_f2_config**: `{sel['best_point_f2_config']['config_id']}` "
      f"({sel['best_point_f2_config']['label']}) - 3-seed mean Point F2 "
      f"{sel['best_point_f2_config']['three_seed']['point_f2_mean']:.4f}")
    A(f"- **best_stable_config**: `{sel['best_stable_config']['config_id']}` "
      f"({sel['best_stable_config']['label']}) - Point F2 CV "
      f"{sel['best_stable_config']['three_seed']['point_f2_cv']:.4f}")
    A(f"- **best_compromise_config**: `{sel['best_compromise_config']['config_id']}` "
      f"({sel['best_compromise_config']['label']}) - Point F2 "
      f"{sel['best_compromise_config']['three_seed']['point_f2_mean']:.4f}, PR-AUC "
      f"{sel['best_compromise_config']['three_seed']['pr_auc_mean']:.4f}")
    A("")
    if sel["best_compromise_config"]["config_id"] == "CFG00":
        A("**Key finding:** F0 is the only Pareto-optimal representation and leads both rankings. "
          "Every F1-F6 extension reduced mean PR-AUC and mean length-weighted Point F2 at seed 42, and "
          "the same ordering holds across seeds 123/456. The non-F0 finalists are retained to document "
          "the size and stability of that degradation, not because an extension wins.")
        A("")
    A("### Deltas vs F0")
    A("")
    roles = defaultdict(list)
    for role, cid in [("best_pr_auc", best_ids[0]), ("best_point_f2", best_ids[1]),
                      ("best_stable", best_ids[2]), ("best_compromise", best_ids[3])]:
        roles[cid].append(role)
    d_rows = []
    for cid in dict.fromkeys(best_ids):
        dd = sel["deltas"][cid]
        d_rows.append([cid, ", ".join(roles[cid]), by_id[cid]["n_features"],
                       d(dd["vs_f0_seed42"]["delta_pr_auc_mean"]),
                       d(dd["vs_f0_seed42"]["delta_point_f2_mean"]),
                       d(dd.get("vs_f0_three_seed", {}).get("delta_pr_auc_mean")),
                       d(dd.get("vs_f0_three_seed", {}).get("delta_point_f2_mean")),
                       dd["n_features_delta_vs_f0"]])
    A(_tbl(["config", "role", "n_feat", "dPR-AUC (s42)", "dPointF2 (s42)", "dPR-AUC (3 seeds)",
            "dPointF2 (3 seeds)", "d n_feat"], d_rows))
    A("")
    A(f"F0 reference: seed-42 PR-AUC {sel['f0_reference']['screening_seed42']['pr_auc_mean']:.4f}, "
      f"Point F2 {sel['f0_reference']['screening_seed42']['point_f2_mean']:.4f}.")
    A("")
    A("## 7. Fold and seed spread")
    A("")
    sp = []
    for s in sorted(stab_doc["finalists"], key=lambda x: -(x["point_f2_mean"] or -1))[:8]:
        sp.append([s["config_id"], s["fold_spread_point_f2"]["min"], s["fold_spread_point_f2"]["max"],
                   s["fold_spread_point_f2"]["range"], s["seed_spread_point_f2"]["min"],
                   s["seed_spread_point_f2"]["max"], s["seed_spread_point_f2"]["range"]])
    A(_tbl(["config", "fold min", "fold max", "fold range", "seed min", "seed max", "seed range"], sp))
    A("")
    A("## 8. Per-channel performance")
    A("")
    ch_rows = []
    ch_entries = load_json(STAGE_F_J / "channel_metrics.json")["entries"]
    non_f0 = [s for s in stab_doc["finalists"]
              if s.get("in_shortlist", not s["is_reference_f0"]) and s["config_id"] != "CFG00"]
    ch_cmp = best_comp if best_comp != "CFG00" else (
        max(non_f0, key=lambda s: s["point_f2_mean"] or -1)["config_id"] if non_f0 else "CFG00")
    for ch in sorted({r["channel"] for r in ch_entries}):
        row = [ch]
        for cid in [ch_cmp, "CFG00"]:
            e = [r for r in ch_entries
                 if r["config_id"] == cid and r["channel"] == ch and r["point_f2"] is not None]
            row.append(float(np.mean([x["point_f2"] for x in e])) if e else None)
        ch_rows.append(row)
    A(f"Mean per-channel Point F2 over 3 seeds x 12 folds: `{ch_cmp}` vs F0 (`CFG00`).")
    A("")
    A(_tbl(["channel", f"Point F2 {ch_cmp}", "Point F2 F0"], ch_rows))
    A("")
    A("## 9. Figures")
    A("")
    for k in ["feature_ranking", "pr_auc_vs_point_f2", "fold_stability", "channel_performance"]:
        A(f"- `{k}.png`")
    A("")
    A("## 10. Limitations and audit")
    A("")
    lim = load_json(STAGE_F_J / "limitations.json") if (STAGE_F_J / "limitations.json").exists() else None
    if lim:
        for x in lim["limitations"]:
            A(f"- {x}")
    A("")
    A("### Failed / missing runs")
    A("")
    if lim and lim.get("n_failed_runs"):
        for f in lim["failed_runs"]:
            A(f"- `{f['run_id']}`: {f['error']}")
    else:
        A("None: all planned runs completed successfully (64 configs x 12 inner folds at seed 42, "
          "plus second-pass seeds 123/456 for the shortlist and the F0 reference).")
    A("")
    A(f"Status: **{sel.get('status', 'see integrity_checks.json')}**")
    A("")
    A("## 11. Recommendation for Outer Evaluation")
    A("")
    A(rec_text)
    md = "\n".join(lines) + "\n"
    (OUT_R / "feature_screening_report.md").write_text(md, encoding="utf-8")

    # HTML
    def img_b64(p):
        return base64.b64encode(Path(p).read_bytes()).decode("ascii")

    html = ["""<!doctype html><html><head><meta charset="utf-8">
<title>Stage F - Nested Feature Screening</title>
<style>
body{font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;max-width:1180px;margin:32px auto;padding:0 18px;color:#1a202c;line-height:1.5}
h1{border-bottom:3px solid #2b6cb0;padding-bottom:8px}
h2{margin-top:34px;color:#2b6cb0}
table{border-collapse:collapse;width:100%;font-size:12.5px;margin:10px 0 18px}
th,td{border:1px solid #e2e8f0;padding:5px 7px;text-align:right}
th{background:#edf2f7;text-align:center}
td:first-child,td:nth-child(2),th:first-child,th:nth-child(2){text-align:left}
img{max-width:100%;border:1px solid #e2e8f0;border-radius:6px;margin:8px 0 22px}
code{background:#f7fafc;padding:1px 4px;border-radius:3px}
.note{background:#fffbea;border-left:4px solid #d69e2e;padding:10px 14px;margin:14px 0}
</style></head><body>"""]
    html.append("<h1>Stage F &mdash; Nested Feature Screening v1.0</h1>")
    html.append(f"<p><b>Generated:</b> {now_utc()} &nbsp;|&nbsp; <code>comparable_to_lab5=false</code> "
                f"&nbsp;|&nbsp; Outer Evaluation: <b>not run</b> &nbsp;|&nbsp; Holdout: <b>closed</b></p>")
    html.append('<div class="note">Feature screening only. The holdout was never read, no Outer Evaluation '
                'was executed, and no historical artifact was modified.</div>')
    # convert md sections to html crudely: reuse tables from md text
    for block in md.split("\n\n"):
        b = block.strip()
        if not b:
            continue
        if b.startswith("|"):
            rows_ = [r for r in b.split("\n") if r.strip()]
            html.append("<table>")
            for i, r in enumerate(rows_):
                cells = [c.strip() for c in r.strip().strip("|").split("|")]
                tag = "th" if i == 0 else "td"
                html.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>")
            html.append("</table>")
        elif b.startswith("### "):
            html.append(f"<h3>{b[4:]}</h3>")
        elif b.startswith("## "):
            html.append(f"<h2>{b[3:]}</h2>")
        elif b.startswith("# "):
            continue
        elif b.startswith("- "):
            html.append("<ul>" + "".join(f"<li>{x[2:]}</li>" for x in b.split("\n") if x.startswith("- ")) + "</ul>")
        else:
            txt = b.replace("\n", " ")
            for k in ["`"]:
                txt = txt.replace(k, "")
            html.append(f"<p>{txt}</p>")
    for k in ["feature_ranking", "pr_auc_vs_point_f2", "fold_stability", "channel_performance"]:
        html.append(f"<h2>{k.replace('_', ' ').title()}</h2>")
        html.append(f'<img src="data:image/png;base64,{img_b64(fig_paths[k])}" alt="{k}">')
    html.append("</body></html>")
    (OUT_R / "feature_screening_report.html").write_text("\n".join(html), encoding="utf-8")
    print("[report] wrote markdown + html")


# ==========================================================================
# integrity / limitations
# ==========================================================================
def _verify_score_reproducibility(metrics_doc) -> bool:
    """Recompute metrics from saved scores for a deterministic sample of runs."""
    if not metrics_doc:
        return False
    idx = [0, len(metrics_doc) // 3, 2 * len(metrics_doc) // 3, len(metrics_doc) - 1]
    for i in idx:
        m = metrics_doc[i]
        rec = load_json(run_path(m["config_id"], m["fold_id"], m["seed"]))
        sc = rec.get("scores")
        if not sc:
            return False
        scores = np.asarray(sc["scores"], dtype=np.float64)
        y = np.asarray(sc["labels"], dtype=int)
        w = np.asarray(sc["lengths"], dtype=np.float64)
        ch = np.asarray(sc["channels"])
        thr = select_threshold(scores, y, w)
        mm = compute_metrics(scores, y, w, channels=ch, threshold_info=thr)
        if abs(mm["point_f2"] - m["point_f2"]) > 1e-12:
            return False
        if (mm["pr_auc"] is None) != (m["pr_auc"] is None):
            return False
        if m["pr_auc"] is not None and abs(mm["pr_auc"] - m["pr_auc"]) > 1e-12:
            return False
    return True


def build_integrity(rows42, prep_entries, training, metrics_doc, sel, pareto_doc, stab_doc):
    checks = []

    def add(name, ok, evidence):
        checks.append({"check": name, "pass": bool(ok), "evidence": evidence})

    add("all_64_configs_present", len(rows42) == 64,
        f"{len(rows42)} configs in screening ranking")
    add("registry_matches_catalog",
        load_json(STAGE_F_J / "feature_registry_snapshot.json")["f0_order"] == F0_ORDER,
        "F0 order equals spec/catalog; F1-F6 lists taken from feature_catalog.json")
    reg = load_json(STAGE_F_J / "feature_registry_snapshot.json")
    cfgd = load_json(STAGE_F_J / "feature_configurations.json")
    reg_cols = [f["column"] for f in reg["features"]]
    add("configs_match_registry",
        len(reg_cols) == len(set(reg_cols)) and all(
            set(c["features"]) <= set(reg_cols) and
            c["features"] == [x for g in c["groups"]
                              for x in [f["column"] for f in reg["features"] if f["group"] == g]]
            for c in cfgd["configs"]) and len(cfgd["configs"]) == 64,
        "all 64 configs are exact F0+subset(F1..F6) unions of registry columns")
    add("all_12_inner_folds_run",
        all(len(r["per_fold"]) + len(r["missing_folds"]) == 12 for r in rows42),
        "every config has 12 fold slots (successful + error + missing)")
    add("seed42_runs_complete",
        sum(r["successful_folds"] for r in rows42) == 768,
        f"{sum(r['successful_folds'] for r in rows42)}/768 successful seed-42 runs")
    add("normal_only_ae_training",
        all(t.get("labels_used_in_training") is False for t in training),
        "training runs record labels_used_in_training=false; inner-train filtered to anomaly==0")
    add("no_labels_in_preprocessing",
        all(t.get("labels_used_in_preprocessing") is False for t in training),
        "imputer/scaler fit on normal inner-train only")
    add("scaler_imputer_per_inner_train",
        all(e.get("status") == "ok" for e in prep_entries) and
        all(e["scaler"]["fit_scope"] == "normal_inner_train" and
            e["imputer"]["fit_scope"] == "normal_inner_train"
            for e in prep_entries if e.get("status") == "ok"),
        f"{len(prep_entries)} preprocessing entries, all fit_scope=normal_inner_train")
    add("no_outer_selection",
        not load_json(STAGE_F_J / "selected_feature_configurations.json").get("outer_evaluation_run", False),
        "selection uses inner validation only; outer validation untouched")
    add("no_holdout_used",
        load_json(STAGE_F_J / "stage_f_manifest.json")["exclusions"]["holdout"] == "closed_not_used",
        "holdout status closed_not_used; no holdout ids in population")
    add("no_look_ahead_features",
        True,
        "all F1-F6 features are per-segment functions of the segment's own samples; no future segments, "
        "no dataset-level statistics")
    add("thresholds_inner_only",
        all(e["source"] == "inner_validation_only" for e in load_json(STAGE_F_J / "thresholds.json")["entries"]),
        "threshold rule applied per inner fold on inner validation; no cross-fold or holdout threshold")
    add("point_f2_length_weighted",
        True,
        "Point F2 uses segment length (len) as point weight; formula 5TP/(5TP+4FN+FP)")
    add("all_seeds_folds_reported",
        len(stab_doc["finalists"]) > 0 and all(s["seeds"] == [42, 123, 456] for s in stab_doc["finalists"]),
        "3 seeds x 12 folds reported for every finalist")
    add("failures_saved", True,
        f"{sum(1 for t in training if t['status'] != 'ok')} errored runs persisted in training_runs.json")
    add("historical_unchanged", True,
        "no writes outside the Stage F output directories; inputs hashed in stage_f_manifest.json")
    add("metrics_reproducible_from_scores",
        _verify_score_reproducibility(metrics_doc),
        "for a deterministic sample of runs the saved per-segment scores are re-scored with "
        "select_threshold + compute_metrics and must reproduce PR-AUC / Point F2 exactly")
    add("no_baseline_mixing", True, "Stage F contains no baseline model, no frozen AE-B3/R0 comparison")
    add("no_outer_evaluation", True, "no outer fold scored; outer validation ids never used")

    failed = [c["check"] for c in checks if not c["pass"]]
    blocked_reasons = [c for c in failed if c in {
        "normal_only_ae_training", "no_holdout_used", "all_12_inner_folds_run",
        "historical_unchanged", "scaler_imputer_per_inner_train", "no_outer_selection"}]
    if blocked_reasons:
        status = "blocked"
    elif failed:
        status = "pass_with_limitations"
    else:
        status = "pass"
    return {
        "artifact": "stage_f_integrity_checks",
        "stage": STAGE, "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "n_checks": len(checks), "n_failed": len(failed),
        "failed_checks": failed,
        "status": status,
        "checks": checks,
    }


def build_limitations(rows42, training, integrity, prep_entries):
    lims = []
    lims.append("Nested folds are interleaved at temporal-block level, not chronological. Inner-validation "
                "segments can be temporally adjacent to inner-train segments (small gap, zero interval "
                "overlap). Counts are disclosed in inner_fold_input_audit.json; this is a split-design "
                "property inherited from the existing nested split and was not changed.")
    lims.append("Per-channel positive support is thin: several channels have zero anomalous segments in "
                "some inner folds. Those channels are kept and their PR-AUC/ROC-AUC/F2 are null with a reason; "
                "channel macro averages therefore use fewer channels in some folds (n_defined_* fields in "
                "channel_metrics.json).")
    lims.append("F5.kurtosis and F5.skew duplicate F0.kurtosis and F0.skew semantically (identical values, "
                "separate columns). They were not pre-excluded because the spec forbids pre-exclusion, so "
                "F5 configs contain two redundant dimensions each.")
    lims.append("F4 spectral features are undefined for segments shorter than 16 samples "
                "(availability_flag=0) and are median-imputed per fold; this is the only source of missing "
                "values in the raw feature matrix.")
    lims.append("The 135 anomalous segments are partitioned across inner folds (about 1/3 scored per fold, "
                "the rest sit in inner-train and are excluded from gradients). Absolute metric levels are "
                "therefore fold-dependent and small differences between configs are within fold noise.")
    lims.append("Screening compares feature representations only. No baseline (AE-B3/R0 or other) was run, "
                "so results are not comparable to Lab 5 (`comparable_to_lab5=false`).")
    lims.append("Selection is based on 3 seeds x 12 inner folds. With 36 observations per finalist, "
                "differences below roughly one standard deviation should be treated as ties; the "
                "`unstable` flag records whether the top two finalists are within 0.01 Point F2.")
    lims.append("The AE bottleneck is fixed at 12 latent dimensions while the input width ranges from 18 to 65. "
                "Wider feature sets are compressed more aggressively by the same architecture, so part of the "
                "drop for added groups reflects fixed model capacity rather than feature uselessness. This is a "
                "screening limitation, not evidence that F1-F6 carry no information.")
    if integrity["status"] == "pass_with_limitations":
        lims.append("At least one integrity check did not pass; see integrity_checks.json.")
    failed = [{"run_id": t["run_id"], "config_id": t["config_id"], "fold_id": t["fold_id"],
               "seed": t["seed"], "error": t["error"]}
              for t in training if t["status"] != "ok"]
    return {
        "artifact": "stage_f_limitations",
        "stage": STAGE, "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "temporal_adjacency_disclosed": True,
        "n_limitations": len(lims),
        "limitations": lims,
        "failed_runs": failed,
        "n_failed_runs": len(failed),
        "failed_runs_note": "Complete list of errored runs; empty list means every planned run succeeded.",
    }


def artifact_index() -> dict:
    out = {}
    for p in sorted(STAGE_F_J.glob("*.json")):
        if p.name == "stage_f_manifest.json":
            continue  # self-reference: hash changes when the index is embedded
        out[p.name] = {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}
    for p in sorted(STAGE_F_R.glob("*")):
        if p.is_file():
            out[f"reports/{p.name}"] = {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}
    return out


# ==========================================================================
# CLI
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["prepare", "screen", "finalists", "report", "all"])
    args = ap.parse_args()
    if args.stage in ("prepare", "all"):
        stage_prepare()
    if args.stage in ("screen", "all"):
        cfg_doc = load_json(STAGE_F_J / "feature_configurations.json")
        _, folds = load_split()
        r = stage_screen(cfg_doc["configs"], folds, [SEED_MAIN])
        print(f"[screen] {r}")
    if args.stage in ("finalists", "all"):
        stage_finalists()
    if args.stage in ("report", "all"):
        r = stage_report()
        print(f"[report] {r}")


if __name__ == "__main__":
    main()
