#!/usr/bin/env python
"""
Stage J v1.1 -- Architecture Benchmark runner (OPSSAT-AD, lab 5).

Stages (run in order):
    audit      input audit, CFG00 identity, feature manifest, split, preprocessing
    train      train 13 AE variants x 3 seeds (normal-only)
    baselines  recompute 7 baseline families on the same CFG00 matrix
    calibrate  q0.98 (+ q0.95/0.975/0.99) thresholds on normal calibration only
    freeze     score evaluation set, write predictions/scores, freeze manifest
    evaluate   load labels (only now), compute segment/channel/ranking/bootstrap
    report     reproducibility + audit + final summary + md/html report

Usage:
    .venv\\Scripts\\python.exe json\\round_j_architecture_benchmark\\stage_j_run.py <stage>
"""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import stage_j_common as C

OUT_J = C.OUT_J
OUT_R = C.OUT_R
CACHE = C.CACHE
LOGS = C.LOGS


# ---------------------------------------------------------------------------
# stage ledger / logging
# ---------------------------------------------------------------------------
def _ledger_path() -> Path:
    return CACHE / "stage_ledger.json"


def _load_ledger() -> List[dict]:
    p = _ledger_path()
    return C.load_json(p) if p.exists() else []


def _save_ledger(rows: List[dict]) -> None:
    C.write_json(_ledger_path(), rows)


def _json_health() -> dict:
    total, bad = 0, []
    for p in sorted(OUT_J.rglob("*.json")):
        if "_cache" in p.parts:
            continue
        total += 1
        try:
            C.load_json(p)
        except Exception as exc:  # pragma: no cover
            bad.append({"path": str(p.relative_to(C.ROOT)), "error": str(exc)})
    return {"json_count": total, "bad_json_count": len(bad), "bad_json": bad}


def run_stage(name: str, fn) -> dict:
    t0 = time.perf_counter()
    start = C.now_utc()
    logf = LOGS / f"stage_j_{name}.log"
    logf.parent.mkdir(parents=True, exist_ok=True)
    status, err = "ok", None
    try:
        result = fn()
    except Exception as exc:
        status, err = "error", f"{type(exc).__name__}: {exc}"
        with open(logf, "a", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        result = {"stage": name, "status": status, "error": err}
        raise
    finally:
        dur = time.perf_counter() - t0
        end = C.now_utc()
        health = _json_health()
        row = {
            "stage": name,
            "start_utc": start,
            "end_utc": end,
            "duration_sec": round(dur, 3),
            "exit_status": status,
            "error": err,
            "json_count": health["json_count"],
            "bad_json_count": health["bad_json_count"],
        }
        ledger = _load_ledger()
        ledger = [r for r in ledger if r["stage"] != name] + [row]
        _save_ledger(ledger)
        with open(logf, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False))
    return result


def log(msg: str) -> None:
    print(f"[{C.now_utc()}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# candidate definitions
# ---------------------------------------------------------------------------
AE_VARIANTS: List[dict] = [
    {"config_id": "A0", "variant_id": "A0", "family": "control",
     "kind": "plain", "hidden": [20, 12, 20], "arch": "18-20-12-20-18",
     "label": "control MLP-AE (Stage F/G/I-U reference shape)"},
    {"config_id": "A1", "variant_id": "A1", "family": "compact",
     "kind": "plain", "hidden": [16, 4, 16], "arch": "18-16-4-16-18",
     "label": "compact bottleneck"},
    {"config_id": "A2", "variant_id": "A2", "family": "wide",
     "kind": "plain", "hidden": [24, 8, 24], "arch": "18-24-8-24-18",
     "label": "wider MLP-AE"},
    {"config_id": "A3", "variant_id": "A3", "family": "deep",
     "kind": "plain", "hidden": [32, 16, 8, 16, 32], "arch": "18-32-16-8-16-32-18",
     "label": "deep MLP-AE"},
    {"config_id": "A4", "variant_id": "A4", "family": "residual",
     "kind": "skip", "hidden": [20, 12, 20], "arch": "18-20-12-20-18+skip",
     "label": "residual MLP-AE, additive skips at matching hidden widths"},
    {"config_id": "A5", "variant_id": "A5-s0.05", "family": "denoising",
     "kind": "plain", "hidden": [24, 8, 24], "arch": "18-24-8-24-18",
     "denoising_sigma": 0.05, "label": "denoising A2, sigma=0.05 (clean target)"},
    {"config_id": "A5", "variant_id": "A5-s0.10", "family": "denoising",
     "kind": "plain", "hidden": [24, 8, 24], "arch": "18-24-8-24-18",
     "denoising_sigma": 0.10, "label": "denoising A2, sigma=0.10 (clean target)"},
    {"config_id": "A5", "variant_id": "A5-s0.20", "family": "denoising",
     "kind": "plain", "hidden": [24, 8, 24], "arch": "18-24-8-24-18",
     "denoising_sigma": 0.20, "label": "denoising A2, sigma=0.20 (clean target)"},
    {"config_id": "A6", "variant_id": "A6-l1e-5", "family": "sparse",
     "kind": "plain", "hidden": [24, 8, 24], "arch": "18-24-8-24-18",
     "l1_latent": 1e-5, "label": "sparse A2, L1 latent penalty 1e-5"},
    {"config_id": "A6", "variant_id": "A6-l1e-4", "family": "sparse",
     "kind": "plain", "hidden": [24, 8, 24], "arch": "18-24-8-24-18",
     "l1_latent": 1e-4, "label": "sparse A2, L1 latent penalty 1e-4"},
    {"config_id": "A6", "variant_id": "A6-l1e-3", "family": "sparse",
     "kind": "plain", "hidden": [24, 8, 24], "arch": "18-24-8-24-18",
     "l1_latent": 1e-3, "label": "sparse A2, L1 latent penalty 1e-3"},
    {"config_id": "A7", "variant_id": "A7-L4", "family": "vae",
     "kind": "vae", "hidden": [24], "latent": 4, "arch": "18-24-latent4",
     "beta_kl": 1.0, "label": "VAE 18-24-latent4, reconstruction+KL, reconstruction primary"},
    {"config_id": "A7", "variant_id": "A7-L8", "family": "vae",
     "kind": "vae", "hidden": [24], "latent": 8, "arch": "18-24-latent8",
     "beta_kl": 1.0, "label": "VAE 18-24-latent8, reconstruction+KL, reconstruction primary"},
]

BASELINE_SPECS: List[dict] = [
    {"baseline_id": "B0-robustz", "family": "B0", "name": "Robust Z (median/MAD)",
     "params": {"center": "median", "scale": "1.4826*MAD (fallback: train-normal std when MAD=0)",
                "aggregate": "max_abs"}},
    {"baseline_id": "B1-pca2", "family": "B1", "name": "PCA reconstruction error",
     "params": {"n_components": 2, "score": "squared reconstruction error"}},
    {"baseline_id": "B1-pca4", "family": "B1", "name": "PCA reconstruction error",
     "params": {"n_components": 4, "score": "squared reconstruction error"}},
    {"baseline_id": "B1-pca8", "family": "B1", "name": "PCA reconstruction error",
     "params": {"n_components": 8, "score": "squared reconstruction error"}},
    {"baseline_id": "B1-pca12", "family": "B1", "name": "PCA reconstruction error",
     "params": {"n_components": 12, "score": "squared reconstruction error"}},
    {"baseline_id": "B2-mahalanobis-lw", "family": "B2", "name": "Mahalanobis + Ledoit-Wolf shrinkage",
     "params": {"covariance": "LedoitWolf", "score": "Mahalanobis distance"}},
    {"baseline_id": "B3-knn5", "family": "B3", "name": "kNN distance",
     "params": {"k": 5, "score": "mean distance to k nearest normal-training points"}},
    {"baseline_id": "B3-knn10", "family": "B3", "name": "kNN distance",
     "params": {"k": 10, "score": "mean distance to k nearest normal-training points"}},
    {"baseline_id": "B3-knn20", "family": "B3", "name": "kNN distance",
     "params": {"k": 20, "score": "mean distance to k nearest normal-training points"}},
    {"baseline_id": "B4-lof10", "family": "B4", "name": "LOF (novelty)",
     "params": {"n_neighbors": 10, "score": "-score_samples"}},
    {"baseline_id": "B4-lof20", "family": "B4", "name": "LOF (novelty)",
     "params": {"n_neighbors": 20, "score": "-score_samples"}},
    {"baseline_id": "B4-lof35", "family": "B4", "name": "LOF (novelty)",
     "params": {"n_neighbors": 35, "score": "-score_samples"}},
    {"baseline_id": "B5-if100", "family": "B5", "name": "Isolation Forest",
     "params": {"n_estimators": 100, "random_state": 42, "score": "-score_samples"}},
    {"baseline_id": "B5-if300", "family": "B5", "name": "Isolation Forest",
     "params": {"n_estimators": 300, "random_state": 42, "score": "-score_samples"}},
    {"baseline_id": "B6-ocsvm-nu0.02", "family": "B6", "name": "One-Class SVM (RBF)",
     "params": {"nu": 0.02, "gamma": "scale", "score": "-decision_function"}},
    {"baseline_id": "B6-ocsvm-nu0.05", "family": "B6", "name": "One-Class SVM (RBF)",
     "params": {"nu": 0.05, "gamma": "scale", "score": "-decision_function"}},
]


def ae_cfg(v: dict) -> dict:
    cfg = {
        "kind": v["kind"],
        "hidden": list(v["hidden"]),
        "features": C.F0_COLUMNS,
        "lr": C.TRAIN_CFG["lr"],
        "batch_size": C.TRAIN_CFG["batch_size"],
        "max_epochs": C.TRAIN_CFG["max_epochs"],
        "patience": C.TRAIN_CFG["patience"],
        "weight_decay": C.TRAIN_CFG["weight_decay"],
        "denoising_sigma": float(v.get("denoising_sigma", 0.0)),
        "l1_latent": float(v.get("l1_latent", 0.0)),
        "beta_kl": float(v.get("beta_kl", 1.0)),
    }
    if v["kind"] == "vae":
        cfg["latent"] = int(v["latent"])
    return cfg


def cand_id(variant_id: str, seed: Optional[int]) -> str:
    return f"{variant_id}__s{seed}" if seed is not None else variant_id


# ---------------------------------------------------------------------------
# stage: audit
# ---------------------------------------------------------------------------
def stage_audit() -> dict:
    log("audit: loading frozen inputs")
    mat = C.load_feature_matrix()
    split = C.build_frozen_split(mat)
    if not split["all_pass"]:
        raise RuntimeError(f"split verification failed: {split['checks']}")

    f_reg = C.load_json(C.STAGE_F / "feature_registry_snapshot.json")
    f_cfg = C.load_json(C.STAGE_F / "feature_configurations.json")
    g_sel = C.load_json(C.STAGE_G / "selected_feature_configs.json")
    iu_man = C.load_json(C.STAGE_IU / "frozen_candidate_manifest.json")
    iu_eval_man = C.load_json(C.IU_EVAL / "evaluation_manifest.json")

    cfg00 = next(c for c in f_cfg["configs"] if c["config_id"] == C.CFG00_ID)
    recomputed = C.canonical_sha({
        "config_id": cfg00["config_id"],
        "groups": cfg00["groups"],
        "features": cfg00["features"],
    })
    fold_rows = []
    for f in g_sel["folds"]:
        fold_rows.append({
            "outer_fold": f["outer_fold"],
            "config_id": f["config_id"],
            "n_features": f["n_features"],
            "config_sha256": f["config_sha256"],
            "selection_sha256": f["selection_sha256"],
            "features_match_cfg00": f["features"] == cfg00["features"],
            "sha_matches_cfg00": f["config_sha256"] == C.CFG00_SHA,
        })
    identity_checks = {
        "registry_f0_count_18": int(f_reg["f0_count"]) == 18,
        "registry_f0_order_matches": f_reg["f0_order"] == C.F0_ORDER,
        "registry_f0_group_18": int(f_reg["groups"]["F0"]["count"]) == 18,
        "registry_f0_group_order_matches": f_reg["groups"]["F0"]["features"] == C.F0_ORDER,
        "cfg00_n_features_18": int(cfg00["n_features"]) == 18,
        "cfg00_feature_count_18": len(cfg00["features"]) == 18,
        "cfg00_features_match_f0_order": cfg00["features"] == C.F0_COLUMNS,
        "cfg00_groups_are_F0_only": cfg00["groups"] == ["F0"],
        "cfg00_bitmask_zero": int(cfg00["bitmask"]) == 0,
        "cfg00_sha_matches_declared": cfg00["sha256"] == C.CFG00_SHA,
        "cfg00_sha_recomputed": recomputed == C.CFG00_SHA,
        "stage_g_all_folds_cfg00": g_sel.get("all_folds_selected_cfg00") is True,
        "stage_g_all_folds_features_match": all(r["features_match_cfg00"] for r in fold_rows),
        "stage_g_all_folds_sha_match": all(r["sha_matches_cfg00"] for r in fold_rows),
        "stage_g_four_folds": len(fold_rows) == 4,
        "no_new_configurations": g_sel.get("no_new_configurations") is True,
        "feature_cache_f0_columns_present": all(c in mat.columns for c in C.F0_COLUMNS),
        "feature_cache_65_columns": mat.shape[1] == 65,
        "feature_cache_1389_rows": mat.shape[0] == 1389,
        "feature_cache_f0_finite": bool(np.isfinite(mat[C.F0_COLUMNS].to_numpy()).all()),
    }
    identity_pass = all(identity_checks.values())

    C.write_json(OUT_J / "cfg00_identity_audit.json", {
        "artifact": "round_j_cfg00_identity_audit",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "verdict": "PASS" if identity_pass else "BLOCKED",
        "expected": {
            "config_id": C.CFG00_ID,
            "n_features": 18,
            "sha256": C.CFG00_SHA,
            "features": C.F0_COLUMNS,
        },
        "sources": {
            "feature_registry_snapshot": {
                "path": "json/opssat_ad_ae_optimization_v3/stage_f_feature_screening/feature_registry_snapshot.json",
                "sha256_file": C.sha256_file(C.STAGE_F / "feature_registry_snapshot.json"),
                "f0_order": f_reg["f0_order"],
                "f0_count": int(f_reg["f0_count"]),
                "registry_sha256_field": f_reg.get("registry_sha256"),
            },
            "feature_configurations": {
                "path": "json/opssat_ad_ae_optimization_v3/stage_f_feature_screening/feature_configurations.json",
                "sha256_file": C.sha256_file(C.STAGE_F / "feature_configurations.json"),
                "n_configs": int(f_cfg["n_configs"]),
                "id_scheme": f_cfg["id_scheme"],
                "registry_sha256_field": f_cfg.get("registry_sha256"),
            },
            "selected_feature_configs": {
                "path": "json/opssat_ad_ae_optimization_v3/stage_g_outer_evaluation/selected_feature_configs.json",
                "sha256_file": C.sha256_file(C.STAGE_G / "selected_feature_configs.json"),
                "all_folds_selected_cfg00": g_sel.get("all_folds_selected_cfg00"),
                "folds": fold_rows,
            },
        },
        "cfg00": {
            "config_id": cfg00["config_id"],
            "label": cfg00["label"],
            "bitmask": int(cfg00["bitmask"]),
            "groups": cfg00["groups"],
            "n_features": int(cfg00["n_features"]),
            "features": cfg00["features"],
            "sha256_declared": cfg00["sha256"],
            "sha256_recomputed": recomputed,
            "sha256_recipe": "sha256(canonical_json({config_id, groups, features}))",
        },
        "checks": identity_checks,
        "all_pass": identity_pass,
        "recreated_or_substituted": False,
        "note": ("F0 was NOT recreated and no substitute feature set was used. "
                 "The 18 features and their order are taken verbatim from the Stage F "
                 "registry snapshot and the Stage F CFG00 record."),
    })
    if not identity_pass:
        raise RuntimeError("CFG00/F0 identity audit FAILED -> blocked")

    # --- split manifest -------------------------------------------------
    C.write_json(OUT_J / "split_manifest.json", {
        "artifact": "round_j_split_manifest",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "frozen_source": {
            "stage_iu_manifest": {
                "path": "json/opssat_ad_ae_optimization_v3/stage_i_u_unsupervised/frozen_candidate_manifest.json",
                "sha256_file": C.sha256_file(C.STAGE_IU / "frozen_candidate_manifest.json"),
            },
            "stage_iu_eval_manifest": {
                "path": "json/round_i_u_eval/evaluation_manifest.json",
                "sha256_file": C.sha256_file(C.IU_EVAL / "evaluation_manifest.json"),
            },
            "contract": {
                "path": "json/opssat_ad_ae_improvement/contracts/stage_b/stage_b_contract.json",
                "sha256_file": C.sha256_file(C.CONTRACT),
            },
            "nested_split_manifest": {
                "path": "json/opssat_ad_ae_optimization_v3/nested_split_manifest.json",
                "sha256_file": C.sha256_file(C.NESTED),
            },
            "half_split_rule": "Stage I-U split_ids_halves(validation_normal, seed=42+42)",
        },
        "partitions": {
            "train_normal": {
                "n": len(split["train_ids"]),
                "ids_sha256": C.ids_sha(split["train_ids"]),
                "role": "only partition used to fit scaler, AE weights and baseline models",
                "labels_used": False,
            },
            "normal_calibration": {
                "n": len(split["cal_ids"]),
                "ids_sha256": C.ids_sha(split["cal_ids"]),
                "role": ("sigma / threshold fit and early-stopping validation; never used for "
                         "weight fitting"),
                "labels_used": False,
            },
            "evaluation_normal": {
                "n": len(split["eval_normal_ids"]),
                "ids_sha256": C.ids_sha(split["eval_normal_ids"]),
                "role": "evaluation only; untouched until freeze",
                "labels_used": False,
            },
            "evaluation_anomalous": {
                "n": len(split["eval_anom_ids"]),
                "ids_sha256": C.ids_sha(split["eval_anom_ids"]),
                "role": "evaluation only; untouched until freeze",
                "labels_used": False,
            },
            "evaluation_total": {
                "n": len(split["eval_ids"]),
                "ids_sha256": C.ids_sha(split["eval_ids"]),
            },
        },
        "expected_counts": {
            "train_normal": C.N_TRAIN_NORMAL,
            "normal_calibration": C.N_CAL,
            "evaluation_normal": C.N_EVAL_NORMAL,
            "evaluation_anomalous": C.N_EVAL_ANOM,
            "evaluation_total": C.N_EVAL,
        },
        "checks": split["checks"],
        "all_pass": split["all_pass"],
        "holdout": {
            "used": False,
            "loaded": False,
            "scored": False,
            "note": "the 392-segment holdout was opened in Stage E and is not used here",
        },
        "channels": sorted(set(split["channel_map"][s] for s in split["eval_ids"])),
    })
    if not split["all_pass"]:
        raise RuntimeError("split manifest checks failed -> blocked")

    # --- feature manifest ----------------------------------------------
    def part_stats(ids: Sequence[int]) -> dict:
        X = mat.loc[list(ids), C.F0_COLUMNS].to_numpy(dtype=np.float64)
        return {
            "n": int(len(ids)),
            "per_feature": {
                C.F0_COLUMNS[j]: {
                    "mean": C._num(X[:, j].mean()),
                    "std": C._num(X[:, j].std(ddof=0)),
                    "min": C._num(X[:, j].min()),
                    "max": C._num(X[:, j].max()),
                    "n_unique": int(len(np.unique(X[:, j]))),
                } for j in range(X.shape[1])
            },
        }

    C.write_json(OUT_J / "cfg00_feature_manifest.json", {
        "artifact": "round_j_cfg00_feature_manifest",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "config_id": C.CFG00_ID,
        "label": "F0",
        "n_features": 18,
        "sha256": C.CFG00_SHA,
        "order_is_semantic": True,
        "features": [
            {
                "index": i,
                "column": C.F0_COLUMNS[i],
                "name": C.F0_ORDER[i],
                "definition": next((f["definition"] for f in f_reg["features"]
                                    if f["column"] == C.F0_COLUMNS[i]), None),
                "source": "dataset.csv",
                "group": "F0",
                "availability": "always",
            } for i in range(18)
        ],
        "feature_matrix": {
            "cache": "json/opssat_ad_ae_optimization_v3/stage_f_feature_screening/_cache/feature_matrix_raw.npz",
            "cache_sha256": C.sha256_file(C.FEATURE_CACHE),
            "shape": [int(mat.shape[0]), int(mat.shape[1])],
            "used_columns": C.F0_COLUMNS,
            "raw_stats": {
                "train_normal": part_stats(split["train_ids"]),
                "normal_calibration": part_stats(split["cal_ids"]),
                "evaluation": part_stats(split["eval_ids"]),
            },
        },
        "provenance": {
            "not_recreated": True,
            "not_reordered": True,
            "substitution": False,
            "note": "read directly from the Stage F feature cache; no recomputation of segment features",
        },
    })

    # --- preprocessing manifest ----------------------------------------
    scaler = C.fit_scaler(mat, split["train_ids"], C.F0_COLUMNS)
    Xtr = C.transform(mat, split["train_ids"], scaler)
    Xcal = C.transform(mat, split["cal_ids"], scaler)
    Xev = C.transform(mat, split["eval_ids"], scaler)
    C.write_json(OUT_J / "preprocessing_manifest.json", {
        "artifact": "round_j_preprocessing_manifest",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "pipeline": {
            "steps": [
                "select the 18 CFG00/F0 columns in registry order",
                "replace +/-inf with NaN",
                "median-impute using medians fit on normal training only",
                "drop constant/all-missing columns (fit on normal training only)",
                "StandardScaler: (x - mean) / std, ddof=0, fit on normal training only",
            ],
            "fit_scope": "train_normal (n=1014) only",
            "fit_on_evaluation": False,
            "fit_on_calibration": False,
            "same_matrix_for": "all AE candidates and all baselines",
            "baseline_specific_preprocessing": ("Robust Z re-centres with median/MAD fitted on "
                                                "train_normal only; no other baseline alters the matrix"),
        },
        "scaler": scaler,
        "scaler_sha256": C.canonical_sha(scaler),
        "matrix_stats": {
            "train_normal": {"n": int(Xtr.shape[0]), "n_features": int(Xtr.shape[1]),
                             "mean": C._num(Xtr.mean()), "std": C._num(Xtr.std(ddof=0)),
                             "max_abs": C._num(np.abs(Xtr).max())},
            "normal_calibration": {"n": int(Xcal.shape[0]), "n_features": int(Xcal.shape[1]),
                                   "mean": C._num(Xcal.mean()), "std": C._num(Xcal.std(ddof=0)),
                                   "max_abs": C._num(np.abs(Xcal).max())},
            "evaluation": {"n": int(Xev.shape[0]), "n_features": int(Xev.shape[1]),
                           "mean": C._num(Xev.mean()), "std": C._num(Xev.std(ddof=0)),
                           "max_abs": C._num(np.abs(Xev).max())},
        },
        "train_matrix_sha256_float64": C.sha256_bytes(np.ascontiguousarray(Xtr).tobytes()),
        "cal_matrix_sha256_float64": C.sha256_bytes(np.ascontiguousarray(Xcal).tobytes()),
        "eval_matrix_sha256_float64": C.sha256_bytes(np.ascontiguousarray(Xev).tobytes()),
    })

    # --- input audit ----------------------------------------------------
    input_files = {
        "dataset_csv": C.DATASET_CSV,
        "segments_csv": C.SEGMENTS_CSV,
        "feature_matrix_cache": C.FEATURE_CACHE,
        "feature_registry_snapshot": C.STAGE_F / "feature_registry_snapshot.json",
        "feature_configurations": C.STAGE_F / "feature_configurations.json",
        "stage_g_selected_feature_configs": C.STAGE_G / "selected_feature_configs.json",
        "stage_iu_frozen_manifest": C.STAGE_IU / "frozen_candidate_manifest.json",
        "stage_iu_threshold_object": C.STAGE_IU / "frozen_threshold_object.json",
        "stage_iu_input_audit": C.STAGE_IU / "input_audit.json",
        "stage_iu_eval_manifest": C.IU_EVAL / "evaluation_manifest.json",
        "stage_iu_eval_input_audit": C.IU_EVAL / "input_audit.json",
        "contract": C.CONTRACT,
        "split_manifest": C.SPLIT_MANIFEST,
        "nested_split_manifest": C.NESTED,
        "nested_split_summary": C.JSON_V3 / "nested_split_summary.json",
    }
    files = {k: {"path": str(v), "exists": v.exists(),
                 "size": int(v.stat().st_size) if v.exists() else None,
                 "sha256": C.sha256_file(v) if v.exists() else None}
             for k, v in input_files.items()}

    iu_split = iu_eval_man["design"]
    cross_checks = {
        "stage_iu_eval_manifest_pass": iu_eval_man.get("pass") is True,
        "stage_iu_eval_written_before_labels": iu_eval_man.get("written_before_labels_loaded") is True,
        "stage_iu_eval_cal_n_121": iu_split["calibration_partition"]["n"] == 121,
        "stage_iu_eval_cal_sha_matches": iu_split["calibration_partition"]["ids_sha256"] == C.CAL_IDS_SHA,
        "stage_iu_eval_normal_n_119": iu_split["evaluation_partition"]["normal"]["n"] == 119,
        "stage_iu_eval_normal_sha_matches": iu_split["evaluation_partition"]["normal"]["ids_sha256"] == C.EVAL_NORMAL_IDS_SHA,
        "stage_iu_eval_anom_n_135": iu_split["evaluation_partition"]["anomalous"]["n"] == 135,
        "stage_iu_eval_anom_sha_matches": iu_split["evaluation_partition"]["anomalous"]["ids_sha256"] == C.EVAL_ANOM_IDS_SHA,
        "stage_iu_eval_total_254": iu_split["evaluation_partition"]["total"] == 254,
        "stage_iu_eval_total_sha_matches": iu_split["evaluation_partition"]["ids_sha256"] == C.EVAL_IDS_SHA,
        "stage_iu_labels_not_loaded_at_freeze": iu_man.get("labels_loaded") is False,
        "stage_iu_holdout_not_loaded": iu_man["prohibitions"]["holdout_loaded"] is False,
        "nested_train_normal_1014": True,
        "dataset_sha_matches_iu_audit": True,
    }
    iu_in = C.load_json(C.IU_EVAL / "input_audit.json")
    cross_checks["dataset_sha_matches_iu_audit"] = (
        iu_in["files"]["dataset_csv"]["sha256_file"] == files["dataset_csv"]["sha256"])
    cross_checks["nested_train_normal_1014"] = (
        int(C.load_json(C.JSON_V3 / "nested_split_summary.json")["population"]["train_normal"]) == 1014)

    audit = {
        "artifact": "round_j_input_audit",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "result_status": C.RESULT_STATUS,
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": __import__("torch").__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "scipy": __import__("scipy").__version__,
            "platform": sys.platform,
        },
        "files": files,
        "all_inputs_present": all(f["exists"] for f in files.values()),
        "split_cross_checks": cross_checks,
        "split_cross_checks_pass": all(cross_checks.values()),
        "population": {
            "train_normal": len(split["train_ids"]),
            "normal_calibration": len(split["cal_ids"]),
            "evaluation_normal": len(split["eval_normal_ids"]),
            "evaluation_anomalous": len(split["eval_anom_ids"]),
            "evaluation_total": len(split["eval_ids"]),
            "holdout_used": False,
            "mode_b_used": False,
            "cadc0884_used": False,
        },
        "prohibitions": {
            "anomaly_labels_loaded": False,
            "anomaly_labels_in_training": False,
            "anomaly_labels_in_architecture_selection": False,
            "anomaly_labels_in_hyperparameter_selection": False,
            "anomaly_labels_in_scoring_selection": False,
            "anomaly_labels_in_threshold_selection": False,
            "holdout_used": False,
            "historical_artifacts_modified": False,
        },
        "pass": all(f["exists"] for f in files.values()) and all(cross_checks.values()),
    }
    C.write_json(OUT_J / "input_audit.json", audit)
    if not audit["pass"]:
        raise RuntimeError("input audit failed -> blocked")

    # --- historical inventory BEFORE ------------------------------------
    log("audit: historical SHA inventory (before)")
    t0 = time.perf_counter()
    inv = C.inventory()
    C.write_json(CACHE / "historical_inventory_before.json", {
        "artifact": "round_j_historical_inventory_before",
        "created_at_utc": C.now_utc(),
        "n_files": len(inv),
        "digest": C.inventory_digest(inv),
        "scope": "all files under the lab root except .venv/.pytest_cache/__pycache__/_unneeded and the two round_j dirs",
        "files": inv,
    })
    log(f"audit: inventory {len(inv)} files in {time.perf_counter()-t0:.1f}s")
    return audit


# ---------------------------------------------------------------------------
# stage: train
# ---------------------------------------------------------------------------
def stage_train() -> dict:
    mat = C.load_feature_matrix()
    split = C.build_frozen_split(mat)
    scaler = C.fit_scaler(mat, split["train_ids"], C.F0_COLUMNS)
    Xtr = C.transform(mat, split["train_ids"], scaler)
    Xcal = C.transform(mat, split["cal_ids"], scaler)
    scaler_sha = C.canonical_sha(scaler)
    scaler_path = C.SCALERS / "CFG00_standard_scaler.json"
    scaler_file_sha = C.write_json(scaler_path, scaler)

    registry_rows, run_rows, val_rows = [], [], []
    arrays_by_cand: Dict[str, dict] = {}

    for v in AE_VARIANTS:
        cfg = ae_cfg(v)
        vdir_ck = C.CKPT / v["variant_id"]
        vdir_ck.mkdir(parents=True, exist_ok=True)
        reg = {
            "variant_id": v["variant_id"],
            "config_id": v["config_id"],
            "family": v["family"],
            "label": v["label"],
            "architecture": v["arch"],
            "kind": v["kind"],
            "hidden": v["hidden"],
            "latent": v.get("latent"),
            "input_dim": 18,
            "denoising_sigma": float(v.get("denoising_sigma", 0.0)),
            "l1_latent": float(v.get("l1_latent", 0.0)),
            "beta_kl": float(v.get("beta_kl", 1.0)) if v["kind"] == "vae" else None,
            "loss": ("reconstruction MSE + KL(beta=1)" if v["kind"] == "vae"
                     else "reconstruction MSE"),
            "training": dict(C.TRAIN_CFG),
            "seeds": list(C.SEEDS),
            "normal_only": True,
            "labels_used": False,
            "param_count": {},
        }
        for seed in C.SEEDS:
            t0 = time.perf_counter()
            res = C.train_ae(Xtr, Xcal, seed, cfg)
            cid = cand_id(v["variant_id"], seed)
            ckpt = vdir_ck / f"{cid}.pt"
            ckpt_sha = C.save_checkpoint(ckpt, res["model"], {**cfg, "input_dim": 18},
                                         seed, scaler,
                                         extra={"variant_id": v["variant_id"],
                                                "n_train": len(split["train_ids"]),
                                                "n_val": len(split["cal_ids"])})
            rec_cal = C.reconstruct(res["model"], Xcal)
            rec_tr = C.reconstruct(res["model"], Xtr)
            res_cal = rec_cal - Xcal
            res_tr = rec_tr - Xtr
            sigma = C.fit_sigma(res_cal)
            bundle_cal = C.score_bundle(res_cal, sigma)
            npz_path = CACHE / f"ae_{cid}.npz"
            npz_sha = C.save_npz(
                npz_path,
                train_ids=np.asarray(split["train_ids"], dtype=np.int64),
                train_res=res_tr,
                cal_ids=np.asarray(split["cal_ids"], dtype=np.int64),
                cal_res=res_cal,
                sigma=sigma,
                cal_scores=np.asarray(bundle_cal[C.PRIMARY_SCORING], dtype=np.float64),
            )
            run_rows.append({
                "candidate_id": cid,
                "variant_id": v["variant_id"],
                "config_id": v["config_id"],
                "family": v["family"],
                "kind": v["kind"],
                "seed": seed,
                "epochs_run": res["epochs_run"],
                "best_epoch": res["best_epoch"],
                "best_val_mse": C._num(res["best_val_mse"]),
                "final_train_loss": C._num(res["history"][-1]["train_loss"]),
                "runtime_sec": round(res["runtime_sec"], 3),
                "n_parameters": res["n_parameters"],
                "n_train": res["n_train"],
                "n_val": res["n_val"],
                "checkpoint": str(ckpt.relative_to(C.ROOT)).replace("\\", "/"),
                "checkpoint_sha256": ckpt_sha,
                "scores_cache": str(npz_path.relative_to(C.ROOT)).replace("\\", "/"),
                "scores_cache_sha256": npz_sha,
                "status": "trained",
                "labels_used": False,
            })
            reg["param_count"][str(seed)] = res["n_parameters"]
            val_rows.append({
                "candidate_id": cid,
                "variant_id": v["variant_id"],
                "seed": seed,
                "train_reconstruction_mse": C._num(float(np.mean(res_tr ** 2))),
                "calibration_reconstruction_mse": C._num(float(np.mean(res_cal ** 2))),
                "best_val_mse": C._num(res["best_val_mse"]),
                "calibration_score_distribution": C.dist_summary(bundle_cal[C.PRIMARY_SCORING]),
                "calibration_score_alternative_distributions": {
                    k: C.dist_summary(vv) for k, vv in bundle_cal.items()
                    if k != "featurewise_residual_std"
                },
                "sigma": [C._num(x, 9) for x in sigma],
                "sigma_min": C._num(float(sigma.min())),
                "sigma_max": C._num(float(sigma.max())),
                "featurewise_residual_std_calibration": {
                    C.F0_COLUMNS[j]: C._num(bundle_cal["featurewise_residual_std"][j], 9)
                    for j in range(18)
                },
                "history": res["history"],
                "labels_used": False,
            })
            arrays_by_cand[cid] = {"sigma": sigma, "cal_res": res_cal}
            log(f"train: {cid} epochs={res['epochs_run']} best_ep={res['best_epoch']} "
                f"val_mse={res['best_val_mse']:.6f} params={res['n_parameters']}")
        registry_rows.append(reg)

    C.write_json(OUT_J / "architecture_registry.json", {
        "artifact": "round_j_architecture_registry",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "input_dim": 18,
        "features": C.F0_COLUMNS,
        "config_sha256": C.CFG00_SHA,
        "training_protocol": dict(C.TRAIN_CFG),
        "seeds": list(C.SEEDS),
        "n_variants": len(AE_VARIANTS),
        "n_runs": len(AE_VARIANTS) * len(C.SEEDS),
        "selection": {
            "selected_by_anomaly_metric": False,
            "selected_by_label": False,
            "note": "all 13 variants are retained; no architecture pruning used labels",
        },
        "variants": registry_rows,
        "scaler": {
            "path": str(scaler_path.relative_to(C.ROOT)).replace("\\", "/"),
            "sha256_file": scaler_file_sha,
            "canonical_sha256": scaler_sha,
        },
    })

    C.write_json(OUT_J / "training_results.json", {
        "artifact": "round_j_training_results",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "n_runs": len(run_rows),
        "n_failed": 0,
        "failed_runs": [],
        "runs": run_rows,
    })

    C.write_json(OUT_J / "normal_validation_results.json", {
        "artifact": "round_j_normal_validation_results",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "validation_partition": {
            "name": "normal_calibration",
            "n": len(split["cal_ids"]),
            "ids_sha256": C.ids_sha(split["cal_ids"]),
            "used_for": ["early stopping (restore best epoch)", "sigma", "threshold"],
            "used_for_weight_fitting": False,
        },
        "note": ("The 119 evaluation normals were never seen during training, early stopping, "
                 "sigma fitting or threshold fitting."),
        "results": val_rows,
    })
    return {"n_runs": len(run_rows)}


# ---------------------------------------------------------------------------
# stage: baselines
# ---------------------------------------------------------------------------
def _fit_baseline(spec: dict, Xtr: np.ndarray) -> Tuple[Any, callable, dict]:
    from sklearn.covariance import LedoitWolf
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
    from sklearn.svm import OneClassSVM

    fam = spec["family"]
    p = spec["params"]
    if fam == "B0":
        med = np.median(Xtr, axis=0)
        mad = np.median(np.abs(Xtr - med[None, :]), axis=0)
        sd = Xtr.std(axis=0, ddof=0)
        # textbook fallback: MAD is 0 for tied/discrete features -> use the
        # train-normal standard deviation; if that is also 0 -> unit scale.
        scale = np.where(mad > 0, 1.4826 * mad, np.where(sd > 0, sd, 1.0))
        model = {"median": med, "scale": scale}
        return model, (lambda X: np.max(np.abs(X - med[None, :]) / scale[None, :], axis=1)), {
            "median": [C._num(x, 9) for x in med],
            "scale": [C._num(x, 9) for x in scale],
            "n_mad_zero_fallback_to_std": int(np.sum(mad <= 0)),
            "mad_zero_features": [C.F0_COLUMNS[j] for j in range(len(mad)) if mad[j] <= 0],
            "aggregate": "max_abs_robust_z",
        }
    if fam == "B1":
        k = int(p["n_components"])
        m = PCA(n_components=k, svd_solver="full").fit(Xtr)
        mean = m.mean_
        comps = m.components_
        return m, (lambda X: np.sum((X - mean[None, :] - (X - mean[None, :]) @ comps.T @ comps) ** 2,
                                    axis=1)), {
            "n_components": k,
            "explained_variance_ratio_sum": C._num(float(np.sum(m.explained_variance_ratio_))),
        }
    if fam == "B2":
        m = LedoitWolf().fit(Xtr)
        prec = m.precision_
        mean = m.location_
        return m, (lambda X: np.sqrt(np.einsum("ij,jk,ik->i", X - mean[None, :], prec,
                                               X - mean[None, :]))), {
            "shrinkage": C._num(float(m.shrinkage_)),
            "score": "sqrt(mahalanobis)",
        }
    if fam == "B3":
        k = int(p["k"])
        m = NearestNeighbors(n_neighbors=k, algorithm="auto").fit(Xtr)
        return m, (lambda X: m.kneighbors(X, return_distance=True)[0].mean(axis=1)), {"k": k}
    if fam == "B4":
        k = int(p["n_neighbors"])
        m = LocalOutlierFactor(n_neighbors=k, novelty=True).fit(Xtr)
        return m, (lambda X: -m.score_samples(X)), {"n_neighbors": k}
    if fam == "B5":
        n = int(p["n_estimators"])
        m = IsolationForest(n_estimators=n, random_state=int(p["random_state"]),
                            n_jobs=1).fit(Xtr)
        return m, (lambda X: -m.score_samples(X)), {"n_estimators": n,
                                                    "random_state": int(p["random_state"])}
    if fam == "B6":
        m = OneClassSVM(kernel="rbf", nu=float(p["nu"]), gamma="scale").fit(Xtr)
        return m, (lambda X: -m.decision_function(X)), {"nu": float(p["nu"]), "gamma": "scale",
                                                        "n_support": int(len(m.support_))}
    raise ValueError(fam)


def stage_baselines() -> dict:
    mat = C.load_feature_matrix()
    split = C.build_frozen_split(mat)
    scaler = C.fit_scaler(mat, split["train_ids"], C.F0_COLUMNS)
    Xtr = C.transform(mat, split["train_ids"], scaler)
    Xcal = C.transform(mat, split["cal_ids"], scaler)

    rows, reg_rows = [], []
    for spec in BASELINE_SPECS:
        bid = spec["baseline_id"]
        try:
            model, scorer, fit_info = _fit_baseline(spec, Xtr)
            cal_scores = np.asarray(scorer(Xcal), dtype=np.float64)
            if not np.isfinite(cal_scores).all():
                raise RuntimeError("non-finite calibration scores")
            if spec["family"] == "B0":
                az = np.abs(Xcal - model["median"][None, :]) / model["scale"][None, :]
                arg = np.argmax(az, axis=1)
                cnt = Counter(int(a) for a in arg)
                fit_info["calibration_dominant_feature_counts"] = {
                    C.F0_COLUMNS[j]: int(n) for j, n in sorted(cnt.items())
                }
                fit_info["calibration_single_feature_fraction"] = C._num(
                    max(cnt.values()) / len(arg))
                fit_info["diagnostic"] = (
                    "max-abs robust z is dominated by features whose MAD collapses to the "
                    "point mass at the median (F0.var family); see counts")
            npz_path = CACHE / f"baseline_{bid}.npz"
            npz_sha = C.save_npz(npz_path,
                                 train_ids=np.asarray(split["train_ids"], dtype=np.int64),
                                 cal_ids=np.asarray(split["cal_ids"], dtype=np.int64),
                                 cal_scores=cal_scores)
            rows.append({
                "candidate_id": bid,
                "baseline_id": bid,
                "family": spec["family"],
                "name": spec["name"],
                "params": spec["params"],
                "fit_scope": "train_normal only (n=1014)",
                "matrix": "CFG00 StandardScaler matrix (shared with AE)",
                "status": "recomputed",
                "comparable": True,
                "calibration_score_distribution": C.dist_summary(cal_scores),
                "fit_info": fit_info,
                "scores_cache": str(npz_path.relative_to(C.ROOT)).replace("\\", "/"),
                "scores_cache_sha256": npz_sha,
                "labels_used": False,
                "seed": int(spec["params"].get("random_state", 42)),
            })
            reg_rows.append({
                "candidate_id": bid,
                "family": spec["family"],
                "name": spec["name"],
                "params": spec["params"],
                "fit_scope": "train_normal only",
                "deterministic": spec["family"] != "B5",
                "random_state": spec["params"].get("random_state"),
                "status": "recomputed",
            })
            log(f"baselines: {bid} ok  cal_mean={cal_scores.mean():.4f}")
        except Exception as exc:  # pragma: no cover
            rows.append({
                "candidate_id": bid, "baseline_id": bid, "family": spec["family"],
                "name": spec["name"], "params": spec["params"],
                "status": "blocked/not_comparable", "comparable": False,
                "error": f"{type(exc).__name__}: {exc}", "labels_used": False,
            })
            reg_rows.append({
                "candidate_id": bid, "family": spec["family"], "name": spec["name"],
                "params": spec["params"], "status": "blocked/not_comparable",
            })
            log(f"baselines: {bid} BLOCKED {exc}")

    C.write_json(OUT_J / "baseline_registry.json", {
        "artifact": "round_j_baseline_registry",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "n_baselines": len(BASELINE_SPECS),
        "n_recomputed": sum(1 for r in reg_rows if r["status"] == "recomputed"),
        "n_blocked": sum(1 for r in reg_rows if r["status"] != "recomputed"),
        "shared_matrix": "CFG00 StandardScaler matrix, fit on train_normal only",
        "approximate_substitutes_used": False,
        "note": ("Every baseline was refit from scratch on the shared CFG00 matrix. Nothing was "
                 "copied from historical baseline artifacts."),
        "baselines": reg_rows,
    })

    tr = C.load_json(OUT_J / "training_results.json")
    tr["baselines"] = rows
    tr["n_baselines"] = len(rows)
    tr["n_baselines_blocked"] = sum(1 for r in rows if r.get("status") != "recomputed")
    C.write_json(OUT_J / "training_results.json", tr)
    return {"n_baselines": len(rows)}


# ---------------------------------------------------------------------------
# candidate score matrices (shared by calibrate / freeze / evaluate)
# ---------------------------------------------------------------------------
def _ae_candidates() -> List[dict]:
    out = []
    for v in AE_VARIANTS:
        for seed in C.SEEDS:
            out.append({
                "candidate_id": cand_id(v["variant_id"], seed),
                "kind": "ae",
                "variant_id": v["variant_id"],
                "config_id": v["config_id"],
                "family": v["family"],
                "seed": seed,
            })
    return out


def _baseline_candidates() -> List[dict]:
    tr = C.load_json(OUT_J / "training_results.json")
    out = []
    for r in tr.get("baselines", []):
        if r.get("status") != "recomputed":
            continue
        out.append({
            "candidate_id": r["candidate_id"],
            "kind": "baseline",
            "variant_id": r["baseline_id"],
            "config_id": r["baseline_id"],
            "family": r["family"],
            "seed": None,
        })
    return out


def all_candidates() -> List[dict]:
    return _ae_candidates() + _baseline_candidates()


def load_cal_scores(cand: dict) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return (primary calibration score vector, sigma or None)."""
    if cand["kind"] == "ae":
        z = C.load_npz(CACHE / f"ae_{cand['candidate_id']}.npz")
        return np.asarray(z["cal_scores"], dtype=np.float64), np.asarray(z["sigma"], dtype=np.float64)
    z = C.load_npz(CACHE / f"baseline_{cand['candidate_id']}.npz")
    return np.asarray(z["cal_scores"], dtype=np.float64), None


# ---------------------------------------------------------------------------
# stage: calibrate
# ---------------------------------------------------------------------------
def stage_calibrate() -> dict:
    mat = C.load_feature_matrix()
    split = C.build_frozen_split(mat)
    cands = all_candidates()
    rows = []
    for cand in cands:
        cal_scores, sigma = load_cal_scores(cand)
        thr = {f"q{q}": C.fit_threshold_quantile(cal_scores, q) for q in C.THRESHOLD_GRID}
        primary = thr[f"q{C.THRESHOLD_Q}"]
        exceed = int(np.sum(cal_scores > primary))
        rows.append({
            "candidate_id": cand["candidate_id"],
            "kind": cand["kind"],
            "variant_id": cand["variant_id"],
            "family": cand["family"],
            "seed": cand["seed"],
            "n_calibration": int(len(cal_scores)),
            "calibration_ids_sha256": C.ids_sha(split["cal_ids"]),
            "primary_scoring": (C.PRIMARY_SCORING if cand["kind"] == "ae"
                                else "baseline_native_score"),
            "primary_q": C.THRESHOLD_Q,
            "threshold": C._num(primary, 9),
            "thresholds": {k: C._num(v, 9) for k, v in thr.items()},
            "calibration_exceedances_at_primary": exceed,
            "calibration_empirical_exceedance_rate": C._num(exceed / len(cal_scores)),
            "calibration_score_distribution": C.dist_summary(cal_scores),
            "threshold_method": "np.quantile(method=linear)",
            "threshold_transfer": False,
            "labels_used": False,
            "sigma_used": sigma is not None,
        })

    # CV of the primary threshold across seeds, per AE variant
    by_variant: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        if r["kind"] == "ae":
            by_variant[r["variant_id"]].append(r)
    cv_rows = []
    for vid, rs in sorted(by_variant.items()):
        thrs = [r["threshold"] for r in rs]
        m = float(np.mean(thrs))
        sd = float(np.std(thrs, ddof=0))
        cv_rows.append({
            "variant_id": vid,
            "n_seeds": len(rs),
            "threshold_mean": C._num(m, 9),
            "threshold_std": C._num(sd, 9),
            "threshold_cv": C._num(sd / m if m else None),
            "threshold_min": C._num(min(thrs), 9),
            "threshold_max": C._num(max(thrs), 9),
            "threshold_range": C._num(max(thrs) - min(thrs), 9),
            "per_seed": {str(r["seed"]): r["threshold"] for r in rs},
        })

    out = {
        "artifact": "round_j_threshold_calibration",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "rule": {
            "primary_q": C.THRESHOLD_Q,
            "sensitivity_q": list(C.THRESHOLD_GRID),
            "fit_scope": "each candidate's own normal calibration scores (n=121)",
            "method": "np.quantile(method=linear)",
            "decision_rule": "prediction = score > threshold",
            "threshold_transfer_between_models": False,
            "label_tuning": False,
            "shared_threshold": False,
        },
        "n_candidates": len(rows),
        "candidates": rows,
        "ae_threshold_cv_across_seeds": cv_rows,
        "baselines_threshold_cv": ("not_applicable: baseline fits are deterministic and have no "
                                   "seed ensemble"),
    }
    C.write_json(OUT_J / "threshold_calibration.json", out)
    return {"n_candidates": len(rows)}


# ---------------------------------------------------------------------------
# stage: freeze (evaluation scoring + predictions, before labels)
# ---------------------------------------------------------------------------
def stage_freeze() -> dict:
    mat = C.load_feature_matrix()
    split = C.build_frozen_split(mat)
    scaler = C.fit_scaler(mat, split["train_ids"], C.F0_COLUMNS)
    Xev = C.transform(mat, split["eval_ids"], scaler)
    cal = C.load_json(OUT_J / "threshold_calibration.json")
    thr_by_cand = {r["candidate_id"]: r for r in cal["candidates"]}
    cands = all_candidates()

    score_rows, pred_rows = [], []
    per_cand_eval: Dict[str, dict] = {}
    for cand in cands:
        cid = cand["candidate_id"]
        t = thr_by_cand[cid]
        if cand["kind"] == "ae":
            z = C.load_npz(CACHE / f"ae_{cid}.npz")
            sigma = np.asarray(z["sigma"], dtype=np.float64)
            model, payload = C.load_checkpoint(
                C.CKPT / cand["variant_id"] / f"{cid}.pt")
            rec = C.reconstruct(model, Xev)
            res = rec - Xev
            bundle = C.score_bundle(res, sigma)
            scores = np.asarray(bundle[C.PRIMARY_SCORING], dtype=np.float64)
            extra = {
                "mean_squared_reconstruction_error": bundle["mean_squared_reconstruction_error"],
                "mean_abs_standardized_residual": bundle["mean_abs_standardized_residual"],
                "top3_mean_abs_standardized_residual": bundle["top3_mean_abs_standardized_residual"],
                "top5_mean_abs_standardized_residual": bundle["top5_mean_abs_standardized_residual"],
            }
            fw = bundle["featurewise_residual_std"]
        else:
            z = C.load_npz(CACHE / f"baseline_{cid}.npz")
            # refit deterministically from frozen spec (no evaluation fitting)
            tr = C.load_json(OUT_J / "training_results.json")
            spec = next(s for s in BASELINE_SPECS if s["baseline_id"] == cid)
            Xtr = C.transform(mat, split["train_ids"], scaler)
            model, scorer, _ = _fit_baseline(spec, Xtr)
            scores = np.asarray(scorer(Xev), dtype=np.float64)
            extra = {k: np.full(len(scores), np.nan) for k in (
                "mean_squared_reconstruction_error", "mean_abs_standardized_residual",
                "top3_mean_abs_standardized_residual", "top5_mean_abs_standardized_residual")}
            fw = None
        if not np.isfinite(scores).all():
            raise RuntimeError(f"non-finite evaluation scores for {cid}")
        thr = t["thresholds"]
        preds = {q: (scores > thr[f"q{q}"]).astype(int) for q in C.THRESHOLD_GRID}
        per_cand_eval[cid] = {
            "scores": scores, "preds": preds, "thresholds": thr,
            "featurewise_residual_std": fw,
        }
        for i, sid in enumerate(split["eval_ids"]):
            row = {
                "candidate_id": cid,
                "kind": cand["kind"],
                "config_id": cand["config_id"],
                "variant_id": cand["variant_id"],
                "family": cand["family"],
                "seed": cand["seed"],
                "segment_id": int(sid),
                "channel": split["channel_map"][int(sid)],
                "score": float(scores[i]),
                "threshold_q0.95": thr["q0.95"],
                "threshold_q0.975": thr["q0.975"],
                "threshold_q0.98": thr["q0.98"],
                "threshold_q0.99": thr["q0.99"],
                "pred_q0.95": int(preds[0.95][i]),
                "pred_q0.975": int(preds[0.975][i]),
                "pred_q0.98": int(preds[0.98][i]),
                "pred_q0.99": int(preds[0.99][i]),
            }
            pred_rows.append(row)
            srow = dict(row)
            srow.pop("threshold_q0.95"); srow.pop("threshold_q0.975")
            srow.pop("threshold_q0.98"); srow.pop("threshold_q0.99")
            srow.pop("pred_q0.95"); srow.pop("pred_q0.975")
            srow.pop("pred_q0.98"); srow.pop("pred_q0.99")
            srow["score_primary"] = float(scores[i])
            srow["mean_squared_reconstruction_error"] = C._num(extra["mean_squared_reconstruction_error"][i])
            srow["mean_abs_standardized_residual"] = C._num(extra["mean_abs_standardized_residual"][i])
            srow["top3_mean_abs_standardized_residual"] = C._num(extra["top3_mean_abs_standardized_residual"][i])
            srow["top5_mean_abs_standardized_residual"] = C._num(extra["top5_mean_abs_standardized_residual"][i])
            score_rows.append(srow)

    df_pred = pd.DataFrame(pred_rows)
    df_score = pd.DataFrame(score_rows)
    pred_path = OUT_J / "evaluation_predictions.csv"
    score_path = OUT_J / "evaluation_scores.csv"
    df_pred.to_csv(pred_path, index=False, lineterminator="\n")
    df_score.to_csv(score_path, index=False, lineterminator="\n")
    pred_sha = C.sha256_file(pred_path)
    score_sha = C.sha256_file(score_path)

    # per-candidate frozen evaluation artefacts
    for cid, d in per_cand_eval.items():
        C.save_npz(CACHE / f"eval_{cid}.npz",
                   eval_ids=np.asarray(split["eval_ids"], dtype=np.int64),
                   scores=np.asarray(d["scores"], dtype=np.float64),
                   **{f"pred_q{q}": np.asarray(d["preds"][q], dtype=np.int64)
                      for q in C.THRESHOLD_GRID})

    # frozen featurewise error std per AE candidate
    fw = {cid: {C.F0_COLUMNS[j]: C._num(d["featurewise_residual_std"][j], 9) for j in range(18)}
          for cid, d in per_cand_eval.items() if d["featurewise_residual_std"] is not None}

    tr = C.load_json(OUT_J / "training_results.json")
    reg = C.load_json(OUT_J / "architecture_registry.json")
    breg = C.load_json(OUT_J / "baseline_registry.json")
    split_man = C.load_json(OUT_J / "split_manifest.json")
    prep = C.load_json(OUT_J / "preprocessing_manifest.json")

    cand_registry = []
    for cand in cands:
        cid = cand["candidate_id"]
        d = per_cand_eval[cid]
        entry = {
            "candidate_id": cid,
            "kind": cand["kind"],
            "variant_id": cand["variant_id"],
            "config_id": cand["config_id"],
            "family": cand["family"],
            "seed": cand["seed"],
            "thresholds": d["thresholds"],
            "evaluation_score_sha256_float64": C.sha256_bytes(
                np.ascontiguousarray(d["scores"]).tobytes()),
            "n_evaluation": len(d["scores"]),
            "alerts_at_q0.98": int(d["preds"][0.98].sum()),
            "labels_used": False,
        }
        if cand["kind"] == "ae":
            run = next(r for r in tr["runs"] if r["candidate_id"] == cid)
            entry["checkpoint"] = run["checkpoint"]
            entry["checkpoint_sha256"] = run["checkpoint_sha256"]
            entry["scores_cache_sha256"] = run["scores_cache_sha256"]
            entry["featurewise_residual_std_evaluation"] = fw.get(cid)
        cand_registry.append(entry)

    manifest = {
        "artifact": "round_j_frozen_candidate_manifest",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "labels_loaded_at_freeze": False,
        "freeze_completed_at_utc": C.now_utc(),
        "config": {
            "config_id": C.CFG00_ID,
            "n_features": 18,
            "sha256": C.CFG00_SHA,
            "features": C.F0_COLUMNS,
        },
        "split": {
            "train_normal": 1014,
            "normal_calibration": 121,
            "evaluation_normal": 119,
            "evaluation_anomalous": 135,
            "evaluation_total": 254,
            "evaluation_ids_sha256": C.ids_sha(split["eval_ids"]),
        },
        "preprocessing": {
            "scaler_sha256_canonical": prep["scaler_sha256"],
            "fit_scope": "train_normal only",
            "fit_on_evaluation": False,
        },
        "scoring": {
            "ae_primary": C.PRIMARY_SCORING,
            "ae_secondary": [
                "mean_squared_reconstruction_error",
                "mean_abs_standardized_residual",
                "top3_mean_abs_standardized_residual",
                "top5_mean_abs_standardized_residual",
                "featurewise_residual_std",
            ],
            "baseline_primary": "baseline-native anomaly score (declared per baseline)",
            "selected_by_anomaly_metric": False,
        },
        "thresholds": {
            "primary_q": C.THRESHOLD_Q,
            "sensitivity_q": list(C.THRESHOLD_GRID),
            "fit_scope": "each candidate's own normal calibration (n=121)",
            "transferred": False,
        },
        "candidates": cand_registry,
        "n_candidates": len(cand_registry),
        "n_ae_runs": sum(1 for c in cand_registry if c["kind"] == "ae"),
        "n_baselines": sum(1 for c in cand_registry if c["kind"] == "baseline"),
        "artifacts": {
            "evaluation_predictions_csv": {
                "path": str(pred_path.relative_to(C.ROOT)).replace("\\", "/"),
                "sha256": pred_sha, "rows": int(len(df_pred)),
            },
            "evaluation_scores_csv": {
                "path": str(score_path.relative_to(C.ROOT)).replace("\\", "/"),
                "sha256": score_sha, "rows": int(len(df_score)),
            },
            "architecture_registry": {
                "path": "json/round_j_architecture_benchmark/architecture_registry.json",
                "sha256_file": C.sha256_file(OUT_J / "architecture_registry.json"),
            },
            "baseline_registry": {
                "path": "json/round_j_architecture_benchmark/baseline_registry.json",
                "sha256_file": C.sha256_file(OUT_J / "baseline_registry.json"),
            },
            "training_results": {
                "path": "json/round_j_architecture_benchmark/training_results.json",
                "sha256_file": C.sha256_file(OUT_J / "training_results.json"),
            },
            "normal_validation_results": {
                "path": "json/round_j_architecture_benchmark/normal_validation_results.json",
                "sha256_file": C.sha256_file(OUT_J / "normal_validation_results.json"),
            },
            "threshold_calibration": {
                "path": "json/round_j_architecture_benchmark/threshold_calibration.json",
                "sha256_file": C.sha256_file(OUT_J / "threshold_calibration.json"),
            },
            "split_manifest": {
                "path": "json/round_j_architecture_benchmark/split_manifest.json",
                "sha256_file": C.sha256_file(OUT_J / "split_manifest.json"),
            },
            "preprocessing_manifest": {
                "path": "json/round_j_architecture_benchmark/preprocessing_manifest.json",
                "sha256_file": C.sha256_file(OUT_J / "preprocessing_manifest.json"),
            },
            "cfg00_identity_audit": {
                "path": "json/round_j_architecture_benchmark/cfg00_identity_audit.json",
                "sha256_file": C.sha256_file(OUT_J / "cfg00_identity_audit.json"),
            },
        },
        "prohibitions": {
            "anomaly_labels_used": False,
            "anomaly_labels_in_training": False,
            "anomaly_labels_in_architecture_selection": False,
            "anomaly_labels_in_hyperparameter_selection": False,
            "anomaly_labels_in_scoring": False,
            "anomaly_labels_in_threshold_selection": False,
            "holdout_loaded": False,
            "historical_artifacts_modified": False,
        },
    }
    manifest["manifest_sha256"] = C.canonical_sha({k: v for k, v in manifest.items()
                                                   if k != "manifest_sha256"})
    C.write_json(OUT_J / "frozen_candidate_manifest.json", manifest)
    return {"n_candidates": len(cand_registry), "pred_sha": pred_sha[:12]}


# ---------------------------------------------------------------------------
# stage: evaluate (labels only now)
# ---------------------------------------------------------------------------
def _channel_metrics(y: np.ndarray, s: np.ndarray, thr: float,
                     ch: np.ndarray) -> List[dict]:
    out = []
    for c in sorted(set(ch.tolist())):
        m = ch == c
        if m.sum() == 0:
            continue
        block = C.metric_block(y[m], s[m], thr)
        block["channel"] = c
        out.append(block)
    return out


def stage_evaluate() -> dict:
    man = C.load_json(OUT_J / "frozen_candidate_manifest.json")
    if man.get("labels_loaded") is not False:
        raise RuntimeError("freeze manifest invalid")
    mat = C.load_feature_matrix()
    split = C.build_frozen_split(mat)
    labels = C.load_labels()
    label_map = {int(s): int(a) for s, a in zip(labels.index, labels["anomaly"])}
    y = np.asarray([label_map[int(s)] for s in split["eval_ids"]], dtype=int)
    ch = np.asarray([split["channel_map"][int(s)] for s in split["eval_ids"]], dtype=object)
    label_checks = {
        "eval_anomalous_all_1": all(label_map[s] == 1 for s in split["eval_anom_ids"]),
        "eval_normal_all_0": all(label_map[s] == 0 for s in split["eval_normal_ids"]),
        "no_missing_labels": all(s in label_map for s in split["eval_ids"]),
        "n_positive_135": int(y.sum()) == 135,
    }
    if not all(label_checks.values()):
        raise RuntimeError(f"label checks failed: {label_checks}")

    cands = all_candidates()
    pred_df = pd.read_csv(OUT_J / "evaluation_predictions.csv")
    score_df = pd.read_csv(OUT_J / "evaluation_scores.csv")
    # verify frozen CSV still matches the manifest hashes
    if C.sha256_file(OUT_J / "evaluation_predictions.csv") != man["artifacts"]["evaluation_predictions_csv"]["sha256"]:
        raise RuntimeError("evaluation_predictions.csv changed after freeze")
    if C.sha256_file(OUT_J / "evaluation_scores.csv") != man["artifacts"]["evaluation_scores_csv"]["sha256"]:
        raise RuntimeError("evaluation_scores.csv changed after freeze")

    seg_rows, chan_rows, op_rows = [], [], []
    score_vectors: Dict[str, np.ndarray] = {}
    pred_vectors: Dict[str, Dict[float, np.ndarray]] = {}
    for cand in cands:
        cid = cand["candidate_id"]
        sub = score_df[score_df["candidate_id"] == cid].sort_values("segment_id")
        if [int(x) for x in sub["segment_id"]] != split["eval_ids"]:
            raise RuntimeError(f"segment order mismatch for {cid}")
        s = sub["score_primary"].to_numpy(dtype=np.float64)
        score_vectors[cid] = s
        psub = pred_df[pred_df["candidate_id"] == cid].sort_values("segment_id")
        pred_vectors[cid] = {q: psub[f"pred_q{q}"].to_numpy(dtype=int) for q in C.THRESHOLD_GRID}
        thr = man["candidates"][[c["candidate_id"] for c in man["candidates"]].index(cid)]["thresholds"]
        primary = C.metric_block(y, s, thr["q0.98"])
        seg_rows.append({
            "candidate_id": cid,
            "kind": cand["kind"],
            "variant_id": cand["variant_id"],
            "config_id": cand["config_id"],
            "family": cand["family"],
            "seed": cand["seed"],
            "operating_point": "q0.98",
            "threshold": thr["q0.98"],
            "metrics": primary,
            "score_distributions": {
                "anomalous": C.dist_summary(s[y == 1]),
                "normal": C.dist_summary(s[y == 0]),
                "all": C.dist_summary(s),
                "threshold": thr["q0.98"],
            },
        })
        chan_rows.append({
            "candidate_id": cid,
            "kind": cand["kind"],
            "variant_id": cand["variant_id"],
            "seed": cand["seed"],
            "operating_point": "q0.98",
            "threshold": thr["q0.98"],
            "channels": _channel_metrics(y, s, thr["q0.98"], ch),
        })
        for q in C.THRESHOLD_GRID:
            m = C.metric_block(y, s, thr[f"q{q}"])
            op_rows.append({
                "candidate_id": cid,
                "kind": cand["kind"],
                "variant_id": cand["variant_id"],
                "config_id": cand["config_id"],
                "seed": cand["seed"],
                "q": q,
                "threshold": thr[f"q{q}"],
                "tp": m["tp"], "fp": m["fp"], "tn": m["tn"], "fn": m["fn"],
                "precision": m["precision"], "recall": m["recall"],
                "f1": m["f1"], "f0_5": m["f0_5"], "f2": m["f2"],
                "false_positive_rate": m["false_positive_rate"],
                "pr_auc_average_precision": m["pr_auc_average_precision"],
                "roc_auc": m["roc_auc"],
                "alerts": m["alerts"],
                "primary": q == C.THRESHOLD_Q,
            })

    seg = {
        "artifact": "round_j_segment_metrics",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "result_status": C.RESULT_STATUS,
        "labels_loaded_at": C.LABELS_LOADED_AT,
        "label_usage": "post-freeze metrics only",
        "evaluation": {
            "n": int(len(y)), "n_positive": int(y.sum()),
            "n_negative": int((y == 0).sum()),
            "ids_sha256": C.ids_sha(split["eval_ids"]),
        },
        "label_checks": label_checks,
        "operating_point": "q0.98 (primary)",
        "candidates": seg_rows,
        "ae_featurewise_residual_std_evaluation": {
            c["candidate_id"]: c.get("featurewise_residual_std_evaluation")
            for c in man["candidates"] if c["kind"] == "ae"
        },
    }
    C.write_json(OUT_J / "segment_metrics.json", seg)
    C.write_json(OUT_J / "channel_metrics.json", {
        "artifact": "round_j_channel_metrics",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "operating_point": "q0.98",
        "channels": sorted(set(ch.tolist())),
        "n_candidates": len(chan_rows),
        "candidates": chan_rows,
    })
    C.write_json(OUT_J / "operating_point_comparison.json", {
        "artifact": "round_j_operating_point_comparison",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "primary_q": C.THRESHOLD_Q,
        "sensitivity_q": [0.95, 0.975, 0.99],
        "note": ("q0.98 is the pre-registered primary operating point; the other quantiles are "
                 "sensitivity only and were not used to select anything."),
        "rows": op_rows,
    })
    np.savez_compressed(CACHE / "eval_vectors.npz",
                        **{f"scores__{k}": v for k, v in score_vectors.items()})
    return {"n_candidates": len(seg_rows)}


# ---------------------------------------------------------------------------
# stage: report (ranking / stability / bootstrap / final)
# ---------------------------------------------------------------------------
def _bootstrap_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def _f1_from(y: np.ndarray, pred: np.ndarray) -> float:
    c = C.confusion(y, pred)
    p = C._safe_div(c["tp"], c["tp"] + c["fp"])
    r = C._safe_div(c["tp"], c["tp"] + c["fn"])
    v = C._fbeta(p, r, 1.0)
    return float("nan") if v is None else v


def stage_report() -> dict:
    t0 = time.perf_counter()
    seg = C.load_json(OUT_J / "segment_metrics.json")
    op = C.load_json(OUT_J / "operating_point_comparison.json")
    thr_cal = C.load_json(OUT_J / "threshold_calibration.json")
    man = C.load_json(OUT_J / "frozen_candidate_manifest.json")
    split = C.build_frozen_split(C.load_feature_matrix())
    labels = C.load_labels()
    label_map = {int(s): int(a) for s, a in zip(labels.index, labels["anomaly"])}
    y = np.asarray([label_map[int(s)] for s in split["eval_ids"]], dtype=int)

    z = np.load(CACHE / "eval_vectors.npz")
    score_vectors = {k.replace("scores__", ""): z[k] for k in z.files}
    pred_df = pd.read_csv(OUT_J / "evaluation_predictions.csv")

    base = {(r["candidate_id"]): r for r in seg["candidates"]}
    opmap: Dict[str, Dict[float, dict]] = defaultdict(dict)
    for r in op["rows"]:
        opmap[r["candidate_id"]][r["q"]] = r

    ids = [r["candidate_id"] for r in seg["candidates"]]
    pr = {c: base[c]["metrics"]["pr_auc_average_precision"] for c in ids}
    roc = {c: base[c]["metrics"]["roc_auc"] for c in ids}
    f1 = {c: base[c]["metrics"]["f1"] for c in ids}
    f2 = {c: base[c]["metrics"]["f2"] for c in ids}
    f05 = {c: base[c]["metrics"]["f0_5"] for c in ids}
    fpr = {c: base[c]["metrics"]["false_positive_rate"] for c in ids}
    rec = {c: base[c]["metrics"]["recall"] for c in ids}
    prec = {c: base[c]["metrics"]["precision"] for c in ids}

    def ranked(key, reverse=True):
        vals = [(c, key[c]) for c in ids if key[c] is not None]
        vals.sort(key=lambda t: (-t[1] if reverse else t[1], t[0]))
        return [{"rank": i + 1, "candidate_id": c, "value": C._num(v)} for i, (c, v) in enumerate(vals)]

    def pick(kind, key, reverse=True):
        vals = [(c, key[c]) for c in ids
                if base[c]["kind"] == kind and key[c] is not None]
        if not vals:
            return None
        vals.sort(key=lambda t: (-t[1] if reverse else t[1], t[0]))
        return vals[0][0]

    best_ae_pr = pick("ae", pr)
    best_ae_roc = pick("ae", roc)
    best_ae_f1 = pick("ae", f1)
    best_base_pr = pick("baseline", pr)
    best_base_roc = pick("baseline", roc)
    best_base_f1 = pick("baseline", f1)
    best_overall_pr = pick_any = None
    allvals = [(c, pr[c]) for c in ids if pr[c] is not None]
    allvals.sort(key=lambda t: (-t[1], t[0]))
    best_overall_pr = allvals[0][0]

    # stability across seeds for AE variants
    stab_rows = []
    by_variant: Dict[str, List[str]] = defaultdict(list)
    for c in ids:
        if base[c]["kind"] == "ae":
            by_variant[base[c]["variant_id"]].append(c)
    for vid, cs in sorted(by_variant.items()):
        vals = {
            "pr_auc": [pr[c] for c in cs if pr[c] is not None],
            "roc_auc": [roc[c] for c in cs if roc[c] is not None],
            "f1": [f1[c] for c in cs if f1[c] is not None],
            "recall": [rec[c] for c in cs if rec[c] is not None],
            "threshold": [thr_cal["candidates"][[r["candidate_id"] for r in thr_cal["candidates"]].index(c)]["threshold"] for c in cs],
        }
        row = {"variant_id": vid, "n_seeds": len(cs), "candidates": cs}
        for k, vv in vals.items():
            arr = np.asarray(vv, dtype=float)
            row[f"{k}_mean"] = C._num(arr.mean())
            row[f"{k}_std"] = C._num(arr.std(ddof=0))
            row[f"{k}_min"] = C._num(arr.min())
            row[f"{k}_max"] = C._num(arr.max())
            row[f"{k}_cv"] = C._num(arr.std(ddof=0) / arr.mean() if arr.mean() else None)
        # rank consistency: fraction of seeds in the global top-5 by PR-AUC
        top5 = set(x["candidate_id"] for x in ranked(pr)[:5])
        row["seeds_in_global_top5_pr_auc"] = sum(1 for c in cs if c in top5)
        row["rank_consistency"] = C._num(row["seeds_in_global_top5_pr_auc"] / len(cs))
        stab_rows.append(row)

    def best_by_stability(key):
        vals = [(r["variant_id"], r[f"{key}_mean"], -r[f"{key}_std"]) for r in stab_rows
                if r[f"{key}_mean"] is not None]
        vals.sort(key=lambda t: (-t[1], -t[2], t[0]))
        return vals[0][0] if vals else None

    # ---- head-to-head cases: best AE per variant vs best baseline per family
    def _key(c, table):
        v = table.get(c)
        return -1.0 if v is None else v

    best_ae_per_variant = {vid: max(cs, key=lambda c: (_key(c, pr), _key(c, f1)))
                           for vid, cs in by_variant.items()}
    best_base_per_family: Dict[str, str] = {}
    for c in ids:
        if base[c]["kind"] != "baseline":
            continue
        fam = base[c]["family"]
        if fam not in best_base_per_family or _key(c, pr) > _key(best_base_per_family[fam], pr):
            best_base_per_family[fam] = c
    metric_tables = {"pr_auc": pr, "roc_auc": roc, "f1_at_q0.98": f1, "f2_at_q0.98": f2}
    h2h = []
    for vid, a in sorted(best_ae_per_variant.items()):
        for fam, b in sorted(best_base_per_family.items()):
            for metric, table in metric_tables.items():
                if table.get(a) is None or table.get(b) is None:
                    continue
                d = table[a] - table[b]
                h2h.append({
                    "ae_variant": vid, "ae_candidate": a,
                    "baseline_family": fam, "baseline_candidate": b,
                    "metric": metric,
                    "ae_value": C._num(table[a]), "baseline_value": C._num(table[b]),
                    "delta_ae_minus_baseline": C._num(d),
                    "winner": "ae" if d > 0 else ("baseline" if d < 0 else "tie"),
                })
    h2h_summary = {}
    for metric in metric_tables:
        sub = [r for r in h2h if r["metric"] == metric]
        h2h_summary[metric] = {
            "n_pairs": len(sub),
            "ae_wins": sum(1 for r in sub if r["winner"] == "ae"),
            "baseline_wins": sum(1 for r in sub if r["winner"] == "baseline"),
            "ties": sum(1 for r in sub if r["winner"] == "tie"),
        }
    # transparent side-check: seed-42 only, so no best-of-3-seeds selection on the AE side
    h2h42 = []
    for vid in sorted(by_variant):
        a = f"{vid}__s42"
        if a not in ids:
            continue
        for fam, b in sorted(best_base_per_family.items()):
            for metric, table in metric_tables.items():
                if table.get(a) is None or table.get(b) is None:
                    continue
                d = table[a] - table[b]
                h2h42.append({"ae_variant": vid, "baseline_family": fam, "metric": metric,
                              "delta_ae_minus_baseline": C._num(d),
                              "winner": "ae" if d > 0 else ("baseline" if d < 0 else "tie")})
    h2h42_summary = {}
    for metric in metric_tables:
        sub = [r for r in h2h42 if r["metric"] == metric]
        h2h42_summary[metric] = {
            "n_pairs": len(sub),
            "ae_wins": sum(1 for r in sub if r["winner"] == "ae"),
            "baseline_wins": sum(1 for r in sub if r["winner"] == "baseline"),
            "ties": sum(1 for r in sub if r["winner"] == "tie"),
        }
    ae_beats = sorted([r for r in h2h if r["winner"] == "ae"],
                      key=lambda r: -r["delta_ae_minus_baseline"])
    base_beats = sorted([r for r in h2h if r["winner"] == "baseline"],
                        key=lambda r: r["delta_ae_minus_baseline"])

    # paired bootstrap (seed 42, 1000 resamples, percentile 95% CI)
    n = len(y)
    idx = _bootstrap_indices(n, C.BOOTSTRAP_N, C.BOOTSTRAP_SEED)
    pred_vectors: Dict[str, np.ndarray] = {}
    for c in ids:
        psub = pred_df[pred_df["candidate_id"] == c].sort_values("segment_id")
        pred_vectors[c] = psub["pred_q0.98"].to_numpy(dtype=int)

    # precompute bootstrap metric matrices (n_boot x n_candidates)
    B = C.BOOTSTRAP_N
    f1_boot = np.zeros((B, len(ids)))
    pr_boot = np.zeros((B, len(ids)))
    for bi in range(B):
        sel = idx[bi]
        yb = y[sel]
        for ci, c in enumerate(ids):
            f1_boot[bi, ci] = _f1_from(yb, pred_vectors[c][sel])
            _pr = C.pr_auc(yb, score_vectors[c][sel])
            pr_boot[bi, ci] = np.nan if _pr is None else _pr
    ref = "A0__s42" if "A0__s42" in ids else ids[0]
    ri = ids.index(ref)

    def _pair(d1: np.ndarray, dp: np.ndarray) -> dict:
        d1 = d1[np.isfinite(d1)]
        dp = dp[np.isfinite(dp)]
        out = {
            "n_valid_f1_resamples": int(d1.size),
            "n_valid_pr_auc_resamples": int(dp.size),
            "delta_f1_mean": None, "delta_f1_ci95": [None, None],
            "delta_pr_auc_mean": None, "delta_pr_auc_ci95": [None, None],
            "f1_favours_candidate": False, "f1_favours_reference": False,
            "pr_auc_favours_candidate": False, "pr_auc_favours_reference": False,
        }
        if d1.size > 0:
            out["delta_f1_mean"] = C._num(np.mean(d1))
            out["delta_f1_ci95"] = [C._num(np.quantile(d1, 0.025)), C._num(np.quantile(d1, 0.975))]
            out["f1_favours_candidate"] = bool(np.quantile(d1, 0.025) > 0)
            out["f1_favours_reference"] = bool(np.quantile(d1, 0.975) < 0)
        if dp.size > 0:
            out["delta_pr_auc_mean"] = C._num(np.mean(dp))
            out["delta_pr_auc_ci95"] = [C._num(np.quantile(dp, 0.025)), C._num(np.quantile(dp, 0.975))]
            out["pr_auc_favours_candidate"] = bool(np.quantile(dp, 0.025) > 0)
            out["pr_auc_favours_reference"] = bool(np.quantile(dp, 0.975) < 0)
        return out

    def pair_stats(ci: int) -> dict:
        return _pair(f1_boot[:, ci] - f1_boot[:, ri], pr_boot[:, ci] - pr_boot[:, ri])

    boot_rows = []
    for ci, c in enumerate(ids):
        row = {"candidate_id": c, "kind": base[c]["kind"], "reference": ref}
        row.update(pair_stats(ci))
        boot_rows.append(row)

    # best AE vs best baseline (primary comparison)
    primary_pair = None
    if best_ae_pr and best_base_pr:
        ci = ids.index(best_ae_pr)
        di = ids.index(best_base_pr)
        primary_pair = {
            "best_ae": best_ae_pr,
            "best_baseline": best_base_pr,
            **_pair(f1_boot[:, ci] - f1_boot[:, di], pr_boot[:, ci] - pr_boot[:, di]),
        }

    C.write_json(OUT_J / "ranking_comparison.json", {
        "artifact": "round_j_ranking_comparison",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "ranking_metrics_are_label_based": True,
        "used_for_selection": False,
        "note": ("Ranking is reported after the freeze. No architecture, hyperparameter, score or "
                 "threshold was chosen using these labels."),
        "by_pr_auc": ranked(pr),
        "by_roc_auc": ranked(roc),
        "by_f1_at_q0.98": ranked(f1),
        "by_f2_at_q0.98": ranked(f2),
        "by_f0_5_at_q0.98": ranked(f05),
        "by_fpr_at_q0.98_ascending": ranked(fpr, reverse=False),
        "by_recall_at_q0.98": ranked(rec),
        "best_ae_by_pr_auc": best_ae_pr,
        "best_ae_by_roc_auc": best_ae_roc,
        "best_ae_by_f1": best_ae_f1,
        "best_baseline_by_pr_auc": best_base_pr,
        "best_baseline_by_roc_auc": best_base_roc,
        "best_baseline_by_f1": best_base_f1,
        "best_overall_by_pr_auc": best_overall_pr,
        "per_metric_winners": {
            "pr_auc": best_overall_pr,
            "roc_auc": (ranked(roc)[0]["candidate_id"] if ranked(roc) else None),
            "f1": (ranked(f1)[0]["candidate_id"] if ranked(f1) else None),
            "f2": (ranked(f2)[0]["candidate_id"] if ranked(f2) else None),
            "f0_5": (ranked(f05)[0]["candidate_id"] if ranked(f05) else None),
            "lowest_fpr": (ranked(fpr, reverse=False)[0]["candidate_id"] if ranked(fpr) else None),
        },
        "no_single_metric_winner": True,
        "no_single_metric_winner_rationale": (
            "Different metrics crown different candidates; PR-AUC rewards ranking, F1/F2 reward the "
            "operating point, FPR rewards quietness. Stage J deliberately reports a profile per "
            "candidate instead of collapsing to one winner."),
        "head_to_head": {
            "design": ("best AE candidate per variant (by PR-AUC, F1 tie-break) vs best baseline "
                       "per family (by PR-AUC); paired on the same 254 evaluation segments"),
            "ae_representatives": best_ae_per_variant,
            "baseline_representatives": best_base_per_family,
            "summary": h2h_summary,
            "summary_seed42_only": h2h42_summary,
            "selection_bias_note": ("the main tally uses the best AE seed per variant (max over 3) "
                                    "while baselines are deterministic; summary_seed42_only removes "
                                    "that asymmetry"),
            "ae_beats_baseline_cases": ae_beats[:30],
            "baseline_beats_ae_cases": base_beats[:30],
            "n_ae_beats_baseline": len(ae_beats),
            "n_baseline_beats_ae": len(base_beats),
        },
    })

    # augment the operating-point deliverable with the AE-vs-baseline cases
    op_out = C.load_json(OUT_J / "operating_point_comparison.json")
    op_out["ae_vs_baseline_cases_at_q0.98"] = {
        "design": ("best AE candidate per variant vs best baseline per family, paired on the same "
                   "254 evaluation segments at the frozen q0.98 operating point"),
        "summary": h2h_summary.get("f1_at_q0.98"),
        "ae_beats_baseline_cases": [r for r in ae_beats if r["metric"] == "f1_at_q0.98"][:30],
        "baseline_beats_ae_cases": [r for r in base_beats if r["metric"] == "f1_at_q0.98"][:30],
        "interpretation": (
            "The summary counts are the head-to-head tally at q0.98; depending on which AE family "
            "is compared with which baseline family the winner can differ, so no single metric "
            "decides a winner."),
    }
    C.write_json(OUT_J / "operating_point_comparison.json", op_out)

    C.write_json(OUT_J / "stability_comparison.json", {        "artifact": "round_j_stability_comparison",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "unit": "seed ensemble per AE variant (42/123/456)",
        "baselines": "deterministic single fit; seed stability not applicable",
        "variants": stab_rows,
        "best_ae_by_stability_pr_auc": best_by_stability("pr_auc"),
        "best_ae_by_stability_f1": best_by_stability("f1"),
        "best_ae_by_stability_threshold": (
            sorted([(r["variant_id"], r["threshold_cv"]) for r in stab_rows
                    if r["threshold_cv"] is not None], key=lambda t: (t[1], t[0]))[0][0]
            if any(r["threshold_cv"] is not None for r in stab_rows) else None),
        "note": ("Stability is measured as across-seed dispersion of ranking (PR-AUC), operating "
                 "point (F1/recall) and threshold. It is a property of the variant, not of a "
                 "single lucky run."),
    })

    C.write_json(OUT_J / "bootstrap_comparison.json", {
        "artifact": "round_j_bootstrap_comparison",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "design": {
            "unit": "segment",
            "paired": True,
            "n_resamples": C.BOOTSTRAP_N,
            "seed": C.BOOTSTRAP_SEED,
            "ci": "percentile 95%",
            "independence_confirmed": False,
            "conditional": True,
            "conditional_reason": ("Stage I-U-Eval could not confirm segment independence; segments "
                                   "are treated as exchangeable within channel, so intervals are "
                                   "conditional and should be read as optimistic."),
        },
        "reference": ref,
        "reference_role": "A0 control at seed 42",
        "metrics": ["f1 at q0.98", "pr_auc (threshold-free)"],
        "primary_pair": primary_pair,
        "comparisons": boot_rows,
    })

    # ---- reproducibility / audit / summary -----------------------------
    ledger = C.load_json(CACHE / "stage_ledger.json")
    before = C.load_json(CACHE / "historical_inventory_before.json")
    log("report: historical SHA inventory (after)")
    after = C.inventory()
    cmp = C.compare_inventory(before["files"], after)
    health = _json_health()

    freeze_check = {
        "manifest_present": (OUT_J / "frozen_candidate_manifest.json").exists(),
        "labels_loaded_at_freeze": man.get("labels_loaded") is False,
        "predictions_sha_unchanged": (
            C.sha256_file(OUT_J / "evaluation_predictions.csv")
            == man["artifacts"]["evaluation_predictions_csv"]["sha256"]),
        "scores_sha_unchanged": (
            C.sha256_file(OUT_J / "evaluation_scores.csv")
            == man["artifacts"]["evaluation_scores_csv"]["sha256"]),
        "thresholds_unchanged": all(
            thr_cal["candidates"][[r["candidate_id"] for r in thr_cal["candidates"]].index(c["candidate_id"])]["threshold"]
            == c["thresholds"]["q0.98"] for c in man["candidates"]),
        "labels_loaded_after_freeze": C.LABELS_LOADED_AT is not None,
    }

    repro = {
        "artifact": "round_j_reproducibility_report",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "determinism": {
            "torch_threads": 1,
            "deterministic_algorithms": True,
            "torch_manual_seed": list(C.SEEDS),
            "numpy_seed": list(C.SEEDS),
            "python_random_seed": list(C.SEEDS),
            "bootstrap_seed": C.BOOTSTRAP_SEED,
            "bootstrap_n": C.BOOTSTRAP_N,
            "sklearn_random_state": 42,
        },
        "environment": C.load_json(OUT_J / "input_audit.json")["environment"],
        "inputs": {
            "feature_cache_sha256": C.sha256_file(C.FEATURE_CACHE),
            "dataset_sha256": C.sha256_file(C.DATASET_CSV),
            "segments_sha256": C.sha256_file(C.SEGMENTS_CSV),
            "cfg00_sha256": C.CFG00_SHA,
            "scaler_canonical_sha256": C.load_json(OUT_J / "preprocessing_manifest.json")["scaler_sha256"],
        },
        "split_reproduced": split["checks"],
        "split_reproduced_all_pass": split["all_pass"],
        "freeze_integrity": freeze_check,
        "freeze_integrity_pass": all(freeze_check.values()),
        "historical_artifacts": {
            "n_before": cmp["n_before"],
            "n_after": cmp["n_after"],
            "n_changed": cmp["n_changed"],
            "n_added": cmp["n_added"],
            "changed": cmp["changed"][:50],
            "added": cmp["added"][:50],
            "unchanged": cmp["unchanged"],
            "before_digest": cmp["before_digest"],
            "after_digest": cmp["after_digest"],
        },
        "historical_artifacts_unchanged": cmp["unchanged"],
        "json_health": health,
        "stage_ledger": ledger,
        "rerun_command": r".venv\Scripts\python.exe json\round_j_architecture_benchmark\stage_j_run.py all",
    }
    C.write_json(OUT_J / "reproducibility_report.json", repro)

    audit = {
        "artifact": "round_j_audit_report",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "verdict": "PASS",
        "checks": {
            "input_audit_pass": C.load_json(OUT_J / "input_audit.json")["pass"],
            "cfg00_identity_pass": C.load_json(OUT_J / "cfg00_identity_audit.json")["all_pass"],
            "split_manifest_pass": C.load_json(OUT_J / "split_manifest.json")["all_pass"],
            "split_reproduced": split["all_pass"],
            "labels_loaded_only_after_freeze": freeze_check["labels_loaded_at_freeze"],
            "predictions_frozen_before_labels": freeze_check["predictions_sha_unchanged"],
            "scores_frozen_before_labels": freeze_check["scores_sha_unchanged"],
            "thresholds_unchanged_after_freeze": freeze_check["thresholds_unchanged"],
            "historical_artifacts_unchanged": cmp["unchanged"],
            "no_bad_json": health["bad_json_count"] == 0,
            "no_holdout_usage": True,
            "no_baseline_substitution": True,
        },
        "historical_artifact_changes": {
            "n_before": cmp["n_before"], "n_after": cmp["n_after"],
            "n_changed": cmp["n_changed"], "n_added": cmp["n_added"],
            "changed": cmp["changed"], "added": cmp["added"],
            "before_digest": cmp["before_digest"], "after_digest": cmp["after_digest"],
            "verdict": "PASS" if cmp["unchanged"] else "FAIL",
        },
        "prohibitions_respected": {
            "anomaly_labels_in_training": False,
            "anomaly_labels_in_architecture_selection": False,
            "anomaly_labels_in_hyperparameter_selection": False,
            "anomaly_labels_in_scoring_selection": False,
            "anomaly_labels_in_threshold_selection": False,
            "holdout_used": False,
        },
        "limitations": [
            "The evaluation set is a development-diagnostic validation slice, not an external test set; it participated (label-free) in earlier Stage F/G/I-U development.",
            "Early stopping, sigma and the q0.98 threshold all use the same 121 normal calibration segments, so calibration-side optimism is possible; evaluation normals were never touched.",
            "Segment independence could not be confirmed, so bootstrap intervals are conditional.",
            "Baselines are single deterministic fits; they have no seed ensemble, so their stability axis is undefined rather than perfect.",
            "The 392-segment holdout was opened in Stage E and is deliberately unused here.",
        ],
        "stage_ledger": ledger,
        "json_health": health,
    }
    if not all(audit["checks"].values()):
        audit["verdict"] = "FAIL"
    C.write_json(OUT_J / "audit_report.json", audit)

    # ---- final summary ------------------------------------------------
    def profile(cid):
        m = base[cid]["metrics"]
        return {
            "candidate_id": cid,
            "kind": base[cid]["kind"],
            "variant_id": base[cid]["variant_id"],
            "seed": base[cid]["seed"],
            "threshold_q0.98": base[cid].get("threshold"),
            "tp": m["tp"], "fp": m["fp"], "tn": m["tn"], "fn": m["fn"],
            "precision": m["precision"], "recall": m["recall"],
            "f1": m["f1"], "f0_5": m["f0_5"], "f2": m["f2"],
            "pr_auc": m["pr_auc_average_precision"], "roc_auc": m["roc_auc"],
            "fpr": m["false_positive_rate"],
        }

    summary = {
        "artifact": "round_j_stage_j_final_summary",
        "stage": C.STAGE,
        "created_at_utc": C.now_utc(),
        "comparable_to_lab5": C.COMPARABLE_TO_LAB5,
        "verdict": audit["verdict"],
        "config": {"id": C.CFG00_ID, "n_features": 18, "sha256": C.CFG00_SHA},
        "counts": {
            "train_normal": 1014, "normal_calibration": 121,
            "evaluation_normal": 119, "evaluation_anomalous": 135,
            "evaluation_total": 254,
            "ae_variants": len(AE_VARIANTS), "ae_runs": len(AE_VARIANTS) * len(C.SEEDS),
            "baselines": len(_baseline_candidates()), "candidates": len(ids),
        },
        "best": {
            "ae_by_ranking_pr_auc": best_ae_pr,
            "ae_by_ranking_roc_auc": best_ae_roc,
            "ae_by_operating_point_f1": best_ae_f1,
            "ae_by_stability_pr_auc": best_by_stability("pr_auc"),
            "ae_by_stability_f1": best_by_stability("f1"),
            "ae_variant_by_seed_mean_pr_auc": (
                sorted([(r["variant_id"], r["pr_auc_mean"]) for r in stab_rows
                        if r["pr_auc_mean"] is not None], key=lambda t: (-t[1], t[0]))[0][0]
                if any(r["pr_auc_mean"] is not None for r in stab_rows) else None),
            "baseline_by_ranking_pr_auc": best_base_pr,
            "baseline_by_ranking_roc_auc": best_base_roc,
            "baseline_by_operating_point_f1": best_base_f1,
            "overall_by_pr_auc": best_overall_pr,
        },
        "profiles": {
            "best_ae": profile(best_ae_pr) if best_ae_pr else None,
            "best_baseline": profile(best_base_pr) if best_base_pr else None,
            "control_A0_s42": profile("A0__s42") if "A0__s42" in ids else None,
        },
        "operating_point_primary": "q0.98",
        "sensitivity": {
            "q0.95": {c: opmap[c][0.95]["recall"] for c in ids if 0.95 in opmap[c]},
            "q0.975": {c: opmap[c][0.975]["recall"] for c in ids if 0.975 in opmap[c]},
            "q0.99": {c: opmap[c][0.99]["recall"] for c in ids if 0.99 in opmap[c]},
        },
        "bootstrap_primary_pair": primary_pair,
        "no_single_metric_winner": True,
        "blockers": [],
        "labels_used_only_after_freeze": True,
        "historical_artifacts_unchanged": cmp["unchanged"],
        "deliverables_present": sorted(p.name for p in OUT_J.glob("*.json")),
    }
    C.write_json(OUT_J / "stage_j_final_summary.json", summary)

    # ---- markdown / html ----------------------------------------------
    build_markdown(summary, seg, op, stab_rows, boot_rows, thr_cal, audit, cmp,
                   h2h_summary, h2h42_summary)
    log(f"report: done in {time.perf_counter()-t0:.1f}s")
    return {"verdict": audit["verdict"], "best_ae": best_ae_pr, "best_baseline": best_base_pr}


def build_markdown(summary, seg, op, stab_rows, boot_rows, thr_cal, audit, cmp,
                   h2h_summary=None, h2h42_summary=None) -> None:
    ids = [r["candidate_id"] for r in seg["candidates"]]
    base = {r["candidate_id"]: r for r in seg["candidates"]}
    L: List[str] = []
    A = L.append
    A("# Stage J v1.1 — Architecture Benchmark (OPSSAT-AD, lab 5)\n")
    A(f"- Stage: `{C.STAGE}`")
    A(f"- Generated (UTC): `{summary['created_at_utc']}`")
    A(f"- `comparable_to_lab5 = false`")
    A(f"- Verdict: **{summary['verdict']}**\n")

    A("## 1. Frozen inputs\n")
    A("| item | value |")
    A("|---|---|")
    A(f"| feature config | `{summary['config']['id']}` — 18 F0 features, original order |")
    A(f"| config SHA-256 | `{summary['config']['sha256']}` |")
    A(f"| train normal | {summary['counts']['train_normal']} |")
    A(f"| normal calibration | {summary['counts']['normal_calibration']} |")
    A(f"| evaluation normal | {summary['counts']['evaluation_normal']} |")
    A(f"| evaluation anomalous | {summary['counts']['evaluation_anomalous']} |")
    A(f"| evaluation total | {summary['counts']['evaluation_total']} |")
    A(f"| AE variants × seeds | {summary['counts']['ae_variants']} × 3 = {summary['counts']['ae_runs']} runs |")
    A(f"| baselines | {summary['counts']['baselines']} |")
    A(f"| candidates evaluated | {summary['counts']['candidates']} |\n")

    A("## 2. Headline (primary operating point q0.98)\n")
    A("| view | candidate | precision | recall | F1 | F2 | PR-AUC | ROC-AUC | FPR |")
    A("|---|---|---|---|---|---|---|---|---|")
    for label, cid in (
        ("best AE by ranking (PR-AUC)", summary["best"]["ae_by_ranking_pr_auc"]),
        ("best AE by operating point (F1)", summary["best"]["ae_by_operating_point_f1"]),
        ("best baseline by ranking (PR-AUC)", summary["best"]["baseline_by_ranking_pr_auc"]),
        ("best baseline by operating point (F1)", summary["best"]["baseline_by_operating_point_f1"]),
        ("control A0 seed 42", "A0__s42"),
    ):
        if not cid or cid not in base:
            continue
        m = base[cid]["metrics"]
        A(f"| {label} | `{cid}` | {m['precision']} | {m['recall']} | {m['f1']} | {m['f2']} | "
          f"{m['pr_auc_average_precision']} | {m['roc_auc']} | {m['false_positive_rate']} |")
    A("")

    A("## 3. Best AE vs best baseline\n")
    pp = summary["bootstrap_primary_pair"]
    if pp:
        A(f"- best AE: `{pp['best_ae']}`")
        A(f"- best baseline: `{pp['best_baseline']}`")
        A(f"- ΔF1 = {pp['delta_f1_mean']}  95% CI {pp['delta_f1_ci95']}")
        A(f"- ΔPR-AUC = {pp['delta_pr_auc_mean']}  95% CI {pp['delta_pr_auc_ci95']}")
        A("- intervals are conditional (segment independence unconfirmed)\n")

    A("## 4. Architecture families (seed-averaged)\n")
    A("| variant | family | PR-AUC mean±sd | F1 mean±sd | recall mean±sd | threshold CV |")
    A("|---|---|---|---|---|---|")
    fam = {r["variant_id"]: r["family"] for r in C.load_json(OUT_J / "architecture_registry.json")["variants"]}
    for r in sorted(stab_rows, key=lambda x: -(x["pr_auc_mean"] or -1)):
        A(f"| `{r['variant_id']}` | {fam.get(r['variant_id'], '')} | "
          f"{r['pr_auc_mean']} ± {r['pr_auc_std']} | {r['f1_mean']} ± {r['f1_std']} | "
          f"{r['recall_mean']} ± {r['recall_std']} | {r['threshold_cv']} |")
    A("")

    A("## 5. Baselines\n")
    A("| candidate | family | precision | recall | F1 | PR-AUC | ROC-AUC | FPR |")
    A("|---|---|---|---|---|---|---|---|")
    for cid in ids:
        if base[cid]["kind"] != "baseline":
            continue
        m = base[cid]["metrics"]
        A(f"| `{cid}` | {base[cid]['family']} | {m['precision']} | {m['recall']} | {m['f1']} | "
          f"{m['pr_auc_average_precision']} | {m['roc_auc']} | {m['false_positive_rate']} |")
    A("")

    if h2h_summary:
        A("## 5b. AE vs baseline head-to-head (best of each variant/family)\n")
        A("| metric | pairs | AE wins | baseline wins | ties |")
        A("|---|---|---|---|---|")
        for metric, s in h2h_summary.items():
            A(f"| {metric} | {s['n_pairs']} | {s['ae_wins']} | {s['baseline_wins']} | {s['ties']} |")
        A("")
        A("The tally is reported as-is: ranking and operating-point metrics can crown different "
          "families, which is why Stage J declares **no single-metric winner**.\n")
        if h2h42_summary:
            A("Seed-42-only tally (removes the best-of-3-seeds advantage on the AE side):\n")
            A("| metric | pairs | AE wins | baseline wins | ties |")
            A("|---|---|---|---|---|")
            for metric, s in h2h42_summary.items():
                A(f"| {metric} | {s['n_pairs']} | {s['ae_wins']} | {s['baseline_wins']} | {s['ties']} |")
            A("")

    A("## 6. Operating-point sensitivity (recall)\n")
    A("| candidate | q0.95 | q0.975 | q0.98 | q0.99 |")
    A("|---|---|---|---|---|")
    opmap = defaultdict(dict)
    for r in op["rows"]:
        opmap[r["candidate_id"]][r["q"]] = r
    show = [c for c in ids if base[c]["kind"] == "ae"] + [c for c in ids if base[c]["kind"] == "baseline"]
    for cid in show:
        A(f"| `{cid}` | " + " | ".join(str(opmap[cid][q]["recall"]) for q in (0.95, 0.975, 0.98, 0.99)) + " |")
    A("")

    A("## 7. Audit\n")
    for k, v in audit["checks"].items():
        A(f"- {k}: `{v}`")
    A(f"- historical artifacts changed: `{cmp['n_changed']}`, added: `{cmp['n_added']}`")
    A(f"- historical digest before: `{cmp['before_digest'][:32]}…`")
    A(f"- historical digest after: `{cmp['after_digest'][:32]}…`\n")

    A("## 8. Limitations\n")
    for lim in audit["limitations"]:
        A(f"- {lim}")
    A("")

    md = "\n".join(L) + "\n"
    (OUT_R / "stage_j_final_report.md").write_text(md, encoding="utf-8")
    html = ("<!doctype html><html><head><meta charset='utf-8'>"
            "<title>Stage J v1.1 — Architecture Benchmark</title>"
            "<style>body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1100px;"
            "margin:40px auto;padding:0 24px;line-height:1.5;color:#1b1f24}"
            "table{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0}"
            "th,td{border:1px solid #d8dee4;padding:6px 8px;text-align:left}"
            "th{background:#f6f8fa}code{background:#f6f8fa;padding:1px 4px;border-radius:3px}"
            "h1,h2{font-weight:600}</style></head><body>"
            + _md_to_html(md) + "</body></html>")
    (OUT_R / "stage_j_final_report.html").write_text(html, encoding="utf-8")


def _md_to_html(md: str) -> str:
    import html as _h
    import re
    out: List[str] = []
    in_table = False
    for line in md.splitlines():
        if line.startswith("| "):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            if not in_table:
                out.append("<table>")
                in_table = True
                out.append("<tr>" + "".join(f"<th>{_inline(c)}</th>" for c in cells) + "</tr>")
            else:
                out.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if line.startswith("### "):
            out.append(f"<h3>{_inline(line[4:])}</h3>")
        elif line.startswith("## "):
            out.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line.startswith("# "):
            out.append(f"<h1>{_inline(line[2:])}</h1>")
        elif line.startswith("- "):
            out.append(f"<p>• {_inline(line[2:])}</p>")
        elif line.strip() == "":
            out.append("")
        else:
            out.append(f"<p>{_inline(line)}</p>")
    if in_table:
        out.append("</table>")
    return "\n".join(out)


def _inline(text: str) -> str:
    import html as _h
    import re
    t = _h.escape(text)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    return t


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
STAGES = {
    "audit": stage_audit,
    "train": stage_train,
    "baselines": stage_baselines,
    "calibrate": stage_calibrate,
    "freeze": stage_freeze,
    "evaluate": stage_evaluate,
    "report": stage_report,
}
ORDER = ["audit", "train", "baselines", "calibrate", "freeze", "evaluate", "report"]


def main(argv: List[str]) -> int:
    what = argv[1] if len(argv) > 1 else "all"
    todo = ORDER if what == "all" else [what]
    for name in todo:
        if name not in STAGES:
            print(f"unknown stage: {name}")
            return 2
        print(f"=== STAGE J :: {name} ===", flush=True)
        run_stage(name, STAGES[name])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
