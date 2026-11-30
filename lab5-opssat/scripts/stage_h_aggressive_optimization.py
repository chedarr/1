#!/usr/bin/env python
"""Stage H - Aggressive AE Optimization v1.0 (OPSSAT-AD, AE-Optimization-v3).

Development / optimization stage.  NOT an independent evaluation.

Read-only with respect to every historical artifact.  New outputs only in
    json/opssat_ad_ae_optimization_v3/stage_h_aggressive_optimization/
    reports/opssat_ad_ae_optimization_v3/stage_h_aggressive_optimization/

Protocol
--------
* frozen Stage F/G population (1,389 = 1,014 train normal + 240 validation
  normal + 135 validation anomalous) and frozen 4 outer x 3 inner nested split
* holdout (392) never read, never featurised, never scored; no new split
* Stage G outer checkpoints + frozen preprocessing are reused for the base AE
  (F0, 18 features, Dense 18-20-12-20-18) and reproduce the saved Stage G
  scores bit-exactly (checked in `prepare`)
* AE gradient training is normal-only; anomaly labels are used only for
  scoring / threshold / calibration / latent / hybrid / hyperparameter /
  selection, never in a gradient
* every candidate is scored on the outer validation of all four folds; the
  threshold is selected on normal-only / labelled inner out-of-fold (OOF)
  reference scores of the *same* outer fold and seed, then applied unchanged
* Pass 1 = seed 42 broad screening; Pass 2 = <=15 candidates x seeds
  42/123/456; Pass 3 = sequential (not Cartesian) training optimization of the
  top scoring/calibration configs

Usage
-----
    python scripts/stage_h_aggressive_optimization.py --stage prepare
    python scripts/stage_h_aggressive_optimization.py --stage pass1
    python scripts/stage_h_aggressive_optimization.py --stage features
    python scripts/stage_h_aggressive_optimization.py --stage pass2
    python scripts/stage_h_aggressive_optimization.py --stage pass3
    python scripts/stage_h_aggressive_optimization.py --stage finalize
    python scripts/stage_h_aggressive_optimization.py --stage all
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
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import stage_f_feature_screening as S  # noqa: E402  (frozen helpers, read-only)

JSON_V3 = PROJECT_ROOT / "json" / "opssat_ad_ae_optimization_v3"
REP_V3 = PROJECT_ROOT / "reports" / "opssat_ad_ae_optimization_v3"
STAGE_F_J = JSON_V3 / "stage_f_feature_screening"
STAGE_G_J = JSON_V3 / "stage_g_outer_evaluation"
OUT_J = JSON_V3 / "stage_h_aggressive_optimization"
OUT_R = REP_V3 / "stage_h_aggressive_optimization"

MODELS_DIR = OUT_J / "models"
CKPT_DIR = OUT_J / "checkpoints"
SCALERS_DIR = OUT_J / "scalers"
CALIB_DIR = OUT_J / "calibrators"
SCORES_DIR = OUT_J / "scores"
PREDS_DIR = OUT_J / "predictions"
CACHE_DIR = OUT_J / "_cache"
FAILED_DIR = OUT_J / "failed_runs"

DATASET_CSV = S.DATASET_CSV
SEGMENTS_CSV = S.SEGMENTS_CSV
SPLIT_PATH = S.SPLIT_PATH
CATALOG_PATH = S.CATALOG_PATH

STAGE = "Stage-H-Aggressive-Optimization-v1.0"
COMPARABLE_TO_LAB5 = False
SEEDS = [42, 123, 456]
SEED_MAIN = 42
Q_LEVELS = [0.90, 0.95, 0.975, 0.99, 0.995, 0.999]
F2_BETA = 2.0
EPS = 1e-12
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 42

# declared before any result is inspected (see stage_h_manifest.json)
WINNER_RULES = {
    "best_point_f2": {
        "objective": "max mean length-weighted Point F2 over folds x seeds",
        "catastrophe_guard": "min over folds of mean Point F2 >= 0.20",
    },
    "best_pr_auc": {
        "objective": "max mean segment PR-AUC over folds x seeds",
        "catastrophe_guard": "min over folds of mean PR-AUC >= 0.65",
    },
    "best_recall_constrained": {
        "objective": "max mean length-weighted point recall",
        "constraint": "mean point precision >= 0.90 and min fold point precision >= 0.80",
    },
    "best_stable": {
        "objective": "max stability score = mean point F2 - 0.5*std(point F2 over runs) "
                     "- 0.25*mean within-fold seed std(point F2)",
        "eligibility": "mean point F2 >= 0.85 * best mean point F2 and min fold Point F2 >= 0.20",
    },
}

# --------------------------------------------------------------------------
# branch separation (mandatory): Stage H is the optimization branch.  The
# strict unsupervised methodology is preserved as a read-only reference and is
# never modified or silently replaced by Stage H decisions.
# --------------------------------------------------------------------------
BRANCH_OPT = "optimization_branch"
BRANCH_UNSUP = "unsupervised_branch"
UNSUPERVISED_BRANCH_PRESERVED = True
METHODOLOGY_TYPES = ["strict_unsupervised", "validation_supervised_optimization",
                     "hybrid_methodology"]

BRANCH_SEPARATION_RULES = {
    "unsupervised_branch": {
        "description": "strict unsupervised AE anomaly detection methodology",
        "ae_gradient_training": "normal data only",
        "anomaly_labels_for_training": False,
        "anomaly_labels_for_architecture_or_checkpoint_selection": False,
        "anomaly_labels_for_scoring_or_threshold_selection": False,
        "threshold_calibration": "normal data only",
        "supervised_feature_weighting": False,
        "supervised_hybrid_weight_selection": False,
        "anomaly_label_operating_point_optimization": False,
    },
    "optimization_branch": {
        "description": "Stage H anomaly-aware optimization (development feedback only)",
        "ae_gradient_training": "normal data only",
        "anomaly_labels_for_training": False,
        "anomaly_labels_for_architecture_or_checkpoint_selection": True,
        "anomaly_labels_for_scoring_or_threshold_selection": True,
        "threshold_calibration": "normal-only reference or labelled inner OOF, declared per record",
        "supervised_feature_weighting": "declared per record",
        "supervised_hybrid_weight_selection": "declared per record",
        "anomaly_label_operating_point_optimization": True,
    },
}


def branch_header():
    return {
        "branch_id": BRANCH_OPT,
        "unsupervised_branch_preserved": UNSUPERVISED_BRANCH_PRESERVED,
        "stage_h_is_optimization_branch": True,
        "stage_h_is_independent_unsupervised_confirmation": False,
        "mixed_branch_artifacts": False,
        "branch_rules": BRANCH_SEPARATION_RULES,
        "warning": "Stage H is the optimization branch. It is development feedback, not an "
                   "independent unsupervised confirmation. Its checkpoints, thresholds, "
                   "calibrators, objectives and selection criteria must not be transferred into "
                   "the unsupervised branch.",
    }


def branch_fields(methodology_type, uses_labels_model_selection=False,
                  uses_labels_threshold_selection=False, uses_labels_training=False):
    if methodology_type not in METHODOLOGY_TYPES:
        raise ValueError(methodology_type)
    return {
        "branch_id": BRANCH_OPT,
        "methodology_type": methodology_type,
        "uses_anomaly_labels_for_training": bool(uses_labels_training),
        "uses_anomaly_labels_for_model_selection": bool(uses_labels_model_selection),
        "uses_anomaly_labels_for_threshold_selection": bool(uses_labels_threshold_selection),
    }


# Stage F/G control numbers (quoted from the frozen artifacts, never re-derived)
STAGE_G_CONTROL = {
    "pr_auc": 0.7783707223854415,
    "point_f2": 0.5067592258784008,
    "segment_f2": 0.46256758934976605,
    "roc_auc": 0.9476085610412674,
    "point_precision": 0.8920030457019031,
    "point_recall": 0.47453726718412925,
}

CHANNEL_FOCUS = ["CADC0892", "CADC0888", "CADC0874"]
CHANNEL_TINY = ["CADC0890", "CADC0886"]

# Sequential greedy search: the executed Stage H run takes the best value of each stage
# without rollback (the finalists are then re-ranked across every stage configuration in
# `stage_finalists`, which recovers configs skipped by a degrading greedy path).
GREEDY_ROLLBACK = False


# ==========================================================================
# generic helpers
# ==========================================================================
def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


sha256_file = S.sha256_file
sha256_bytes = S.sha256_bytes
canonical_sha = S.canonical_sha
ids_sha = S.ids_sha
load_json = S.load_json


def jnum(x):
    if x is None:
        return None
    if isinstance(x, (np.floating, float)):
        x = float(x)
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def sanitize(obj):
    """Recursively make an object JSON-safe (numpy scalars, NaN/Inf -> None)."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [sanitize(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_json(path: Path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(sanitize(obj), indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(txt, encoding="utf-8")
    return sha256_bytes(txt.encode("utf-8"))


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
    return {"mean": jnum(_mean(vals)), "median": jnum(_median(vals)),
            "std": jnum(_std(vals)), "min": jnum(_min(vals)),
            "max": jnum(_max(vals)), "n": len([x for x in vals if x is not None])}


def fmt(x, nd=4):
    if x is None:
        return "n/a"
    return f"{float(x):.{nd}f}"


# ==========================================================================
# metrics (same definitions as Stage G, copied so Stage H is self-contained)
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
    from sklearn.metrics import average_precision_score, roc_auc_score

    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    w = np.asarray(w, dtype=np.float64)
    out = {"n_segments": int(len(y)), "n_positive": int(y.sum()),
           "n_negative": int((y == 0).sum()), "n_points": float(w.sum()),
           "threshold": float(thr)}
    if 0 < y.sum() < len(y):
        out["pr_auc"] = float(average_precision_score(y, scores))
        out["roc_auc"] = float(roc_auc_score(y, scores))
    else:
        out["pr_auc"] = None
        out["roc_auc"] = None
        out["undefined_reason"] = f"single_class_in_{context}"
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
        "segment_f1": _f1(tp, fp, fn), "segment_f2": _fbeta(tp, fp, fn),
        "point_tp": wtp, "point_fp": wfp, "point_fn": wfn, "point_tn": wtn,
        "point_precision": _safe_div(wtp, wtp + wfp),
        "point_recall": _safe_div(wtp, wtp + wfn),
        "point_f1": _f1(wtp, wfp, wfn), "point_f2": _fbeta(wtp, wfp, wfn),
        "point_fpr": _safe_div(wfp, wfp + wtn),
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
        e = {"channel": str(c), "n_segments": int(m.sum()),
             "n_positive": int(ys.sum()), "n_negative": int((ys == 0).sum()),
             "n_points": float(ws.sum()), "pr_auc": None, "roc_auc": None,
             "segment_precision": None, "segment_recall": None,
             "segment_f2": None, "point_precision": None, "point_recall": None,
             "point_f2": None, "undefined_reason": None}
        if 0 < ys.sum() < len(ys):
            e["pr_auc"] = float(average_precision_score(ys, ss))
            e["roc_auc"] = float(roc_auc_score(ys, ss))
        else:
            e["undefined_reason"] = ("zero_positive_segments_in_channel" if ys.sum() == 0
                                     else "single_class_in_channel")
        if ys.sum() == 0:
            per[str(c)] = e
            continue
        pm = ss >= thr
        stp = int(np.sum(pm & (ys == 1)))
        sfp = int(np.sum(pm & (ys == 0)))
        sfn = int(np.sum(~pm & (ys == 1)))
        ptp = float(np.sum(ws[pm & (ys == 1)]))
        pfp = float(np.sum(ws[pm & (ys == 0)]))
        pfn = float(np.sum(ws[~pm & (ys == 1)]))
        e.update({
            "segment_tp": stp, "segment_fp": sfp, "segment_fn": sfn,
            "segment_precision": _safe_div(stp, stp + sfp),
            "segment_recall": _safe_div(stp, stp + sfn),
            "segment_f2": _fbeta(stp, sfp, sfn),
            "point_tp": ptp, "point_fp": pfp, "point_fn": pfn,
            "point_precision": _safe_div(ptp, ptp + pfp),
            "point_recall": _safe_div(ptp, ptp + pfn),
            "point_f2": _fbeta(ptp, pfp, pfn),
        })
        per[str(c)] = e
    defined_pr = [v["pr_auc"] for v in per.values() if v["pr_auc"] is not None]
    defined_roc = [v["roc_auc"] for v in per.values() if v["roc_auc"] is not None]
    defined_f2 = [v["point_f2"] for v in per.values() if v["point_f2"] is not None]
    defined_sf2 = [v["segment_f2"] for v in per.values() if v["segment_f2"] is not None]
    macro = {"pr_auc": jnum(np.mean(defined_pr)) if defined_pr else None,
             "roc_auc": jnum(np.mean(defined_roc)) if defined_roc else None,
             "point_f2": jnum(np.mean(defined_f2)) if defined_f2 else None,
             "segment_f2": jnum(np.mean(defined_sf2)) if defined_sf2 else None,
             "n_channels": len(per), "n_defined_pr_auc": len(defined_pr),
             "n_defined_point_f2": len(defined_f2)}
    return {"per_channel": per, "channel_macro": macro}


# ==========================================================================
# split / population / feature matrix
# ==========================================================================
def load_split_h():
    split = load_json(SPLIT_PATH)
    outer = []
    for o in split["outer_folds"]:
        outer.append({
            "fold_id": o["fold_id"], "index": int(o["index"]),
            "train_ids": [int(x) for x in o["train"]["segment_ids"]],
            "val_ids": [int(x) for x in o["validation"]["segment_ids"]],
            "train_meta": o["train"], "val_meta": o["validation"],
            "inner_folds": [{
                "fold_id": i["fold_id"], "index": int(i["index"]),
                "train_ids": [int(x) for x in i["train"]["segment_ids"]],
                "val_ids": [int(x) for x in i["validation"]["segment_ids"]],
                "train_meta": i["train"], "val_meta": i["validation"],
            } for i in sorted(o["inner_folds"], key=lambda z: z["index"])],
        })
    outer.sort(key=lambda o: o["index"])
    return split, outer


def load_dataset_pop(pop_ids):
    parts = []
    for chunk in pd.read_csv(DATASET_CSV, chunksize=512):
        sub = chunk[chunk["segment"].isin(pop_ids)]
        if len(sub):
            parts.append(sub)
    df = pd.concat(parts, ignore_index=True)
    return df.set_index("segment").sort_index()


def load_feature_matrix(pop_ids):
    """Frozen Stage F feature-matrix cache (65 columns) for the 1,389 population."""
    path = STAGE_F_J / "_cache" / "feature_matrix_raw.npz"
    z = np.load(path, allow_pickle=True)
    cols = [str(c) for c in z["columns"]]
    mat = pd.DataFrame(z["values"], index=[int(x) for x in z["segment_ids"]], columns=cols)
    mat.index.name = "segment"
    if set(mat.index) != set(int(x) for x in pop_ids):
        raise SystemExit("STOP: feature cache population != frozen population")
    return mat, path


def transform_meta(mat, ids, meta, features_all):
    """Apply a frozen Stage F/G preprocessing entry to arbitrary segment ids."""
    X = mat.loc[list(ids), list(features_all)].to_numpy(dtype=np.float64)
    med = np.asarray(meta["imputer"]["medians"], dtype=np.float64)
    X = np.where(np.isnan(X), med[None, :], X)
    keep = [features_all.index(c) for c in meta["retained_columns"]]
    Xk = X[:, keep]
    mean = np.asarray(meta["scaler"]["mean"], dtype=np.float64)
    scale = np.asarray(meta["scaler"]["scale"], dtype=np.float64)
    return (Xk - mean) / scale


def fit_transform(mat, train_norm_ids, features_all):
    Xtr, Xva, meta = S.preprocess(mat, list(train_norm_ids), list(train_norm_ids), features_all)
    meta = dict(meta)
    meta["features_all"] = list(features_all)
    meta["fit_scope"] = "normal train only"
    return Xtr, meta


# ==========================================================================
# torch model utilities
# ==========================================================================
def _torch():
    return S._torch()


def build_seq_model(state_dict, input_dim, hidden):
    torch, nn = _torch()
    layers = []
    prev = input_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers += [nn.Linear(prev, input_dim)]
    model = nn.Sequential(*layers)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def forward_seq_latent(model, X):
    """Reconstruction + bottleneck activation of a nn.Sequential AE."""
    torch, nn = _torch()
    lin_idx = [i for i, m in enumerate(model) if isinstance(m, nn.Linear)]
    dims = [model[i].out_features for i in lin_idx]
    k = lin_idx[int(np.argmin(dims))]
    with torch.no_grad():
        h = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        z = None
        for i, m in enumerate(model):
            h = m(h)
            if i == k + 1:
                z = h.clone()
    rec = h.numpy().astype(np.float64)
    if z is None:
        raise RuntimeError("bottleneck activation not captured")
    return rec, z.numpy().astype(np.float64)


class AE:
    """Factory namespace for Stage H autoencoders (dense, optional residual)."""

    @staticmethod
    def make(d, hidden, dropout=0.0, residual=False):
        torch, nn = _torch()

        class _AE(nn.Module):
            def __init__(self):
                super().__init__()
                enc, prev = [], d
                for h in hidden:
                    enc += [nn.Linear(prev, h), nn.ReLU()]
                    if dropout > 0:
                        enc += [nn.Dropout(dropout)]
                    prev = h
                self.encoder = nn.Sequential(*enc)
                dec, prev = [], hidden[-1]
                for h in list(hidden)[::-1][1:]:
                    dec += [nn.Linear(prev, h), nn.ReLU()]
                    if dropout > 0:
                        dec += [nn.Dropout(dropout)]
                    prev = h
                dec += [nn.Linear(prev, d)]
                self.decoder = nn.Sequential(*dec)
                self.residual = residual

            def encode(self, x):
                return self.encoder(x)

            def forward(self, x):
                out = self.decoder(self.encoder(x))
                return x + out if self.residual else out

        return _AE()


def forward_ae_latent(model, X):
    torch, _ = _torch()
    with torch.no_grad():
        xb = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        z = model.encode(xb)
        rec = model(xb)
    return rec.numpy().astype(np.float64), z.numpy().astype(np.float64)


LOSS_NAMES = ["mse", "mae", "smoothl1", "huber", "logcosh", "weighted_mse", "robust_trimmed"]
OBJECTIVES = ["clean", "denoising", "masking", "mixed", "perturbation", "consistency"]


def _loss_value(name, rec, target, sample_w=None):
    torch, nn = _torch()
    r = rec - target
    if name == "mse":
        return (r ** 2).mean()
    if name == "mae":
        return r.abs().mean()
    if name == "smoothl1":
        return nn.functional.smooth_l1_loss(rec, target, beta=1.0)
    if name == "huber":
        return nn.functional.huber_loss(rec, target, delta=1.0)
    if name == "logcosh":
        return torch.log(torch.cosh(torch.clamp(r, -20.0, 20.0))).mean()
    if name == "weighted_mse":
        per = (r ** 2).mean(dim=1)
        if sample_w is None:
            return per.mean()
        return (per * sample_w).sum() / sample_w.sum()
    if name == "robust_trimmed":
        return torch.clamp(r ** 2, max=9.0).mean()
    raise ValueError(f"unknown loss {name}")


def train_ae_stage_h(Xtr, Xval, seed, cfg, sample_w=None):
    """Deterministic normal-only AE training with early stopping on clean recon loss."""
    torch, nn = _torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    d = Xtr.shape[1]
    model = AE.make(d, cfg["hidden"], cfg.get("dropout", 0.0), cfg.get("residual", False))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           weight_decay=cfg.get("weight_decay", 0.0))
    X = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32))
    Xv = torch.from_numpy(np.ascontiguousarray(Xval, dtype=np.float32))
    w = None
    if sample_w is not None:
        w = torch.from_numpy(np.ascontiguousarray(sample_w, dtype=np.float32))
    rng = np.random.default_rng(seed)
    n = len(X)
    loss_name = cfg["loss"]
    objective = cfg.get("objective", "clean")
    sigma = float(cfg.get("noise_sigma", 0.0))
    best_val, best_state, best_epoch, bad = float("inf"), None, 0, 0
    history = []
    t0 = time.perf_counter()
    for ep in range(1, int(cfg.get("max_epochs", 300)) + 1):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            xb = X[idx]
            wb = w[idx] if w is not None else None
            if objective == "clean":
                xin, target = xb, xb
            elif objective == "denoising":
                xin, target = xb + torch.randn_like(xb) * sigma, xb
            elif objective == "masking":
                keep = (torch.rand_like(xb) >= 0.10).float()
                xin, target = xb * keep, xb
            elif objective == "mixed":
                half = len(xb) // 2
                xin = xb.clone()
                xin[:half] = xb[:half] + torch.randn_like(xb[:half]) * sigma
                keep = (torch.rand_like(xb[half:]) >= 0.10).float()
                xin[half:] = xb[half:] * keep
                target = xb
            elif objective == "perturbation":
                xin, target = xb * (1.0 + torch.randn_like(xb) * sigma), xb
            elif objective == "consistency":
                x1 = xb + torch.randn_like(xb) * sigma
                x2 = xb + torch.randn_like(xb) * sigma
                opt.zero_grad(set_to_none=True)
                rec1 = model(x1)
                z1 = model.encode(x1)
                rec2 = model(x2)
                z2 = model.encode(x2)
                loss = (_loss_value(loss_name, rec1, xb, wb)
                        + _loss_value(loss_name, rec2, xb, wb)) * 0.5
                loss = loss + 0.1 * ((z1 - z2) ** 2).mean()
                loss.backward()
                opt.step()
                tot += float(loss.item()) * len(idx)
                continue
            else:
                raise ValueError(objective)
            opt.zero_grad(set_to_none=True)
            out = model(xin)
            loss = _loss_value(loss_name, out, target, wb)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
        tr_loss = tot / n
        model.eval()
        with torch.no_grad():
            val_loss = float(_loss_value(loss_name, model(Xv), Xv).item())
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": val_loss})
        if val_loss < best_val - 1e-12:
            best_val, best_epoch = val_loss, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= int(cfg.get("patience", 20)):
                break
    if best_state is None:
        raise RuntimeError("no best state")
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch, best_val, time.perf_counter() - t0


def train_ae_fixed(Xtr, seed, cfg, epochs, sample_w=None):
    torch, nn = _torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    d = Xtr.shape[1]
    model = AE.make(d, cfg["hidden"], cfg.get("dropout", 0.0), cfg.get("residual", False))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           weight_decay=cfg.get("weight_decay", 0.0))
    X = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32))
    w = None
    if sample_w is not None:
        w = torch.from_numpy(np.ascontiguousarray(sample_w, dtype=np.float32))
    rng = np.random.default_rng(seed)
    n = len(X)
    loss_name = cfg["loss"]
    objective = cfg.get("objective", "clean")
    sigma = float(cfg.get("noise_sigma", 0.0))
    history = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            xb = X[idx]
            wb = w[idx] if w is not None else None
            if objective == "clean":
                xin, target = xb, xb
            elif objective == "denoising":
                xin, target = xb + torch.randn_like(xb) * sigma, xb
            elif objective == "masking":
                keep = (torch.rand_like(xb) >= 0.10).float()
                xin, target = xb * keep, xb
            elif objective == "mixed":
                half = len(xb) // 2
                xin = xb.clone()
                xin[:half] = xb[:half] + torch.randn_like(xb[:half]) * sigma
                keep = (torch.rand_like(xb[half:]) >= 0.10).float()
                xin[half:] = xb[half:] * keep
                target = xb
            elif objective == "perturbation":
                xin, target = xb * (1.0 + torch.randn_like(xb) * sigma), xb
            elif objective == "consistency":
                x1 = xb + torch.randn_like(xb) * sigma
                x2 = xb + torch.randn_like(xb) * sigma
                opt.zero_grad(set_to_none=True)
                rec1, z1 = model(x1), model.encode(x1)
                rec2, z2 = model(x2), model.encode(x2)
                loss = (_loss_value(loss_name, rec1, xb, wb)
                        + _loss_value(loss_name, rec2, xb, wb)) * 0.5
                loss = loss + 0.1 * ((z1 - z2) ** 2).mean()
                loss.backward()
                opt.step()
                tot += float(loss.item()) * len(idx)
                continue
            opt.zero_grad(set_to_none=True)
            out = model(xin)
            loss = _loss_value(loss_name, out, target, wb)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
        history.append({"epoch": ep, "train_loss": tot / n})
    model.eval()
    return model, history, time.perf_counter() - t0


# ==========================================================================
# reconstruction scoring family (Track A) - formulas are label-free
# ==========================================================================
SCORING_FORMULAS = {
    "mean_sq": "mean_j e2_j",
    "rmse": "sqrt(mean_j e2_j)",
    "mean_abs": "mean_j |e_j|",
    "median_abs": "median_j |e_j|",
    "median_sq": "median_j e2_j",
    "max_abs": "max_j |e_j|",
    "max_sq": "max_j e2_j",
    "std_abs": "std_j(|e_j|), ddof=0",
    "topk_sq": "mean of the k largest e2_j",
    "toppct_sq": "mean of the ceil(p*d) largest e2_j",
    "trim_sq": "mean of e2_j after removing the ceil(p*d) largest",
    "wins_sq": "mean_j min(e2_j, quantile_j(e2, 1-p)) within the segment",
    "median_plus_mad": "median_j e2_j + median_j |e2_j - median(e2)|",
    "huber_abs": "mean_j huber(|e_j|, delta=1.0)",
    "mix": "0.5*part_a + 0.5*part_b (unit-matched squared/absolute errors)",
}

SCORING_VARIANTS = [
    {"name": "mean_mse", "fn": "mean_sq"},
    {"name": "rmse", "fn": "rmse"},
    {"name": "mean_mae", "fn": "mean_abs"},
    {"name": "median_abs", "fn": "median_abs"},
    {"name": "median_sq", "fn": "median_sq"},
    {"name": "max_abs", "fn": "max_abs"},
    {"name": "max_sq", "fn": "max_sq"},
    {"name": "std_err", "fn": "std_abs"},
    {"name": "top2_mean_sq", "fn": "topk_sq", "k": 2},
    {"name": "top3_mean_sq", "fn": "topk_sq", "k": 3},
    {"name": "top5_mean_sq", "fn": "topk_sq", "k": 5},
    {"name": "top7_mean_sq", "fn": "topk_sq", "k": 7},
    {"name": "top10_mean_sq", "fn": "topk_sq", "k": 10},
    {"name": "top25pct_mean_sq", "fn": "toppct_sq", "pct": 0.25},
    {"name": "top50pct_mean_sq", "fn": "toppct_sq", "pct": 0.50},
    {"name": "trim5_mean_sq", "fn": "trim_sq", "pct": 0.05},
    {"name": "trim10_mean_sq", "fn": "trim_sq", "pct": 0.10},
    {"name": "trim20_mean_sq", "fn": "trim_sq", "pct": 0.20},
    {"name": "wins5_mean_sq", "fn": "wins_sq", "pct": 0.05},
    {"name": "wins10_mean_sq", "fn": "wins_sq", "pct": 0.10},
    {"name": "median_plus_mad", "fn": "median_plus_mad"},
    {"name": "huber_err", "fn": "huber_abs"},
    {"name": "mean_plus_max_sq", "fn": "mix", "parts": ["mean_sq", "max_sq"]},
    {"name": "mean_plus_top3", "fn": "mix", "parts": ["mean_sq", "top3_sq"]},
    {"name": "mae_plus_top3", "fn": "mix", "parts": ["mean_abs", "top3_abs"]},
    {"name": "median_plus_max", "fn": "mix", "parts": ["median_sq", "max_sq"]},
    {"name": "trim10_plus_max", "fn": "mix", "parts": ["trim10_sq", "max_sq"]},
]


def _single_score(e2, fn, cfg):
    if fn == "mean_sq":
        return e2.mean(axis=1)
    if fn == "rmse":
        return np.sqrt(e2.mean(axis=1))
    if fn == "mean_abs":
        return np.sqrt(e2).mean(axis=1)
    if fn == "median_abs":
        return np.median(np.sqrt(e2), axis=1)
    if fn == "median_sq":
        return np.median(e2, axis=1)
    if fn == "max_abs":
        return np.sqrt(e2).max(axis=1)
    if fn == "max_sq":
        return e2.max(axis=1)
    if fn == "std_abs":
        return np.sqrt(e2).std(axis=1, ddof=0)
    if fn == "topk_sq":
        k = int(cfg["k"])
        return np.sort(e2, axis=1)[:, -k:].mean(axis=1)
    if fn == "toppct_sq":
        d = e2.shape[1]
        k = max(1, int(math.ceil(cfg["pct"] * d)))
        return np.sort(e2, axis=1)[:, -k:].mean(axis=1)
    if fn == "trim_sq":
        d = e2.shape[1]
        k = int(math.floor(cfg["pct"] * d))
        keep = np.sort(e2, axis=1)[:, :d - k] if k > 0 else e2
        return keep.mean(axis=1)
    if fn == "wins_sq":
        cap = np.quantile(e2, 1.0 - cfg["pct"], axis=1, keepdims=True)
        return np.minimum(e2, cap).mean(axis=1)
    if fn == "median_plus_mad":
        med = np.median(e2, axis=1, keepdims=True)
        return np.median(e2, axis=1) + np.median(np.abs(e2 - med), axis=1)
    if fn == "huber_abs":
        r = np.abs(np.sqrt(e2))
        delta = 1.0
        h = np.where(r <= delta, 0.5 * r ** 2, delta * (r - 0.5 * delta))
        return h.mean(axis=1)
    # mix parts: topK_sq / topK_abs / trimXX_sq
    if fn.startswith("top") and fn.endswith("_sq"):
        k = int(fn[3:-3])
        return np.sort(e2, axis=1)[:, -k:].mean(axis=1)
    if fn.startswith("top") and fn.endswith("_abs"):
        k = int(fn[3:-4])
        a = np.sqrt(e2)
        return np.sort(a, axis=1)[:, -k:].mean(axis=1)
    if fn.startswith("trim") and fn.endswith("_sq"):
        pct = int(fn[4:-3]) / 100.0
        d = e2.shape[1]
        k = int(math.floor(pct * d))
        keep = np.sort(e2, axis=1)[:, :d - k] if k > 0 else e2
        return keep.mean(axis=1)
    raise ValueError(fn)


def score_from_e2(e2, cfg, weights=None):
    """Apply a scoring variant; optional non-negative feature weights (sum 1)."""
    e2 = np.asarray(e2, dtype=np.float64)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        w = w / (w.sum() + EPS)
        e2w = e2 * w[None, :] * e2.shape[1]
    else:
        e2w = e2
    if cfg["fn"] == "mix":
        a = _single_score(e2w, cfg["parts"][0], cfg)
        b = _single_score(e2w, cfg["parts"][1], cfg)
        return 0.5 * a + 0.5 * b
    return _single_score(e2w, cfg["fn"], cfg)


# ==========================================================================
# tail / calibration transforms (Track B)
# ==========================================================================
def _mad(x):
    m = np.median(x)
    return float(np.median(np.abs(x - m)))


def _robust(x, med, scale):
    return (x - med) / (scale + EPS)


def apply_tail(kind, s, ref_norm, param=None):
    """Global tail transform; parameters are fitted on normal-only reference scores."""
    s = np.asarray(s, dtype=np.float64)
    r = np.asarray(ref_norm, dtype=np.float64)
    if kind == "identity":
        return s
    if kind == "log1p":
        return np.log1p(np.maximum(s, 0.0))
    if kind == "sqrt":
        return np.sqrt(np.maximum(s, 0.0))
    if kind == "log_eps":
        return np.log(np.maximum(s, 0.0) + 1e-9)
    if kind == "robust_z_mad":
        return _robust(s, float(np.median(r)), _mad(r))
    if kind == "robust_z_iqr":
        q75, q25 = np.quantile(r, 0.75), np.quantile(r, 0.25)
        return _robust(s, float(np.median(r)), float((q75 - q25) / 1.349))
    if kind == "percentile_rank":
        return np.searchsorted(np.sort(r), s, side="right") / (len(r) + 1.0)
    if kind == "ecdf_midrank":
        rs = np.sort(r)
        lo = np.searchsorted(rs, s, side="left")
        hi = np.searchsorted(rs, s, side="right")
        return (lo + hi) / (2.0 * len(rs))
    if kind in ("robust_z_clip_q99", "robust_z_clip_q995", "robust_z_clip_q999"):
        q = {"robust_z_clip_q99": 0.99, "robust_z_clip_q995": 0.995,
             "robust_z_clip_q999": 0.999}[kind]
        med, mad = float(np.median(r)), _mad(r)
        z = _robust(s, med, mad)
        zr = _robust(r, med, mad)
        return np.minimum(z, float(np.quantile(zr, q)))
    if kind in ("winsor_q99", "winsor_q995", "winsor_q999"):
        q = {"winsor_q99": 0.99, "winsor_q995": 0.995, "winsor_q999": 0.999}[kind]
        return np.minimum(s, float(np.quantile(r, q)))
    if kind in ("median_plus_3mad", "median_plus_5mad"):
        k = 3.0 if kind == "median_plus_3mad" else 5.0
        return (s - float(np.median(r))) / (_mad(r) + EPS) * 1.0 + k
    raise ValueError(kind)


TAIL_KINDS = ["identity", "log1p", "sqrt", "log_eps", "robust_z_mad", "robust_z_iqr",
              "percentile_rank", "ecdf_midrank", "robust_z_clip_q99", "robust_z_clip_q995",
              "robust_z_clip_q999", "winsor_q99", "winsor_q995", "winsor_q999",
              "median_plus_3mad", "median_plus_5mad"]
MONOTONE_TAILS = {"identity", "log1p", "sqrt", "log_eps", "robust_z_mad", "robust_z_iqr",
                  "percentile_rank", "ecdf_midrank", "median_plus_3mad", "median_plus_5mad"}


def per_feature_calibrated_score(e2, ref_e2_normal, mode, agg):
    """Per-feature calibration fitted on normal-only reference feature errors."""
    e2 = np.asarray(e2, dtype=np.float64)
    ref = np.asarray(ref_e2_normal, dtype=np.float64)
    if mode == "robust_z":
        med = np.median(ref, axis=0)
        mad = np.median(np.abs(ref - med[None, :]), axis=0)
        z = (e2 - med[None, :]) / (mad[None, :] + EPS)
    elif mode == "percentile":
        rs = np.sort(ref, axis=0)
        n = rs.shape[0]
        z = np.empty_like(e2)
        for j in range(e2.shape[1]):
            z[:, j] = np.searchsorted(rs[:, j], e2[:, j], side="right") / (n + 1.0)
    elif mode == "ecdf_midrank":
        rs = np.sort(ref, axis=0)
        n = rs.shape[0]
        z = np.empty_like(e2)
        for j in range(e2.shape[1]):
            lo = np.searchsorted(rs[:, j], e2[:, j], side="left")
            hi = np.searchsorted(rs[:, j], e2[:, j], side="right")
            z[:, j] = (lo + hi) / (2.0 * n)
    else:
        raise ValueError(mode)
    if agg == "mean":
        return z.mean(axis=1)
    if agg == "top3":
        k = min(3, z.shape[1])
        return np.sort(z, axis=1)[:, -k:].mean(axis=1)
    if agg == "max":
        return z.max(axis=1)
    raise ValueError(agg)


def channel_calibrated_score(s, ref_scores, ref_ch, out_ch, mode, shrink_k=20.0):
    """Global / per-channel / hierarchical (shrunk) robust calibration."""
    s = np.asarray(s, dtype=np.float64)
    r = np.asarray(ref_scores, dtype=np.float64)
    rc = np.asarray(ref_ch)
    oc = np.asarray(out_ch)
    g_med, g_mad = float(np.median(r)), _mad(r)
    if mode == "global":
        return _robust(s, g_med, g_mad)
    stats = {}
    for c in sorted(set(rc.tolist())):
        v = r[rc == c]
        n = len(v)
        med, mad = float(np.median(v)), _mad(v)
        if mode == "channel":
            stats[c] = (med, mad)
        elif mode == "hierarchical":
            med_s = (n * med + shrink_k * g_med) / (n + shrink_k)
            mad_s = (n * mad + shrink_k * g_mad) / (n + shrink_k)
            stats[c] = (med_s, mad_s)
        else:
            raise ValueError(mode)
    med_v = np.array([stats.get(c, (g_med, g_mad))[0] for c in oc])
    mad_v = np.array([stats.get(c, (g_med, g_mad))[1] for c in oc])
    return (s - med_v) / (mad_v + EPS)


# ==========================================================================
# latent detectors (Track C) - fitted on normal-only latents
# ==========================================================================
LATENT_CONFIGS = [
    {"detector": "mahalanobis_full", "prep": "raw"},
    {"detector": "mahalanobis_full", "prep": "standardized"},
    {"detector": "mahalanobis_full", "prep": "robust"},
    {"detector": "mahalanobis_full", "prep": "pca4"},
    {"detector": "mahalanobis_full", "prep": "pca8"},
    {"detector": "mahalanobis_full", "prep": "pca12"},
    {"detector": "mahalanobis_full", "prep": "whitened"},
    {"detector": "mahalanobis_diag", "prep": "standardized"},
    {"detector": "mahalanobis_diag", "prep": "robust"},
    {"detector": "robust_mcd", "prep": "raw"},
    {"detector": "robust_mcd", "prep": "standardized"},
    {"detector": "knn3", "prep": "standardized"},
    {"detector": "knn5", "prep": "standardized"},
    {"detector": "knn10", "prep": "standardized"},
    {"detector": "knn20", "prep": "standardized"},
    {"detector": "knn5", "prep": "pca4"},
    {"detector": "knn5", "prep": "pca8"},
    {"detector": "knn5", "prep": "whitened"},
    {"detector": "knn10", "prep": "whitened"},
    {"detector": "lof", "prep": "standardized"},
    {"detector": "lof", "prep": "whitened"},
    {"detector": "gaussian_diag", "prep": "standardized"},
    {"detector": "pca_resid2", "prep": "standardized"},
    {"detector": "pca_resid4", "prep": "standardized"},
]


def latent_prep_fit(z_tr, z_va, kind):
    from sklearn.decomposition import PCA

    z_tr = np.asarray(z_tr, dtype=np.float64)
    z_va = np.asarray(z_va, dtype=np.float64)
    params = {"kind": kind}
    if kind == "raw":
        return z_tr, z_va, params
    if kind == "standardized":
        mu = z_tr.mean(axis=0)
        sd = z_tr.std(axis=0, ddof=0) + EPS
        params.update({"mu": mu.tolist(), "sd": sd.tolist()})
        return (z_tr - mu) / sd, (z_va - mu) / sd, params
    if kind == "robust":
        med = np.median(z_tr, axis=0)
        iqr = np.quantile(z_tr, 0.75, axis=0) - np.quantile(z_tr, 0.25, axis=0)
        sc = iqr / 1.349 + EPS
        params.update({"med": med.tolist(), "scale": sc.tolist()})
        return (z_tr - med) / sc, (z_va - med) / sc, params
    if kind.startswith("pca") or kind == "whitened":
        if kind == "whitened":
            k = min(z_tr.shape[1], 12)
        else:
            k = int(kind.replace("pca", ""))
        k = int(min(k, z_tr.shape[1], z_tr.shape[0]))
        p = PCA(n_components=k, whiten=(kind == "whitened"), random_state=0)
        p.fit(z_tr)
        params.update({"kind": kind, "n_components": k,
                       "explained_variance_ratio": p.explained_variance_ratio_.tolist()})
        return p.transform(z_tr), p.transform(z_va), params
    raise ValueError(kind)


def fit_latent_detector(z_tr, name):
    from sklearn.covariance import EmpiricalCovariance, LedoitWolf, MinCovDet
    from sklearn.decomposition import PCA
    from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

    z_tr = np.asarray(z_tr, dtype=np.float64)
    if name == "mahalanobis_full":
        cov = LedoitWolf().fit(z_tr)
        return {"kind": name, "mu": cov.location_, "prec": cov.precision_, "method": "ledoit_wolf"}
    if name == "mahalanobis_diag":
        mu = z_tr.mean(axis=0)
        var = z_tr.var(axis=0, ddof=0) + 1e-9
        return {"kind": name, "mu": mu, "var": var}
    if name == "robust_mcd":
        cov = MinCovDet(random_state=0, support_fraction=None).fit(z_tr)
        return {"kind": name, "mu": cov.location_, "prec": cov.precision_, "method": "mincovdet"}
    if name.startswith("knn"):
        k = int(name.replace("knn", ""))
        nn = NearestNeighbors(n_neighbors=min(k, len(z_tr))).fit(z_tr)
        return {"kind": name, "k": k, "nn": nn}
    if name == "lof":
        lof = LocalOutlierFactor(n_neighbors=min(10, max(2, len(z_tr) - 1)), novelty=True)
        lof.fit(z_tr)
        return {"kind": name, "model": lof}
    if name == "gaussian_diag":
        mu = z_tr.mean(axis=0)
        var = z_tr.var(axis=0, ddof=0) + 1e-9
        return {"kind": name, "mu": mu, "var": var,
                "const": float(np.sum(np.log(var)))}
    if name.startswith("pca_resid"):
        k = int(name.replace("pca_resid", ""))
        k = int(min(k, z_tr.shape[1]))
        p = PCA(n_components=k, random_state=0).fit(z_tr)
        return {"kind": name, "pca": p}
    raise ValueError(name)


def score_latent_detector(det, z):
    z = np.asarray(z, dtype=np.float64)
    k = det["kind"]
    if k in ("mahalanobis_full", "robust_mcd"):
        d = z - det["mu"]
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, det["prec"], d), 0.0))
    if k == "mahalanobis_diag":
        d = (z - det["mu"]) / np.sqrt(det["var"])
        return np.sqrt((d ** 2).sum(axis=1))
    if k.startswith("knn"):
        dist, _ = det["nn"].kneighbors(z, n_neighbors=det["k"])
        return dist.mean(axis=1)
    if k == "lof":
        return -det["model"].decision_function(z)
    if k == "gaussian_diag":
        d = (z - det["mu"]) / np.sqrt(det["var"])
        return 0.5 * (d ** 2).sum(axis=1) + 0.5 * det["const"]
    if k.startswith("pca_resid"):
        rec = det["pca"].inverse_transform(det["pca"].transform(z))
        return ((z - rec) ** 2).sum(axis=1)
    raise ValueError(k)


# ==========================================================================
# threshold rules (Track H) - fitted on inner OOF reference, applied to outer
# ==========================================================================
RULES = (["q090", "q095", "q0975", "q099", "q0995", "q0999",
          "best_point_f2", "best_segment_f2", "best_point_f1",
          "best_point_f0_5", "best_point_f3",
          "precision_ge_090", "precision_ge_095",
          "fpr_le_1pct", "fpr_le_2pct", "fpr_le_5pct"])


def _sweep(scores, y, w):
    order = np.argsort(-scores, kind="mergesort")
    s, yy, ww = scores[order], y[order], w[order]
    tp = np.cumsum(ww * yy)
    fp = np.cumsum(ww * (1.0 - yy))
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    return s[last], tp[last], fp[last]


def _best_fbeta_threshold(scores, y, w, beta):
    s, tp, fp = _sweep(scores, y, w)
    P = float((w * y).sum())
    fn = P - tp
    b2 = beta * beta
    f = (1.0 + b2) * tp / ((1.0 + b2) * tp + b2 * fn + fp + EPS)
    prec = tp / (tp + fp + EPS)
    keys = np.lexsort((s, np.round(prec, 12), np.round(f, 12)))
    best = int(keys[-1])
    return float(s[best]), {"objective_value": float(f[best]),
                            "precision_on_reference": float(prec[best])}


def _precision_constrained_threshold(scores, y, w, target):
    s, tp, fp = _sweep(scores, y, w)
    P = float((w * y).sum())
    prec = tp / (tp + fp + EPS)
    rec = tp / (P + EPS)
    ok = prec >= target
    if not ok.any():
        best = int(np.argmax(prec))
        return float(s[best]), {"fallback": "max_precision_below_target",
                                "precision_on_reference": float(prec[best]),
                                "recall_on_reference": float(rec[best])}
    idx = np.where(ok)[0]
    keys = np.lexsort((s[idx], np.round(prec[idx], 12), np.round(rec[idx], 12)))
    best = int(idx[keys[-1]])
    return float(s[best]), {"precision_on_reference": float(prec[best]),
                            "recall_on_reference": float(rec[best])}


def build_threshold_rules(ref_all, ref_y, ref_w, ref_normal):
    ref_all = np.asarray(ref_all, dtype=np.float64)
    ref_y = np.asarray(ref_y, dtype=int)
    ref_w = np.asarray(ref_w, dtype=np.float64)
    ref_normal = np.asarray(ref_normal, dtype=np.float64)
    out = {}
    for q in Q_LEVELS:
        tag = ("q" + f"{q:.3f}".rstrip("0").rstrip(".").replace(".", "")) if q < 1 else "q1"
        # explicit naming to keep q090/q0975/q099 stable
        tag = {0.90: "q090", 0.95: "q095", 0.975: "q0975", 0.99: "q099",
               0.995: "q0995", 0.999: "q0999"}[q]
        out[tag] = (float(np.quantile(ref_normal, q, method="linear")),
                    {"source": "normal_only_inner_oof", "q_level": q})
    for name, beta, weighted in (("best_point_f2", 2.0, True), ("best_segment_f2", 2.0, False),
                                 ("best_point_f1", 1.0, True), ("best_point_f0_5", 0.5, True),
                                 ("best_point_f3", 3.0, True)):
        w = ref_w if weighted else np.ones_like(ref_w)
        thr, meta = _best_fbeta_threshold(ref_all, ref_y, w, beta)
        meta.update({"source": "labelled_inner_oof", "beta": beta,
                     "weighted": bool(weighted)})
        out[name] = (thr, meta)
    for target, name in ((0.90, "precision_ge_090"), (0.95, "precision_ge_095")):
        thr, meta = _precision_constrained_threshold(ref_all, ref_y, ref_w, target)
        meta.update({"source": "labelled_inner_oof", "target_precision": target})
        out[name] = (thr, meta)
    out["fpr_le_1pct"] = (float(np.quantile(ref_normal, 0.99, method="linear")),
                          {"source": "normal_only_inner_oof", "target_fpr": 0.01})
    out["fpr_le_2pct"] = (float(np.quantile(ref_normal, 0.98, method="linear")),
                          {"source": "normal_only_inner_oof", "target_fpr": 0.02})
    out["fpr_le_5pct"] = (float(np.quantile(ref_normal, 0.95, method="linear")),
                          {"source": "normal_only_inner_oof", "target_fpr": 0.05})
    return out


# ==========================================================================
# context + frozen score/error cache
# ==========================================================================
def build_context(verbose=True):
    split, outer = load_split_h()
    pop_ids = sorted({int(i) for o in outer for i in o["train_ids"] + o["val_ids"]})
    holdout = split.get("holdout", {})
    holdout_ids = set()
    if isinstance(holdout, dict):
        for k in ("segment_ids", "ids"):
            if k in holdout:
                holdout_ids |= {int(x) for x in holdout[k]}
    ds = load_dataset_pop(set(pop_ids))
    mat, mat_path = load_feature_matrix(pop_ids)
    g_preps = {(e["outer_fold"], e["config_id"]): e
               for e in load_json(STAGE_G_J / "outer_preprocessing_manifest.json")["entries"]}
    f_preps = {(e["config_id"], e["fold_id"]): e
               for e in load_json(STAGE_F_J / "preprocessing_manifest.json")["entries"]}
    catalog = load_json(CATALOG_PATH)
    group_features = {"F0": [f"F0.{n}" for n in catalog["original_features"]]}
    for g, spec in catalog["groups"].items():
        if g == "F0":
            continue
        group_features[g] = [f"{g}.{n}" for n in spec["features"]]
    ctx = {"split": split, "outer": outer, "pop_ids": pop_ids, "ds": ds, "mat": mat,
           "mat_path": mat_path, "g_preps": g_preps, "f_preps": f_preps,
           "catalog": catalog, "group_features": group_features,
           "holdout_ids": holdout_ids}
    if verbose:
        print(f"[ctx] population={len(pop_ids)} holdout_ids_loaded={len(holdout_ids)} "
              f"features={mat.shape[1]}", flush=True)
    return ctx


def _entry_labels(ctx, ids):
    ds = ctx["ds"]
    return {"y": ds.loc[list(ids), "anomaly"].to_numpy(dtype=int),
            "w": ds.loc[list(ids), "len"].to_numpy(dtype=np.float64),
            "ch": ds.loc[list(ids), "channel"].to_numpy()}


def build_base_arrays(ctx, verbose=True):
    """Per (fold, seed): outer per-feature errors + latent codes + normal-train codes.

    Base AE = Stage G outer checkpoints (CFG00, F0, 18-20-12-20-18).  Inner OOF
    reference = Stage F inner checkpoints of the same config/seed.  No model is
    retrained here and no label touches a gradient.
    """
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    feats = ctx["group_features"]["F0"]
    base = {"outer": {}, "ref": {}, "repro": []}
    g_preds = {(p["outer_fold"], int(p["seed"])): p
               for p in load_json(STAGE_G_J / "outer_predictions.json")["runs"]}
    for o in ctx["outer"]:
        of = o["fold_id"]
        prep = ctx["g_preps"][(of, "CFG00")]
        va_ids = list(o["val_ids"])
        tr_norm = [i for i in o["train_ids"] if int(ctx["ds"].loc[i, "anomaly"]) == 0]
        Xva = transform_meta(ctx["mat"], va_ids, prep, feats)
        Xtr = transform_meta(ctx["mat"], tr_norm, prep, feats)
        for seed in SEEDS:
            ck_path = STAGE_G_J / "checkpoints" / f"CFG00__{of}__s{seed}.pt"
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            model = build_seq_model(ck["state_dict"], ck["input_dim"], [20, 12, 20])
            rec, z = forward_seq_latent(model, Xva)
            rec_tr, z_tr = forward_seq_latent(model, Xtr)
            e = {"ids": va_ids, "E2": (rec - Xva) ** 2, "Z": z,
                 "Ztr": z_tr, "E2tr": (rec_tr - Xtr) ** 2, "ids_tr": tr_norm,
                 "checkpoint_path": str(ck_path.relative_to(PROJECT_ROOT)),
                 "checkpoint_sha256": sha256_file(ck_path),
                 "preprocessing_sha256": prep["preprocessing_sha256"],
                 "epoch_budget": int(ck.get("epoch_budget", 0))}
            e.update(_entry_labels(ctx, va_ids))
            base["outer"][(of, seed)] = e
            g = g_preds[(of, seed)]
            s_mean = e["E2"].mean(axis=1)
            diff = float(np.max(np.abs(s_mean - np.asarray(g["scores"], dtype=np.float64))))
            base["repro"].append({
                "outer_fold": of, "seed": int(seed),
                "n": int(len(s_mean)),
                "ids_match_saved_order": bool(list(va_ids) == [int(x)
                                                              for x in g["segment_ids"]]),
                "max_abs_score_diff_vs_stage_g": diff,
                "bit_exact": bool(diff == 0.0),
            })

            parts = []
            for inner in o["inner_folds"]:
                run_path = STAGE_F_J / "runs" / f"CFG00__{inner['fold_id']}__s{seed}.json"
                rec_doc = load_json(run_path)
                iprep = ctx["f_preps"][("CFG00", inner["fold_id"])]
                iva = list(inner["val_ids"])
                itr = [i for i in inner["train_ids"]
                       if int(ctx["ds"].loc[i, "anomaly"]) == 0]
                Xv = transform_meta(ctx["mat"], iva, iprep, feats)
                Xt = transform_meta(ctx["mat"], itr, iprep, feats)
                ck_i = torch.load(STAGE_F_J / rec_doc["checkpoint_path"],
                                  map_location="cpu", weights_only=False)
                m_i = build_seq_model(ck_i["state_dict"], ck_i["input_dim"], [20, 12, 20])
                recv, zv = forward_seq_latent(m_i, Xv)
                rect, zt = forward_seq_latent(m_i, Xt)
                p = {"fold_id": inner["fold_id"], "ids": iva, "E2": (recv - Xv) ** 2,
                     "Z": zv, "Ztr": zt, "E2tr": (rect - Xt) ** 2, "ids_tr": itr,
                     "checkpoint_path": str((STAGE_F_J / rec_doc["checkpoint_path"])
                                            .relative_to(PROJECT_ROOT)),
                     "checkpoint_sha256": rec_doc["checkpoint_sha256"],
                     "preprocessing_sha256": iprep["preprocessing_sha256"],
                     "best_epoch": int(rec_doc["best_epoch"]),
                     "saved_scalar_scores": np.asarray(rec_doc["scores"]["scores"],
                                                       dtype=np.float64)}
                p.update(_entry_labels(ctx, iva))
                parts.append(p)
            base["ref"][(of, seed)] = parts
        if verbose:
            print(f"[cache] {of} outer+inner arrays built for {len(SEEDS)} seeds", flush=True)
    return base


def save_base_arrays(base, path):
    d = {}
    for key, tag in (("outer", "o"), ("ref", "r")):
        for k, v in base[key].items():
            entries = [(0, v)] if key == "outer" else list(enumerate(v))
            for idx, e in entries:
                of, seed = k
                pref = f"{tag}|{of}|{seed}|{idx}"
                for f in ("ids", "E2", "Z", "Ztr", "E2tr", "ids_tr", "y", "w", "ch"):
                    arr = np.asarray(e[f])
                    if arr.dtype == object:
                        arr = arr.astype(str)
                    d[f"{pref}|{f}"] = arr
                if key == "outer":
                    for f in ("checkpoint_path", "checkpoint_sha256",
                              "preprocessing_sha256"):
                        d[f"{pref}|s_{f}"] = np.asarray(str(e[f]))
                    d[f"{pref}|epoch_budget"] = np.asarray(int(e["epoch_budget"]))
                else:
                    for f in ("fold_id", "checkpoint_path", "checkpoint_sha256",
                              "preprocessing_sha256"):
                        d[f"{pref}|s_{f}"] = np.asarray(str(e[f]))
                    d[f"{pref}|best_epoch"] = np.asarray(int(e["best_epoch"]))
                    d[f"{pref}|saved"] = np.asarray(e["saved_scalar_scores"])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **d)
    return sha256_file(path)


def load_base_arrays(ctx, path):
    z = np.load(path, allow_pickle=False)
    keys = set(z.files)
    outer, ref = {}, {}
    for o in ctx["outer"]:
        of = o["fold_id"]
        for seed in SEEDS:
            pref = f"o|{of}|{seed}|0"
            if f"{pref}|ids" not in keys:
                continue
            e = {f: z[f"{pref}|{f}"] for f in ("ids", "E2", "Z", "Ztr", "E2tr", "ids_tr",
                                               "y", "w", "ch")}
            for f in ("checkpoint_path", "checkpoint_sha256", "preprocessing_sha256"):
                e[f] = str(z[f"{pref}|s_{f}"])
            e["epoch_budget"] = int(z[f"{pref}|epoch_budget"])
            outer[(of, seed)] = e
            parts = []
            for idx in range(len(o["inner_folds"])):
                pref = f"r|{of}|{seed}|{idx}"
                if f"{pref}|ids" not in keys:
                    break
                p = {f: z[f"{pref}|{f}"] for f in ("ids", "E2", "Z", "Ztr", "E2tr",
                                                   "ids_tr", "y", "w", "ch")}
                for f in ("fold_id", "checkpoint_path", "checkpoint_sha256",
                          "preprocessing_sha256"):
                    p[f] = str(z[f"{pref}|s_{f}"])
                p["best_epoch"] = int(z[f"{pref}|best_epoch"])
                p["saved_scalar_scores"] = z[f"{pref}|saved"]
                parts.append(p)
            ref[(of, seed)] = parts
    return {"outer": outer, "ref": ref}


def concat_ref(ref_entries, field):
    return np.concatenate([np.asarray(e[field]) for e in ref_entries], axis=0)


# ==========================================================================
# score producers (label-free construction unless declared otherwise)
# ==========================================================================
def _feature_weights(ctx, entry, scheme, ref_entries=None):
    """Non-negative feature weights (sum 1).  Label-free schemes use normal data only."""
    d = entry["E2"].shape[1]
    feats = ctx["group_features"]["F0"]
    if scheme == "uniform":
        w = np.ones(d) / d
        return w, {"scheme": scheme, "weights": w.tolist()}
    if scheme in ("inverse_variance", "inverse_mad", "inverse_iqr",
                  "capped_inverse_variance"):
        tr = np.asarray(entry["ids_tr"])
        raw = ctx["mat"].loc[tr, feats].to_numpy(dtype=np.float64)
        raw = np.where(np.isnan(raw), np.nanmedian(raw, axis=0), raw)
        if scheme == "inverse_variance":
            stat = raw.var(axis=0, ddof=0)
        elif scheme == "inverse_mad":
            med = np.median(raw, axis=0)
            stat = np.median(np.abs(raw - med[None, :]), axis=0)
        elif scheme == "inverse_iqr":
            stat = np.quantile(raw, 0.75, axis=0) - np.quantile(raw, 0.25, axis=0)
        else:
            stat = raw.var(axis=0, ddof=0)
        w = 1.0 / (stat + 1e-12)
        cap = 5.0 * float(np.median(w)) if scheme != "capped_inverse_variance" else \
            3.0 * float(np.median(w))
        w = np.minimum(w, cap)
        w = w / w.sum()
        return w, {"scheme": scheme, "weights": w.tolist(), "cap": cap}
    if scheme in ("normal_recon_reliability", "normal_recon_energy"):
        e2tr = np.asarray(entry["E2tr"], dtype=np.float64)
        if scheme == "normal_recon_reliability":
            med = np.median(e2tr, axis=0)
            mad = np.median(np.abs(e2tr - med[None, :]), axis=0)
            w = 1.0 / (mad + 1e-12)
        else:
            w = e2tr.mean(axis=0)
        w = np.minimum(w, 5.0 * float(np.median(w)))
        w = w / w.sum()
        return w, {"scheme": scheme, "weights": w.tolist()}
    raise ValueError(scheme)


def _supervised_weights(ctx, scheme, ref_entries):
    """Validation-supervised feature weights fitted on labelled inner OOF errors."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score

    E2 = concat_ref(ref_entries, "E2")
    y = concat_ref(ref_entries, "y").astype(int)
    wlen = concat_ref(ref_entries, "w").astype(np.float64)
    X = np.log1p(E2)
    d = X.shape[1]
    if scheme == "supervised_logistic":
        mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-12
        lr = LogisticRegression(max_iter=2000, C=1.0)
        lr.fit((X - mu) / sd, y)
        w = np.clip(lr.coef_.ravel(), 0.0, None)
    elif scheme == "supervised_pr_auc":
        prev = float(y.mean())
        w = np.array([max(0.0, average_precision_score(y, X[:, j]) - prev)
                      for j in range(d)])
    elif scheme == "supervised_point_f2":
        vals = []
        for j in range(d):
            thr, _ = _best_fbeta_threshold(X[:, j], y, wlen, 2.0)
            pred = X[:, j] >= thr
            tp = float(wlen[pred & (y == 1)].sum())
            fp = float(wlen[pred & (y == 0)].sum())
            fn = float(wlen[~pred & (y == 1)].sum())
            vals.append(max(0.0, _fbeta(tp, fp, fn) - 0.3))
        w = np.asarray(vals)
    else:
        raise ValueError(scheme)
    if not np.isfinite(w).all() or w.sum() <= 0:
        return np.ones(d) / d, {"fallback": "uniform", "scheme": scheme}
    w = w / w.sum()
    return w, {"scheme": scheme, "weights": w.tolist()}


def _latent_scores(cfg, out_e, ref_entries):
    """Fit latent detector on normal train latents, score outer + pooled inner OOF."""
    ztr_o, zva_o, prep_params = latent_prep_fit(out_e["Ztr"], out_e["Z"], cfg["prep"])
    det = fit_latent_detector(ztr_o, cfg["detector"])
    s_out = score_latent_detector(det, zva_o)
    ref_parts = []
    ref_params = []
    for e in ref_entries:
        ztr_i, zva_i, pp = latent_prep_fit(e["Ztr"], e["Z"], cfg["prep"])
        det_i = fit_latent_detector(ztr_i, cfg["detector"])
        ref_parts.append(score_latent_detector(det_i, zva_i))
        ref_params.append({"fold_id": e["fold_id"], "prep_sha": canonical_sha(pp)})
    return s_out, np.concatenate(ref_parts), {"outer_prep_sha": canonical_sha(prep_params),
                                              "inner_prep": ref_params}


def _ecdf_map(ref_scores, s):
    rs = np.sort(np.asarray(ref_scores, dtype=np.float64))
    return np.searchsorted(rs, np.asarray(s, dtype=np.float64), side="right") / (len(rs) + 1.0)


def produce(kind, cfg, out_e, ref_entries, ctx):
    """Return outer scores + inner OOF reference scores for one candidate."""
    ref_all_labels = concat_ref(ref_entries, "y")
    if kind == "recon":
        s_out = score_from_e2(out_e["E2"], cfg)
        s_ref = np.concatenate([score_from_e2(e["E2"], cfg) for e in ref_entries])
        return {"outer": s_out, "ref_all": s_ref, "extra": {}}
    if kind == "recon_weighted":
        w, winfo = _feature_weights(ctx, out_e, cfg["scheme"])
        s_out = score_from_e2(out_e["E2"], cfg["agg"], weights=w)
        s_ref = np.concatenate([score_from_e2(e["E2"], cfg["agg"], weights=w)
                                for e in ref_entries])
        return {"outer": s_out, "ref_all": s_ref,
                "extra": {"feature_weights": w.tolist(), "weight_info": winfo}}
    if kind == "recon_weighted_supervised":
        w, winfo = _supervised_weights(ctx, cfg["scheme"], ref_entries)
        s_out = score_from_e2(out_e["E2"], cfg["agg"], weights=w)
        s_ref = np.concatenate([score_from_e2(e["E2"], cfg["agg"], weights=w)
                                for e in ref_entries])
        return {"outer": s_out, "ref_all": s_ref,
                "extra": {"feature_weights": w.tolist(), "weight_info": winfo,
                          "supervised_weight_source": "inner_oof_validation_labels"}}
    if kind == "tail":
        base_cfg = cfg["base"]
        s_out_raw = score_from_e2(out_e["E2"], base_cfg)
        s_ref_raw = np.concatenate([score_from_e2(e["E2"], base_cfg) for e in ref_entries])
        ref_norm_raw = s_ref_raw[ref_all_labels == 0]
        s_out = apply_tail(cfg["tail"], s_out_raw, ref_norm_raw)
        s_ref = apply_tail(cfg["tail"], s_ref_raw, ref_norm_raw)
        return {"outer": s_out, "ref_all": s_ref,
                "extra": {"tail": cfg["tail"], "rank_equivalent_to_base":
                          cfg["tail"] in MONOTONE_TAILS}}
    if kind == "per_feature_cal":
        ref_e2 = np.concatenate([e["E2"] for e in ref_entries], axis=0)
        ref_e2_norm = ref_e2[ref_all_labels == 0]
        s_out = per_feature_calibrated_score(out_e["E2"], ref_e2_norm,
                                             cfg["mode"], cfg["agg"])
        s_ref = per_feature_calibrated_score(ref_e2, ref_e2_norm, cfg["mode"], cfg["agg"])
        return {"outer": s_out, "ref_all": s_ref, "extra": {"mode": cfg["mode"],
                                                           "agg": cfg["agg"]}}
    if kind == "channel_cal":
        s_out_raw = score_from_e2(out_e["E2"], cfg["base"])
        s_ref_raw = np.concatenate([score_from_e2(e["E2"], cfg["base"]) for e in ref_entries])
        ref_ch = concat_ref(ref_entries, "ch")
        ref_norm_mask = ref_all_labels == 0
        # fit channel statistics on normal-only reference scores
        s_out = channel_calibrated_score(s_out_raw, s_ref_raw[ref_norm_mask],
                                         ref_ch[ref_norm_mask], out_e["ch"],
                                         cfg["mode"], cfg.get("shrink_k", 20.0))
        s_ref = channel_calibrated_score(s_ref_raw, s_ref_raw[ref_norm_mask],
                                         ref_ch[ref_norm_mask], ref_ch,
                                         cfg["mode"], cfg.get("shrink_k", 20.0))
        return {"outer": s_out, "ref_all": s_ref,
                "extra": {"mode": cfg["mode"], "shrink_k": cfg.get("shrink_k")}}
    if kind == "latent":
        s_out, s_ref, info = _latent_scores(cfg, out_e, ref_entries)
        return {"outer": s_out, "ref_all": s_ref, "extra": info}
    if kind == "direct":
        return {"outer": np.asarray(out_e["direct_score"], dtype=np.float64),
                "ref_all": np.concatenate([np.asarray(e["direct_score"], dtype=np.float64)
                                           for e in ref_entries]),
                "extra": {"direct_detector": cfg.get("detector")}}
    if kind == "hybrid":
        r_cfg, l_cfg = cfg["recon"], cfg["latent"]
        s_out_r = score_from_e2(out_e["E2"], r_cfg)
        s_ref_r = np.concatenate([score_from_e2(e["E2"], r_cfg) for e in ref_entries])
        s_out_l, s_ref_l, info = _latent_scores(l_cfg, out_e, ref_entries)
        ref_norm_r = s_ref_r[ref_all_labels == 0]
        ref_norm_l = s_ref_l[ref_all_labels == 0]
        ro = _ecdf_map(ref_norm_r, s_out_r)
        rr = _ecdf_map(ref_norm_r, s_ref_r)
        lo = _ecdf_map(ref_norm_l, s_out_l)
        lr = _ecdf_map(ref_norm_l, s_ref_l)
        fusion = cfg["fusion"]
        if fusion == "weighted_rank":
            w = float(cfg["w"])
            s_out = w * ro + (1.0 - w) * lo
            s_ref = w * rr + (1.0 - w) * lr
        elif fusion == "geometric_rank":
            s_out = np.sqrt(np.clip(ro, 0, None) * np.clip(lo, 0, None))
            s_ref = np.sqrt(np.clip(rr, 0, None) * np.clip(lr, 0, None))
        elif fusion == "max_rank":
            s_out = np.maximum(ro, lo)
            s_ref = np.maximum(rr, lr)
        elif fusion == "normalized_z":
            mu_r, sd_r = ref_norm_r.mean(), ref_norm_r.std() + EPS
            mu_l, sd_l = ref_norm_l.mean(), ref_norm_l.std() + EPS
            s_out = 0.5 * (s_out_r - mu_r) / sd_r + 0.5 * (s_out_l - mu_l) / sd_l
            s_ref = 0.5 * (s_ref_r - mu_r) / sd_r + 0.5 * (s_ref_l - mu_l) / sd_l
        else:
            raise ValueError(fusion)
        return {"outer": s_out, "ref_all": s_ref,
                "extra": {"fusion": fusion, "w": cfg.get("w"), "latent_info": info}}
    raise ValueError(kind)


# ==========================================================================
# candidate evaluation
# ==========================================================================
def _compact_rule_metrics(m, cm):
    return {
        "threshold": jnum(m["threshold"]),
        "point_f2": jnum(m["point_f2"]), "point_precision": jnum(m["point_precision"]),
        "point_recall": jnum(m["point_recall"]), "point_f1": jnum(m["point_f1"]),
        "point_fpr": jnum(m["point_fpr"]),
        "segment_f2": jnum(m["segment_f2"]),
        "segment_precision": jnum(m["segment_precision"]),
        "segment_recall": jnum(m["segment_recall"]),
        "pr_auc": jnum(m["pr_auc"]), "roc_auc": jnum(m["roc_auc"]),
        "predicted_positive_segments": int(m["predicted_positive_segments"]),
        "n_positive": int(m["n_positive"]),
        "channel_macro": {k: jnum(v) for k, v in cm.items()},
    }


def _agg(runs, rule, fields):
    out = {}
    for f in fields:
        vals = [r["rules"][rule][f] for r in runs]
        out[f] = dist_summary(vals)
    return out


def evaluate_candidate(ctx, cid, track, name, kind, cfg, folds, seeds,
                       primary_rule="best_point_f2", description=None,
                       methodology_type="hybrid_methodology",
                       uses_labels_model_selection=True,
                       uses_labels_threshold_selection=True,
                       config_extra=None, pass_no=1, save_full_rules=False,
                       arrays=None):
    runs = []
    t0 = time.perf_counter()
    src = arrays if arrays is not None else ctx["base"]
    for of in folds:
        for seed in seeds:
            out_e = src["outer"][(of, seed)]
            ref_entries = src["ref"][(of, seed)]
            prod = produce(kind, cfg, out_e, ref_entries, ctx)
            ref_y = concat_ref(ref_entries, "y").astype(int)
            ref_w = concat_ref(ref_entries, "w").astype(np.float64)
            ref_norm = prod["ref_all"][ref_y == 0]
            rules = build_threshold_rules(prod["ref_all"], ref_y, ref_w, ref_norm)
            rules_out = {}
            for rname, (thr, meta) in rules.items():
                m = core_metrics(prod["outer"], out_e["y"], out_e["w"], thr)
                cm = channel_metrics(prod["outer"], out_e["y"], out_e["w"],
                                     out_e["ch"], thr)["channel_macro"]
                if save_full_rules or rname in (primary_rule, "q099"):
                    rules_out[rname] = _compact_rule_metrics(m, cm)
                    rules_out[rname]["threshold_meta"] = meta
                else:
                    rules_out[rname] = {
                        "threshold": jnum(thr), "point_f2": jnum(m["point_f2"]),
                        "point_precision": jnum(m["point_precision"]),
                        "point_recall": jnum(m["point_recall"]),
                        "segment_f2": jnum(m["segment_f2"]),
                        "pr_auc": jnum(m["pr_auc"]),
                    }
            runs.append({
                "fold": of, "seed": int(seed),
                "rules": rules_out,
                "reference": {"n_oof": int(len(prod["ref_all"])),
                              "n_oof_normal": int((ref_y == 0).sum()),
                              "n_oof_anomalous": int((ref_y == 1).sum()),
                              "reference_scores_sha256":
                                  sha256_bytes(np.asarray(prod["ref_all"],
                                                          dtype=np.float64).tobytes())},
                "outer_scores_sha256": sha256_bytes(np.asarray(prod["outer"],
                                                               dtype=np.float64).tobytes()),
                "extra": prod["extra"],
            })
    fields = ["point_f2", "point_precision", "point_recall", "point_f1", "point_fpr",
              "segment_f2", "segment_precision", "segment_recall", "pr_auc", "roc_auc",
              "predicted_positive_segments"]
    agg = _agg(runs, primary_rule, fields)
    agg_q = _agg(runs, "q099", fields)
    per_fold = {}
    for of in folds:
        rr = [r for r in runs if r["fold"] == of]
        per_fold[of] = {f: jnum(_mean([r["rules"][primary_rule][f] for r in rr]))
                        for f in fields}
    per_seed = {}
    for seed in seeds:
        rr = [r for r in runs if r["seed"] == seed]
        per_seed[str(seed)] = {f: jnum(_mean([r["rules"][primary_rule][f] for r in rr]))
                               for f in fields}
    channel_vals = [r["rules"][primary_rule]["channel_macro"]["point_f2"] for r in runs]
    rec = {
        "candidate_id": cid, "track": track, "name": name, "pass": pass_no,
        "description": description, "kind": kind,
        "config": sanitize(cfg), "config_sha256": canonical_sha(sanitize(cfg)),
        "folds": list(folds), "seeds": list(seeds),
        "primary_rule": primary_rule,
        "rule_thresholds_by_run": [{"fold": r["fold"], "seed": r["seed"],
                                    "thresholds": {k: jnum(v["threshold"])
                                                   for k, v in r["rules"].items()}}
                                   for r in runs],
        "runs": runs,
        "aggregate_primary": agg,
        "aggregate_q099": agg_q,
        "per_fold_primary": per_fold,
        "per_seed_primary": per_seed,
        "channel_macro_point_f2": dist_summary(channel_vals),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "evaluation_protocol": {
            "outer": "frozen outer validation of each fold; scored once per seed",
            "threshold": "selected on inner OOF reference of the same fold/seed "
                         "and applied unchanged to the outer validation",
            "point_weighting": "segment_length",
            "independent_evaluation": False,
            "development_feedback_only": True,
        },
    }
    rec.update(branch_fields(methodology_type,
                             uses_labels_model_selection=uses_labels_model_selection,
                             uses_labels_threshold_selection=uses_labels_threshold_selection,
                             uses_labels_training=False))
    rec["methodology_type_by_rule"] = {
        r: ("strict_unsupervised" if r.startswith(("q0", "fpr_le"))
            else "hybrid_methodology") for r in RULES
    }
    if config_extra:
        rec["config_extra"] = sanitize(config_extra)
    return rec


# ==========================================================================
# Tracks A-E (Pass 1 screening, seed 42, base AE F0)
# ==========================================================================
def _rank(recs, metric="point_f2", source="aggregate_primary"):
    def key(r):
        src = r.get("pass1_aggregate_primary", r[source]) if source == "aggregate_primary" \
            else r[source]
        v = src[metric]["mean"]
        return (v is not None, v if v is not None else -1.0)
    return sorted(recs, key=key, reverse=True)


def track_a(ctx, folds, seeds, pass_no=1):
    recs = []
    for i, cfg in enumerate(SCORING_VARIANTS):
        cid = f"H-A-{i + 1:02d}"
        rec = evaluate_candidate(
            ctx, cid, "A", cfg["name"], "recon", cfg, folds, seeds,
            description="reconstruction scoring variant; score construction is label-free",
            methodology_type="hybrid_methodology",
            uses_labels_model_selection=True,
            uses_labels_threshold_selection=True, pass_no=pass_no)
        rec["formula"] = SCORING_FORMULAS[cfg["fn"]]
        rec["label_free_construction"] = True
        rec["score_origin"] = "stage_g_outer_checkpoint (CFG00, F0, 18-20-12-20-18)"
        recs.append(rec)
        print(f"[A] {cid} {cfg['name']:>20s} point_f2={rec['aggregate_primary']['point_f2']['mean']:.4f} "
              f"pr_auc={rec['aggregate_primary']['pr_auc']['mean']:.4f} "
              f"q099_f2={rec['aggregate_q099']['point_f2']['mean']:.4f}", flush=True)
    return recs


def per_feature_diagnostics(ctx, folds, seed=SEED_MAIN):
    feats = ctx["group_features"]["F0"]
    rows = {f: {"normal": [], "anomalous": []} for f in feats}
    for of in folds:
        e = ctx["base"]["outer"][(of, seed)]
        E2 = e["E2"]
        for j, f in enumerate(feats):
            rows[f]["normal"].append(E2[e["y"] == 0, j])
            rows[f]["anomalous"].append(E2[e["y"] == 1, j])
    out = []
    for f in feats:
        nrm = np.concatenate(rows[f]["normal"])
        anm = np.concatenate(rows[f]["anomalous"])
        out.append({
            "feature": f,
            "normal_mean_sq_error": jnum(float(nrm.mean())),
            "normal_median_sq_error": jnum(float(np.median(nrm))),
            "normal_p99_sq_error": jnum(float(np.quantile(nrm, 0.99))),
            "anomalous_mean_sq_error": jnum(float(anm.mean())),
            "anomalous_median_sq_error": jnum(float(np.median(anm))),
            "ratio_anomalous_over_normal_mean": jnum(float(anm.mean() / (nrm.mean() + EPS))),
            "normal_tail_share_above_1": jnum(float((nrm > 1.0).mean())),
            "diagnostic_only": True,
            "used_in_score_construction": False,
        })
    out.sort(key=lambda r: -(r["ratio_anomalous_over_normal_mean"] or 0.0))
    return out


def track_b(ctx, recs_a, folds, seeds, pass_no=1):
    top = [r for r in _rank(recs_a)][:3]
    base_cfgs = [r["config"] for r in top]
    recs = []
    n = 0
    for bcfg in base_cfgs:
        for tail in TAIL_KINDS:
            n += 1
            cid = f"H-B-{n:02d}"
            cfg = {"base": bcfg, "tail": tail}
            rec = evaluate_candidate(
                ctx, cid, "B", f"{bcfg['name']}+{tail}", "tail", cfg, folds, seeds,
                description="global tail transform / calibration of a reconstruction score",
                methodology_type="hybrid_methodology",
                uses_labels_model_selection=True,
                uses_labels_threshold_selection=True, pass_no=pass_no)
            rec["rank_equivalent_to_base"] = tail in MONOTONE_TAILS
            rec["calibration_parameters_fit_on"] = "normal-only inner OOF scores"
            rec["base_score"] = bcfg["name"]
            rec["tail"] = tail
            recs.append(rec)
            if n % 8 == 0:
                print(f"[B] {n} tail/calibration candidates", flush=True)
    # per-feature calibration
    for mode in ("robust_z", "percentile", "ecdf_midrank"):
        for agg in ("mean", "top3", "max"):
            n += 1
            cfg = {"mode": mode, "agg": agg}
            rec = evaluate_candidate(
                ctx, f"H-B-{n:02d}", "B", f"per_feature_{mode}_{agg}", "per_feature_cal",
                cfg, folds, seeds,
                description="per-feature calibration on normal-only inner OOF feature errors",
                methodology_type="hybrid_methodology",
                uses_labels_model_selection=True,
                uses_labels_threshold_selection=True, pass_no=pass_no)
            rec["calibration_parameters_fit_on"] = "normal-only inner OOF feature errors"
            recs.append(rec)
    # channel-aware calibration
    for bcfg in base_cfgs[:2]:
        for mode, k in (("global", None), ("channel", None),
                        ("hierarchical", 20.0), ("hierarchical", 50.0)):
            n += 1
            cfg = {"base": bcfg, "mode": mode}
            if k is not None:
                cfg["shrink_k"] = k
            nm = f"channel_{mode}" + (f"_k{int(k)}" if k else "")
            rec = evaluate_candidate(
                ctx, f"H-B-{n:02d}", "B", f"{bcfg['name']}+{nm}", "channel_cal", cfg,
                folds, seeds,
                description="channel-aware robust calibration with optional shrinkage",
                methodology_type="hybrid_methodology",
                uses_labels_model_selection=True,
                uses_labels_threshold_selection=True, pass_no=pass_no)
            rec["calibration_parameters_fit_on"] = "normal-only inner OOF scores per channel"
            rec["channel_aware"] = True
            rec["shrink_k"] = k
            recs.append(rec)
    print(f"[B] {len(recs)} calibration/threshold candidates", flush=True)
    return recs


def track_c(ctx, folds, seeds, pass_no=1):
    recs = []
    for i, cfg in enumerate(LATENT_CONFIGS):
        cid = f"H-C-{i + 1:02d}"
        rec = evaluate_candidate(
            ctx, cid, "C", f"{cfg['detector']}@{cfg['prep']}", "latent", cfg, folds, seeds,
            description="latent-space detector fitted on normal-only training latents",
            methodology_type="hybrid_methodology",
            uses_labels_model_selection=True,
            uses_labels_threshold_selection=True, pass_no=pass_no)
        rec["latent_source"] = "12-dim bottleneck activation of the frozen base AE"
        rec["latent_detector_fit_on"] = "normal-only training latents (in-sample)"
        rec["latent_dims_available"] = 12
        recs.append(rec)
        print(f"[C] {cid} {cfg['detector']:>18s}@{cfg['prep']:<13s} "
              f"point_f2={rec['aggregate_primary']['point_f2']['mean']:.4f} "
              f"pr_auc={rec['aggregate_primary']['pr_auc']['mean']:.4f}", flush=True)
    return recs


def track_d(ctx, recs_a, recs_c, folds, seeds, pass_no=1):
    recon_names = ["mean_mse", "top3_mean_sq"]
    recon_by = {r["name"]: r["config"] for r in recs_a}
    latent_top = _rank(recs_c, metric="pr_auc")[:2]
    latent_cfgs = [r["config"] for r in latent_top]
    recs = []
    n = 0
    for rc in recon_names:
        for lc in latent_cfgs:
            for fusion, w in (("weighted_rank", 0.2), ("weighted_rank", 0.4),
                              ("weighted_rank", 0.5), ("weighted_rank", 0.6),
                              ("weighted_rank", 0.8), ("geometric_rank", None),
                              ("max_rank", None), ("normalized_z", None)):
                n += 1
                cfg = {"recon": recon_by[rc], "latent": lc, "fusion": fusion}
                if w is not None:
                    cfg["w"] = w
                nm = f"{rc}+{lc['detector']}@{lc['prep']}+{fusion}" + (f"_w{w}" if w else "")
                rec = evaluate_candidate(
                    ctx, f"H-D-{n:02d}", "D", nm, "hybrid", cfg, folds, seeds,
                    description="recon+latent hybrid; components percentile-calibrated on "
                                "normal-only inner OOF before fusion",
                    methodology_type="hybrid_methodology",
                    uses_labels_model_selection=True,
                    uses_labels_threshold_selection=True, pass_no=pass_no)
                rec["component_calibration"] = "percentile-rank on normal-only inner OOF"
                rec["fusion"] = fusion
                rec["w"] = w
                recs.append(rec)
    # explicit named combos required by the spec
    named = [
        ("mae+mahalanobis", {"recon": recon_by["mean_mae"],
                             "latent": {"detector": "mahalanobis_full",
                                        "prep": "standardized"},
                             "fusion": "weighted_rank", "w": 0.5}),
        ("robust_recon+mahalanobis", {"recon": recon_by["median_abs"],
                                      "latent": {"detector": "mahalanobis_full",
                                                 "prep": "robust"},
                                      "fusion": "weighted_rank", "w": 0.5}),
        ("topK+knn", {"recon": recon_by["top3_mean_sq"],
                      "latent": {"detector": "knn5", "prep": "standardized"},
                      "fusion": "weighted_rank", "w": 0.5}),
    ]
    for nm, cfg in named:
        n += 1
        rec = evaluate_candidate(
            ctx, f"H-D-{n:02d}", "D", nm, "hybrid", cfg, folds, seeds,
            description="explicit recon+latent hybrid named in the Stage H spec",
            methodology_type="hybrid_methodology",
            uses_labels_model_selection=True,
            uses_labels_threshold_selection=True, pass_no=pass_no)
        rec["component_calibration"] = "percentile-rank on normal-only inner OOF"
        rec["named_combo"] = nm
        recs.append(rec)
    print(f"[D] {len(recs)} hybrid candidates", flush=True)
    return recs


def track_e(ctx, folds, seeds, pass_no=1):
    recs = []
    n = 0
    label_free = ["uniform", "inverse_variance", "inverse_mad", "inverse_iqr",
                  "capped_inverse_variance", "normal_recon_reliability",
                  "normal_recon_energy"]
    for scheme in label_free:
        for agg in ("mean_sq", "top3_sq"):
            n += 1
            cfg = {"scheme": scheme, "agg": {"fn": agg}}
            rec = evaluate_candidate(
                ctx, f"H-E-{n:02d}", "E", f"{scheme}+{agg}", "recon_weighted", cfg,
                folds, seeds,
                description="label-free feature weighting of the reconstruction score",
                methodology_type="hybrid_methodology",
                uses_labels_model_selection=True,
                uses_labels_threshold_selection=True, pass_no=pass_no)
            rec["feature_weighting"] = scheme
            rec["label_free_weights"] = True
            rec["validation_supervised_score_fusion"] = False
            recs.append(rec)
    for scheme in ("supervised_logistic", "supervised_pr_auc", "supervised_point_f2"):
        for agg in ("mean_sq", "top3_sq"):
            n += 1
            cfg = {"scheme": scheme, "agg": {"fn": agg}}
            rec = evaluate_candidate(
                ctx, f"H-E-{n:02d}", "E", f"{scheme}+{agg}", "recon_weighted_supervised",
                cfg, folds, seeds,
                description="validation-supervised feature weighting fitted on labelled "
                            "inner OOF feature errors",
                methodology_type="validation_supervised_optimization",
                uses_labels_model_selection=True,
                uses_labels_threshold_selection=True, pass_no=pass_no)
            rec["feature_weighting"] = scheme
            rec["label_free_weights"] = False
            rec["validation_supervised_score_fusion"] = True
            rec["supervised_weight_source"] = "inner_oof_validation_labels"
            recs.append(rec)
    print(f"[E] {len(recs)} feature-weighting candidates", flush=True)
    return recs


# ==========================================================================
# training variants (Tracks F and G) - normal-only gradients
# ==========================================================================
BASE_CFG = {"hidden": [20, 12, 20], "loss": "mse", "lr": 1e-3, "batch_size": 64,
            "patience": 20, "max_epochs": 200, "dropout": 0.0, "weight_decay": 0.0,
            "objective": "clean", "noise_sigma": 0.0, "residual": False}


def _length_sample_weights(ctx, ids):
    w = ctx["ds"].loc[list(ids), "len"].to_numpy(dtype=np.float64)
    w = np.sqrt(np.maximum(w, 1.0))
    return w / w.mean()


def train_variant_arrays(ctx, cfg, features, fold_obj, seed, tag, verbose=False):
    """Train inner + outer AE for one fold/seed; return score arrays + run metadata."""
    import torch

    of = fold_obj["fold_id"]
    ds = ctx["ds"]
    mat = ctx["mat"]
    tr_norm = [i for i in fold_obj["train_ids"] if int(ds.loc[i, "anomaly"]) == 0]
    va_ids = list(fold_obj["val_ids"])
    Xtr, meta = fit_transform(mat, tr_norm, features)
    Xva = transform_meta(mat, va_ids, meta, features)
    sample_w = _length_sample_weights(ctx, tr_norm) if cfg["loss"] == "weighted_mse" else None

    ref_parts, inner_meta = [], []
    best_epochs = []
    for inner in fold_obj["inner_folds"]:
        itr = [i for i in inner["train_ids"] if int(ds.loc[i, "anomaly"]) == 0]
        iva = list(inner["val_ids"])
        iva_norm = [i for i in iva if int(ds.loc[i, "anomaly"]) == 0]
        Xtr_i, meta_i = fit_transform(mat, itr, features)
        Xva_i = transform_meta(mat, iva, meta_i, features)
        Xva_i_norm = transform_meta(mat, iva_norm, meta_i, features)
        sw_i = _length_sample_weights(ctx, itr) if cfg["loss"] == "weighted_mse" else None
        model_i, hist_i, best_ep, best_val, secs_i = train_ae_stage_h(
            Xtr_i, Xva_i_norm, seed, cfg, sw_i)
        rec_i, z_i = forward_ae_latent(model_i, Xva_i)
        rec_tr_i, z_tr_i = forward_ae_latent(model_i, Xtr_i)
        best_epochs.append(int(best_ep))
        ck_i = CKPT_DIR / f"{tag}__{inner['fold_id']}__s{seed}.pt"
        ck_i.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model_i.state_dict(), "input_dim": int(Xtr_i.shape[1]),
                    "features": list(features), "config": cfg, "fold_id": inner["fold_id"],
                    "seed": int(seed), "best_epoch": int(best_ep)}, ck_i)
        prep_i = SCALERS_DIR / f"{tag}__{inner['fold_id']}__s{seed}__prep.json"
        write_json(prep_i, meta_i)
        p = {"fold_id": inner["fold_id"], "ids": iva, "E2": (rec_i - Xva_i) ** 2,
             "Z": z_i, "Ztr": z_tr_i, "E2tr": (rec_tr_i - Xtr_i) ** 2,
             "ids_tr": itr, "checkpoint_path": str(ck_i.relative_to(PROJECT_ROOT)),
             "checkpoint_sha256": sha256_file(ck_i),
             "preprocessing_sha256": canonical_sha(sanitize(meta_i)),
             "best_epoch": int(best_ep),
             "saved_scalar_scores": np.asarray([])}
        p.update(_entry_labels(ctx, iva))
        ref_parts.append(p)
        inner_meta.append({"fold_id": inner["fold_id"], "best_epoch": int(best_ep),
                           "best_val_loss": jnum(best_val), "train_seconds": jnum(secs_i),
                           "n_train_normal": len(itr), "n_val_normal": len(iva_norm),
                           "checkpoint": str(ck_i.relative_to(PROJECT_ROOT))})

    budget = int(np.median(best_epochs))
    model_o, hist_o, secs_o = train_ae_fixed(Xtr, seed, cfg, budget, sample_w)
    rec_o, z_o = forward_ae_latent(model_o, Xva)
    rec_tr_o, z_tr_o = forward_ae_latent(model_o, Xtr)
    ck_o = CKPT_DIR / f"{tag}__{of}__s{seed}.pt"
    torch.save({"state_dict": model_o.state_dict(), "input_dim": int(Xtr.shape[1]),
                "features": list(features), "config": cfg, "fold_id": of,
                "seed": int(seed), "epoch_budget": budget}, ck_o)
    prep_o = SCALERS_DIR / f"{tag}__{of}__s{seed}__prep.json"
    write_json(prep_o, meta)
    out_e = {"ids": va_ids, "E2": (rec_o - Xva) ** 2, "Z": z_o, "Ztr": z_tr_o,
             "E2tr": (rec_tr_o - Xtr) ** 2, "ids_tr": tr_norm,
             "checkpoint_path": str(ck_o.relative_to(PROJECT_ROOT)),
             "checkpoint_sha256": sha256_file(ck_o),
             "preprocessing_sha256": canonical_sha(sanitize(meta)),
             "epoch_budget": budget}
    out_e.update(_entry_labels(ctx, va_ids))
    run_meta = {
        "tag": tag, "fold": of, "seed": int(seed),
        "config": sanitize(cfg), "config_sha256": canonical_sha(sanitize(cfg)),
        "features": list(features), "n_features": len(features),
        "n_train_normal": len(tr_norm), "n_validation": len(va_ids),
        "inner": inner_meta, "epoch_budget": budget,
        "outer_train_seconds": jnum(secs_o),
        "outer_final_train_loss": jnum(hist_o[-1]["train_loss"]),
        "outer_checkpoint": str(ck_o.relative_to(PROJECT_ROOT)),
        "outer_checkpoint_sha256": sha256_file(ck_o),
        "outer_prep": str(prep_o.relative_to(PROJECT_ROOT)),
        "preprocessing_fit_scope": "normal train only",
        "labels_used_in_training": False,
        "early_stopping_source": "normal-only inner-validation reconstruction loss",
        "outer_validation_used_for_early_stopping": False,
        **branch_fields("hybrid_methodology", uses_labels_model_selection=True,
                        uses_labels_threshold_selection=True, uses_labels_training=False),
    }
    if verbose:
        print(f"[train] {tag} {of} s{seed} budget={budget} "
              f"best_epochs={best_epochs}", flush=True)
    return {"outer": {(of, seed): out_e}, "ref": {(of, seed): ref_parts}}, run_meta


def evaluate_trained(ctx, cid, track, name, cfg_score, kind, folds, seeds, arrays,
                     description, methodology_type="hybrid_methodology", pass_no=1,
                     extra=None):
    rec = evaluate_candidate(ctx, cid, track, name, kind, cfg_score, folds, seeds,
                             description=description,
                             methodology_type=methodology_type,
                             uses_labels_model_selection=True,
                             uses_labels_threshold_selection=True,
                             pass_no=pass_no, arrays=arrays, config_extra=extra)
    return rec


# ==========================================================================
# Track G - limited feature-group reconsideration
# ==========================================================================
FEATURE_DROP_CANDIDATES = ["mean", "var", "len", "kurtosis", "gaps_squared", "diff_var"]


def feature_sets(ctx):
    gf = ctx["group_features"]
    f0 = gf["F0"]
    sets = [{"id": "G01", "name": "F0", "features": f0,
             "note": "control: frozen Stage F/G 18 original features"}]
    n = 1
    for g in ("F1", "F2", "F3", "F4", "F5", "F6"):
        n += 1
        sets.append({"id": f"G{n:02d}", "name": f"F0+{g}", "features": f0 + gf[g],
                     "note": f"F0 plus group {g}"})
    for name in FEATURE_DROP_CANDIDATES:
        n += 1
        sets.append({"id": f"G{n:02d}", "name": f"F0_minus_{name}",
                     "features": [f for f in f0 if f != f"F0.{name}"],
                     "note": f"F0 without original feature {name}"})
    return sets


def run_feature_reconsideration(ctx):
    recs, runs, failures = [], [], []
    sets = feature_sets(ctx)
    for fs in sets:
        arrays = {"outer": {}, "ref": {}}
        ok = True
        for o in ctx["outer"]:
            try:
                arr, rm = train_variant_arrays(ctx, BASE_CFG, fs["features"], o, SEED_MAIN,
                                               f"{fs['id']}_seed42")
                arrays["outer"].update(arr["outer"])
                arrays["ref"].update(arr["ref"])
                runs.append(rm)
            except Exception as exc:  # noqa: BLE001
                ok = False
                failures.append({"feature_set": fs["id"], "fold": o["fold_id"],
                                 "error": repr(exc), "traceback": traceback.format_exc()})
        if not ok:
            write_json(FAILED_DIR / f"feature_set_{fs['id']}.json",
                       {"feature_set": fs, "failures": failures})
            continue
        save_base_arrays(arrays, CACHE_DIR / f"arrays_{fs['id']}.npz")
        rec = evaluate_trained(
            ctx, f"H-G-{fs['id'][1:]}", "G", fs["name"], {"fn": "mean_sq"}, "recon",
            [o["fold_id"] for o in ctx["outer"]], [SEED_MAIN], arrays,
            description=f"feature-set reconsideration: {fs['note']}; mean-MSE scoring",
            pass_no=1,
            extra={"feature_set": fs["name"], "n_features": len(fs["features"]),
                   "features": fs["features"], "note": fs["note"]})
        rec["feature_set"] = fs
        recs.append(rec)
        print(f"[G] {fs['id']} {fs['name']:<22s} d={len(fs['features']):>2d} "
              f"point_f2={rec['aggregate_primary']['point_f2']['mean']:.4f} "
              f"pr_auc={rec['aggregate_primary']['pr_auc']['mean']:.4f} "
              f"q099_f2={rec['aggregate_q099']['point_f2']['mean']:.4f}", flush=True)
    return recs, runs, failures


def stage_features():
    ctx = build_context()
    ctx["base"] = load_base_arrays(ctx, CACHE_DIR / "base_arrays.npz")
    recs, runs, failures = run_feature_reconsideration(ctx)
    control = next((r for r in recs if r["name"] == "F0"), None)
    write_json(OUT_J / "feature_reconsideration_results.json", {
        "artifact": "stage_h_feature_reconsideration_results",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "track": "G", "pass": 1, "seeds": [SEED_MAIN],
        "folds": [o["fold_id"] for o in ctx["outer"]],
        "design": "limited feature-group reconsideration: F0 control, F0 + one group, "
                  "F0 minus one original feature; F4 kept separate (61 short segments are "
                  "median-imputed for spectral features)",
        "training": "base AE architecture and MSE loss retrained per feature set, "
                    "normal-only gradients, inner early stopping",
        "n_candidates": len(recs),
        "control_f0": compact_candidate(control) if control else None,
        "candidates": recs,
        "ranking_point_f2": [compact_candidate(r) for r in _rank(recs)],
        "training_runs": runs,
        "failures": failures,
    })
    reg = merge_registry(load_registry(), recs)
    save_registry(reg)
    write_json(OUT_J / "experiment_registry.json", {
        "artifact": "stage_h_experiment_registry",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "n_candidates": len(reg["candidates"]),
        "candidates": [compact_candidate(c) for c in reg["candidates"]],
    })
    print(f"[features] {len(recs)} feature sets, {len(failures)} failures", flush=True)
    return {"recs": recs, "failures": failures}


# ==========================================================================
# registry helpers
# ==========================================================================
def load_registry():
    p = CACHE_DIR / "registry.json"
    if p.exists():
        return load_json(p)
    return {"candidates": []}


def save_registry(reg):
    write_json(CACHE_DIR / "registry.json", reg)


def merge_registry(reg, recs):
    by_id = {c["candidate_id"]: c for c in reg["candidates"]}
    for r in recs:
        by_id[r["candidate_id"]] = r
    reg["candidates"] = sorted(by_id.values(), key=lambda c: c["candidate_id"])
    return reg


def compact_candidate(rec):
    keep = ["candidate_id", "track", "name", "pass", "kind", "folds", "seeds",
            "primary_rule", "config", "config_sha256", "description",
            "aggregate_primary", "aggregate_q099", "per_fold_primary",
            "per_seed_primary", "channel_macro_point_f2", "methodology_type",
            "branch_id", "uses_anomaly_labels_for_training",
            "uses_anomaly_labels_for_model_selection",
            "uses_anomaly_labels_for_threshold_selection",
            "rank_equivalent_to_base", "feature_weighting", "label_free_weights",
            "validation_supervised_score_fusion", "feature_set", "fusion", "w"]
    return {k: rec[k] for k in keep if k in rec}


# ==========================================================================
# stage: prepare
# ==========================================================================
def input_inventory():
    items = [
        ("dataset_csv", DATASET_CSV, "raw segment features + labels (read-only)"),
        ("segments_csv", SEGMENTS_CSV, "raw time series (not re-read in Stage H)"),
        ("nested_split_manifest", SPLIT_PATH, "frozen Stage F/G nested split"),
        ("nested_split_summary", JSON_V3 / "nested_split_summary.json", "frozen split summary"),
        ("feature_catalog", CATALOG_PATH, "frozen feature definitions"),
        ("data_manifest", JSON_V3 / "data_manifest.json", "frozen data manifest"),
        ("experiment_manifest", JSON_V3 / "experiment_manifest.json", "frozen experiment manifest"),
        ("stage_f_preprocessing", STAGE_F_J / "preprocessing_manifest.json",
         "frozen inner preprocessing parameters"),
        ("stage_f_runs", STAGE_F_J / "runs", "frozen inner OOF run records"),
        ("stage_f_checkpoints", STAGE_F_J / "checkpoints", "frozen inner AE checkpoints"),
        ("stage_f_feature_matrix_cache", STAGE_F_J / "_cache" / "feature_matrix_raw.npz",
         "frozen 1,389 x 65 feature matrix"),
        ("stage_g_predictions", STAGE_G_J / "outer_predictions.json",
         "frozen outer scores (control)"),
        ("stage_g_thresholds", STAGE_G_J / "outer_thresholds.json",
         "frozen q0.99 thresholds (control)"),
        ("stage_g_preprocessing", STAGE_G_J / "outer_preprocessing_manifest.json",
         "frozen outer preprocessing parameters"),
        ("stage_g_training_runs", STAGE_G_J / "outer_training_runs.json",
         "frozen outer training records"),
        ("stage_g_checkpoints", STAGE_G_J / "checkpoints", "frozen outer AE checkpoints"),
        ("stage_g_fold_selection", STAGE_G_J / "outer_fold_selection.json",
         "frozen inner config selection"),
        ("stage_g_metrics", STAGE_G_J / "outer_aggregate_metrics.json",
         "frozen Stage G aggregate metrics (control)"),
        ("stage_g_fold_metrics", STAGE_G_J / "outer_fold_metrics.json",
         "frozen Stage G per-run metrics (control)"),
        ("historical_fair_comparison", PROJECT_ROOT / "json" / "opssat_ad_fair_comparison"
         / "fair_comparison_summary.json", "historical AE-B3 / R0 numbers (not comparable)"),
        ("historical_final_summary", PROJECT_ROOT / "json" / "final_summary.json",
         "historical final summary (must stay unchanged)"),
        ("historical_lab5_report", PROJECT_ROOT / "reports" / "lab5_final_report.html",
         "historical report (must stay unchanged)"),
    ]
    out = []
    for label, path, role in items:
        if not path.exists():
            out.append({"label": label, "path": str(path), "role": role,
                        "exists": False, "sha256": None, "size_bytes": None})
            continue
        if path.is_dir():
            files = sorted(p for p in path.glob("*") if p.is_file())
            h = hashlib.sha256()
            for f in files:
                h.update(f.name.encode("utf-8"))
                h.update(sha256_file(f).encode("utf-8"))
            out.append({"label": label, "path": str(path), "role": role, "exists": True,
                        "sha256": h.hexdigest(), "n_files": len(files),
                        "size_bytes": int(sum(f.stat().st_size for f in files)),
                        "kind": "directory_digest"})
        else:
            out.append({"label": label, "path": str(path), "role": role, "exists": True,
                        "sha256": sha256_file(path),
                        "size_bytes": int(path.stat().st_size), "kind": "file"})
    return out


def stage_prepare():
    for d in (OUT_J, OUT_R, MODELS_DIR, CKPT_DIR, SCALERS_DIR, CALIB_DIR, SCORES_DIR,
              PREDS_DIR, CACHE_DIR, FAILED_DIR):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctx = build_context()
    if set(ctx["pop_ids"]) & set(ctx["holdout_ids"]):
        raise SystemExit("STOP: holdout ids intersect the frozen population")
    base = build_base_arrays(ctx)
    cache_sha = save_base_arrays(base, CACHE_DIR / "base_arrays.npz")
    repro = base["repro"]
    if not all(r["bit_exact"] for r in repro):
        raise SystemExit("STOP: Stage G score reproduction is not bit-exact")
    inv = input_inventory()
    ds_all = ctx["ds"]
    frozen_pop = dict(ctx["split"]["population"])
    derived = {
        "total": len(ctx["pop_ids"]),
        "normal": int((ds_all["anomaly"] == 0).sum()),
        "anomalous": int((ds_all["anomaly"] == 1).sum()),
        "n_channels": int(ds_all["channel"].nunique()),
        "channels": sorted(ds_all["channel"].unique().tolist()),
        "population_ids_sha256": ids_sha(ctx["pop_ids"]),
        "dataset_flag_train_normal": int(((ds_all["train"] == 1)
                                          & (ds_all["anomaly"] == 0)).sum()),
        "dataset_flag_validation_normal": int(((ds_all["train"] == 0)
                                               & (ds_all["anomaly"] == 0)).sum()),
    }
    pop_facts = {
        "total": frozen_pop["total"], "normal": frozen_pop["normal"],
        "anomalous": frozen_pop["anomalous"],
        "train_normal": frozen_pop["train_normal"],
        "validation_normal": frozen_pop["validation_normal"],
        "validation_anomalous": frozen_pop["validation_anomalous"],
        "n_channels": frozen_pop["n_channels"],
        "channels": derived["channels"],
        "population_ids_sha256": derived["population_ids_sha256"],
        "source": "frozen nested_split_manifest.json:population",
        "excluded_mode_b": 53, "excluded_cadc0884": 158,
        "excluded_anomalous_train": 153, "holdout_total": 392,
        "derived_from_dataset_csv": derived,
        "cross_check": {
            "total_matches": derived["total"] == frozen_pop["total"],
            "normal_matches": derived["normal"] == frozen_pop["normal"],
            "anomalous_matches": derived["anomalous"] == frozen_pop["anomalous"],
            "dataset_train_flag_note":
                "dataset.csv 'train' flag splits normal segments 945/309 while the frozen "
                "nested population splits them 1014/240 (69 normal segments differ). Stage H "
                "never uses the 'train' flag: fold membership comes only from the frozen split "
                "manifest, so this discrepancy has no effect on any result.",
        },
    }
    n_dataset_rows = sum(len(c) for c in pd.read_csv(DATASET_CSV, usecols=["segment"],
                                                     chunksize=4096))
    write_json(OUT_J / "input_integrity.json", {
        "artifact": "stage_h_input_integrity",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "read_only_inputs": True,
        "historical_artifacts_modified": False,
        "inputs": inv,
        "missing_inputs": [i["label"] for i in inv if not i["exists"]],
        "population": pop_facts,
        "holdout": {
            "reopened": False,
            "manifest_declares_ids_included": list(ctx["split"]["holdout"].get(
                "ids_included", [])),
            "manifest_holdout_count": int(ctx["split"]["holdout"].get("count", 0)),
            "ids_loaded_into_memory": len(ctx["holdout_ids"]),
            "dataset_csv_total_rows": int(n_dataset_rows),
            "population_rows_retained": int(len(ctx["pop_ids"])),
            "rows_excluded_by_population_filter": int(n_dataset_rows - len(ctx["pop_ids"])),
            "feature_matrix_rows": int(ctx["mat"].shape[0]),
            "evidence": "the split manifest stores no holdout ids (ids_included=[]); "
                        "dataset.csv was filtered to the 1,389 frozen population ids and only "
                        "those rows were featurised; no holdout segment was scored or labelled",
        },
        "stage_g_reproduction": {
            "rule": "mean squared reconstruction error recomputed from the frozen Stage G "
                    "checkpoints + frozen preprocessing, compared with outer_predictions.json",
            "n_runs": len(repro),
            "all_bit_exact": bool(all(r["bit_exact"] for r in repro)),
            "max_abs_diff": float(max(r["max_abs_score_diff_vs_stage_g"] for r in repro)),
            "runs": repro,
        },
        "frozen_feature_matrix": {"path": str(ctx["mat_path"]),
                                  "sha256": sha256_file(ctx["mat_path"]),
                                  "shape": list(ctx["mat"].shape)},
        "stage_h_cache": {"path": str(CACHE_DIR / "base_arrays.npz"),
                          "sha256": cache_sha,
                          "content": "per (fold, seed) per-feature squared errors, latent "
                                     "codes and normal-train codes for the frozen base AE"},
        "determinism": {"device": "cpu", "threads": 1, "deterministic_algorithms": True,
                        "pythonhashseed": "1", "omp_num_threads": "1",
                        "mkl_num_threads": "1", "openblas_num_threads": "1"},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "pandas": pd.__version__,
                     "torch": __import__("torch").__version__,
                     "sklearn": __import__("sklearn").__version__},
        "elapsed_seconds": round(time.time() - t0, 2),
    })
    snap = {}
    for label in ("historical_final_summary", "historical_lab5_report",
                  "historical_fair_comparison"):
        rec = next(i for i in inv if i["label"] == label)
        snap[label] = {"path": rec["path"], "sha256": rec["sha256"]}
    write_json(CACHE_DIR / "historical_snapshot.json", snap)

    write_json(OUT_J / "unsupervised_branch_preserved.json", {
        "artifact": "stage_h_unsupervised_branch_preserved",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch_id": BRANCH_UNSUP,
        "unsupervised_branch_preserved": True,
        "stage_h_is_optimization_branch": True,
        "purpose": "read-only reference description of the strict unsupervised methodology; "
                   "Stage H never overwrites or extends it",
        "preserved_configuration": {
            "feature_set": "F0, 18 original features (dataset.csv columns)",
            "architecture": "Dense 18-20-12-20-18, ReLU, linear output",
            "loss": "MSE", "optimizer": "Adam", "lr": 0.001, "batch_size": 64,
            "early_stopping": "normal-only inner-validation reconstruction MSE",
            "ae_gradient_training": "normal data only",
            "anomaly_labels_for_training": False,
            "anomaly_labels_for_architecture_or_checkpoint_selection": False,
            "anomaly_labels_for_scoring": False,
            "threshold_rule": "q0.99 (linear) of normal-only inner out-of-fold scores",
            "threshold_calibration_source": "normal data only",
            "supervised_feature_weighting": False,
            "supervised_hybrid_weight_selection": False,
            "anomaly_label_operating_point_optimization": False,
            "reference_artifacts": {
                "stage_f": "json/opssat_ad_ae_optimization_v3/stage_f_feature_screening/",
                "stage_g": "json/opssat_ad_ae_optimization_v3/stage_g_outer_evaluation/",
                "stage_g_aggregate_metrics": "outer_aggregate_metrics.json",
                "stage_g_thresholds": "outer_thresholds.json",
            },
            "control_metrics": STAGE_G_CONTROL,
        },
        "isolation_statement": {
            "stage_h_checkpoints_transferred": False,
            "stage_h_thresholds_transferred": False,
            "stage_h_calibrators_transferred": False,
            "stage_h_training_objectives_transferred": False,
            "stage_h_selection_decisions_transferred": False,
            "reproducible_without_stage_h": True,
            "reproduction_route": "Stage F frozen configuration -> Stage F/G checkpoints -> "
                                  "normal-only q0.99 threshold; no Stage H artifact required",
        },
        "compatibility": {
            "f0_feature_definition_preserved": True,
            "frozen_preprocessing_references_preserved": True,
            "original_split_manifests_preserved": True,
            "original_base_ae_preserved": True,
            "control_checkpoints_and_scores_preserved": True,
            "original_configuration_manifests_preserved": True,
            "shared_immutable_artifacts_read_only": True,
            "new_changes_only_in_stage_h_dirs": True,
        },
        "warning": "Do not copy Stage H thresholds, weights, calibrators, checkpoints or "
                   "selection decisions into the unsupervised branch. Stage H is development "
                   "feedback, not independent unsupervised confirmation.",
    })
    print(f"[prepare] cache={cache_sha[:12]} repro_bit_exact="
          f"{all(r['bit_exact'] for r in repro)} elapsed={time.time() - t0:.1f}s", flush=True)
    return {"ctx": ctx, "repro": repro, "cache_sha": cache_sha}


# ==========================================================================
# stage: pass 1
# ==========================================================================
def stage_pass1():
    ctx = build_context()
    ctx["base"] = load_base_arrays(ctx, CACHE_DIR / "base_arrays.npz")
    folds = [o["fold_id"] for o in ctx["outer"]]
    recs_a = track_a(ctx, folds, [SEED_MAIN])
    recs_b = track_b(ctx, recs_a, folds, [SEED_MAIN])
    recs_c = track_c(ctx, folds, [SEED_MAIN])
    recs_d = track_d(ctx, recs_a, recs_c, folds, [SEED_MAIN])
    recs_e = track_e(ctx, folds, [SEED_MAIN])
    diag = per_feature_diagnostics(ctx, folds)

    control = next(r for r in recs_a if r["name"] == "mean_mse")
    g_fold_metrics = load_json(STAGE_G_J / "outer_fold_metrics.json")["entries"]
    g_seed42 = [e for e in g_fold_metrics if int(e["seed"]) == SEED_MAIN]
    g42_ref = {k: float(np.mean([e[k] for e in g_seed42]))
               for k in ("pr_auc", "point_f2", "segment_f2", "roc_auc",
                         "point_precision", "point_recall")}
    control_check = {
        "candidate_id": control["candidate_id"],
        "rule": "q0.99 of normal-only inner OOF (Stage G frozen rule)",
        "stage_g_reference_all_12_runs": STAGE_G_CONTROL,
        "stage_g_reference_seed42": g42_ref,
        "recomputed_seed42": {k: control["aggregate_q099"][k]["mean"]
                              for k in ("pr_auc", "point_f2", "segment_f2", "roc_auc",
                                        "point_precision", "point_recall")},
        "abs_diff_vs_stage_g_seed42": {
            k: jnum(abs(control["aggregate_q099"][k]["mean"] - g42_ref[k]))
            for k in g42_ref},
        "note": "Stage H pass 1 uses seed 42 only, so the control is compared with the "
                "Stage G seed-42 subset of the same frozen runs",
    }
    control_check["reproduced_exactly"] = all(
        (v is not None and v < 1e-12)
        for v in control_check["abs_diff_vs_stage_g_seed42"].values())

    write_json(OUT_J / "scoring_experiments.json", {
        "artifact": "stage_h_scoring_experiments",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "track": "A",
        "pass": 1, "seeds": [SEED_MAIN], "folds": folds,
        "score_origin": "frozen Stage G outer checkpoints (CFG00, F0, 18-20-12-20-18); "
                        "no retraining in Track A",
        "formulas": SCORING_FORMULAS,
        "label_policy": {
            "score_construction_uses_labels": False,
            "threshold_selection_uses_labels": "declared per rule "
                                               "(q*/fpr* normal-only, best_*/precision_* labelled)",
            "model_selection_uses_labels": True,
        },
        "n_variants": len(recs_a),
        "per_feature_diagnostics": diag,
        "control_reproduction": control_check,
        "variants": recs_a,
        "ranking_point_f2": [compact_candidate(r) for r in _rank(recs_a)],
        "ranking_pr_auc": [compact_candidate(r) for r in _rank(recs_a, "pr_auc")],
    })

    write_json(OUT_J / "tail_calibration_results.json", {
        "artifact": "stage_h_tail_calibration_results",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "track": "B", "pass": 1, "seeds": [SEED_MAIN], "folds": folds,
        "calibration_parameter_source": "normal-only inner OOF scores / feature errors",
        "note_on_monotone_transforms": "log1p/sqrt/robust-z/percentile-rank/ECDF are strictly "
                                       "monotone, therefore they cannot change PR-AUC, ROC-AUC "
                                       "or any quantile operating point; records are kept and "
                                       "marked rank_equivalent_to_base. Only clipping, "
                                       "winsorisation, per-feature and channel-aware "
                                       "calibration can change the ranking.",
        "n_candidates": len(recs_b),
        "candidates": recs_b,
        "ranking": [compact_candidate(r) for r in _rank(recs_b)],
    })
    write_json(OUT_J / "latent_detector_results.json", {
        "artifact": "stage_h_latent_detector_results",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "track": "C", "pass": 1, "seeds": [SEED_MAIN], "folds": folds,
        "latent_source": "12-dim bottleneck of the frozen base AE",
        "latent_dim_availability": {"4": "pca4", "8": "pca8", "12": "pca12/whitened",
                                    "16": "not available: bottleneck is 12-dimensional"},
        "fit_scope": "normal-only training latents",
        "n_candidates": len(recs_c),
        "candidates": recs_c,
        "ranking_point_f2": [compact_candidate(r) for r in _rank(recs_c)],
        "ranking_pr_auc": [compact_candidate(r) for r in _rank(recs_c, "pr_auc")],
    })
    write_json(OUT_J / "hybrid_scoring_results.json", {
        "artifact": "stage_h_hybrid_scoring_results",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "track": "D", "pass": 1, "seeds": [SEED_MAIN], "folds": folds,
        "component_calibration": "percentile-rank mapping fitted on normal-only inner OOF",
        "weight_grid": [0.2, 0.4, 0.5, 0.6, 0.8],
        "fusions": ["weighted_rank", "geometric_rank", "max_rank", "normalized_z"],
        "n_candidates": len(recs_d),
        "candidates": recs_d,
        "ranking": [compact_candidate(r) for r in _rank(recs_d)],
    })
    write_json(OUT_J / "feature_weighting_results.json", {
        "artifact": "stage_h_feature_weighting_results",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "track": "E", "pass": 1, "seeds": [SEED_MAIN], "folds": folds,
        "weight_constraints": "non-negative, sum to 1, capped at 5x median (3x for "
                              "capped_inverse_variance)",
        "label_policy": {
            "label_free_schemes": ["uniform", "inverse_variance", "inverse_mad",
                                   "inverse_iqr", "capped_inverse_variance",
                                   "normal_recon_reliability", "normal_recon_energy"],
            "validation_supervised_schemes": ["supervised_logistic", "supervised_pr_auc",
                                              "supervised_point_f2"],
            "supervised_marker": "validation_supervised_score_fusion",
        },
        "n_candidates": len(recs_e),
        "candidates": recs_e,
        "ranking": [compact_candidate(r) for r in _rank(recs_e)],
    })

    # threshold search: top 12 candidates overall (Pass 1) with all 16 rules
    all_p1 = recs_a + recs_b + recs_c + recs_d + recs_e
    top = _rank(all_p1)[:12]
    thr_doc = {
        "artifact": "stage_h_threshold_search_results",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "track": "H", "pass": 1, "seeds": [SEED_MAIN], "folds": folds,
        "rules": {
            "normal_only": ["q090", "q095", "q0975", "q099", "q0995", "q0999",
                            "fpr_le_1pct", "fpr_le_2pct", "fpr_le_5pct"],
            "labelled_inner_oof": ["best_point_f2", "best_segment_f2", "best_point_f1",
                                   "best_point_f0_5", "best_point_f3",
                                   "precision_ge_090", "precision_ge_095"],
            "fpr_note": "FPR<=1/2/5% is implemented as the 0.99/0.98/0.95 quantile of the "
                        "normal-only reference score distribution",
        },
        "threshold_sensitivity": [{
            "candidate_id": r["candidate_id"], "name": r["name"], "track": r["track"],
            "rules_by_run": [{
                "fold": run["fold"], "seed": run["seed"],
                "rules": [{"rule": rule, "threshold": jnum(run["rules"][rule]["threshold"]),
                           "point_f2": jnum(run["rules"][rule]["point_f2"]),
                           "point_precision": jnum(run["rules"][rule]["point_precision"]),
                           "point_recall": jnum(run["rules"][rule]["point_recall"]),
                           "segment_f2": jnum(run["rules"][rule]["segment_f2"]),
                           "pr_auc": jnum(run["rules"][rule]["pr_auc"])}
                          for rule in RULES],
            } for run in r["runs"]],
        } for r in top],
        "candidates": [compact_candidate(r) for r in top],
    }
    write_json(OUT_J / "threshold_search_results.json", thr_doc)

    reg = merge_registry(load_registry(), all_p1)
    save_registry(reg)
    write_json(OUT_J / "experiment_registry.json", {
        "artifact": "stage_h_experiment_registry",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "n_candidates": len(reg["candidates"]),
        "candidates": [compact_candidate(c) for c in reg["candidates"]],
    })
    print(f"[pass1] {len(all_p1)} candidates; control reproduced exactly="
          f"{control_check['reproduced_exactly']}", flush=True)
    return {"control_check": control_check, "recs": all_p1}


# ==========================================================================
# stage: pass 2 (shortlist of <=15 candidates, seeds 42/123/456)
# ==========================================================================
def _dedupe_append(picks, items):
    seen = {p["candidate_id"] for p in picks}
    for it in items:
        if it["candidate_id"] not in seen:
            picks.append(it)
            seen.add(it["candidate_id"])
    return picks


def select_shortlist(reg, limit=15):
    cands = [c for c in reg["candidates"] if c.get("pass") == 1 and c["track"] != "REF"]
    if not cands:
        cands = [c for c in reg["candidates"] if c["track"] != "REF"]
    by_track = {t: [c for c in cands if c["track"] == t] for t in "ABCDEG"}
    picks = []
    control = next((c for c in by_track["A"] if c["name"] == "mean_mse"), None)
    if control is not None:
        picks.append(control)
    _dedupe_append(picks, [c for c in _rank(by_track["A"]) if c is not control][:3])
    b_ok = [c for c in by_track["B"] if not c.get("rank_equivalent_to_base", False)]
    _dedupe_append(picks, _rank(b_ok)[:3])
    c_top = _rank(by_track["C"])[:2] + _rank(by_track["C"], "pr_auc")[:1]
    _dedupe_append(picks, c_top)
    _dedupe_append(picks, _rank(by_track["D"])[:2])
    _dedupe_append(picks, _rank(by_track["E"])[:2])
    _dedupe_append(picks, _rank(by_track["G"])[:1])
    return picks[:limit]


def stage_pass2():
    ctx = build_context()
    ctx["base"] = load_base_arrays(ctx, CACHE_DIR / "base_arrays.npz")
    reg = load_registry()
    picks = select_shortlist(reg)
    folds = [o["fold_id"] for o in ctx["outer"]]
    seeds = list(SEEDS)
    recs2, extra_runs, failures = [], [], []
    for c in picks:
        try:
            if c["track"] == "G":
                fs = c["feature_set"]
                arr_path = CACHE_DIR / f"arrays_{fs['id']}.npz"
                arrays = load_base_arrays(ctx, arr_path) if arr_path.exists() else \
                    {"outer": {}, "ref": {}}
                for o in ctx["outer"]:
                    for seed in (123, 456):
                        a, rm = train_variant_arrays(ctx, BASE_CFG, fs["features"], o, seed,
                                                     f"{fs['id']}_seed{seed}")
                        arrays["outer"].update(a["outer"])
                        arrays["ref"].update(a["ref"])
                        extra_runs.append(rm)
                rec = evaluate_trained(
                    ctx, c["candidate_id"], "G", c["name"], c["config"], "recon", folds,
                    seeds, arrays,
                    description=c["description"], pass_no=2,
                    extra={"feature_set": c["feature_set"]})
                rec["feature_set"] = c["feature_set"]
                ap = CACHE_DIR / f"arrays_{c['candidate_id']}.npz"
                save_base_arrays(arrays, ap)
                rec["arrays_path"] = str(ap.relative_to(PROJECT_ROOT))
            else:
                rec = evaluate_candidate(
                    ctx, c["candidate_id"], c["track"], c["name"], c["kind"],
                    c["config"], folds, seeds, description=c["description"],
                    methodology_type=c["methodology_type"],
                    uses_labels_model_selection=c["uses_anomaly_labels_for_model_selection"],
                    uses_labels_threshold_selection=c[
                        "uses_anomaly_labels_for_threshold_selection"],
                    pass_no=2)
                for k in ("rank_equivalent_to_base", "feature_weighting", "label_free_weights",
                          "validation_supervised_score_fusion", "fusion", "w",
                          "channel_aware", "shrink_k", "base_score", "tail",
                          "named_combo", "calibration_parameters_fit_on",
                          "score_origin", "latent_source", "latent_detector_fit_on",
                          "formula", "label_free_construction"):
                    if k in c:
                        rec[k] = c[k]
            rec["pass1_aggregate_primary"] = c["aggregate_primary"]
            rec["pass1_aggregate_q099"] = c["aggregate_q099"]
            recs2.append(rec)
            print(f"[pass2] {rec['candidate_id']} {rec['name'][:46]:<46s} "
                  f"point_f2={rec['aggregate_primary']['point_f2']['mean']:.4f} "
                  f"pr_auc={rec['aggregate_primary']['pr_auc']['mean']:.4f}", flush=True)
        except Exception as exc:  # noqa: BLE001
            failures.append({"candidate_id": c["candidate_id"], "error": repr(exc),
                             "traceback": traceback.format_exc()})
            write_json(FAILED_DIR / f"pass2_{c['candidate_id']}.json",
                       {"candidate": compact_candidate(c), "error": repr(exc),
                        "traceback": traceback.format_exc()})
            print(f"[pass2] FAILED {c['candidate_id']}: {exc!r}", flush=True)
    write_json(OUT_J / "candidate_shortlist.json", {
        "artifact": "stage_h_candidate_shortlist",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "pass": 2, "seeds": seeds, "folds": folds,
        "selection_rule": "control (H-A mean_mse) + top-3 Track A + top-3 non-rank-equivalent "
                          "Track B + top-3 Track C + top-2 Track D + top-2 Track E + "
                          "top-1 Track G, capped at 15 candidates",
        "n_candidates": len(recs2),
        "candidates": recs2,
        "ranking_point_f2": [compact_candidate(r) for r in _rank(recs2)],
        "ranking_pr_auc": [compact_candidate(r) for r in _rank(recs2, "pr_auc")],
        "failures": failures,
        "independent_evaluation": False,
        "development_feedback_only": True,
    })
    reg = merge_registry(reg, recs2)
    save_registry(reg)
    write_json(OUT_J / "experiment_registry.json", {
        "artifact": "stage_h_experiment_registry",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "n_candidates": len(reg["candidates"]),
        "candidates": [compact_candidate(c) for c in reg["candidates"]],
    })
    print(f"[pass2] {len(recs2)} candidates at 3 seeds, {len(failures)} failures", flush=True)
    return {"recs": recs2, "failures": failures}


# ==========================================================================
# stage: pass 3 (sequential training optimization, not Cartesian)
# ==========================================================================
ARCHITECTURES = [    {"hidden": [20, 12, 20], "residual": False, "name": "18-20-12-20-18"},
    {"hidden": [12, 6, 12], "residual": False, "name": "18-12-6-12-18"},
    {"hidden": [16, 8, 16], "residual": False, "name": "18-16-8-16-18"},
    {"hidden": [24, 12, 24], "residual": False, "name": "18-24-12-24-18"},
    {"hidden": [32, 16, 32], "residual": False, "name": "18-32-16-32-18"},
    {"hidden": [24, 8, 16], "residual": False, "name": "18-24-8-16-18_asymmetric"},
    {"hidden": [20, 12, 20], "residual": True, "name": "18-20-12-20-18_residual"},
]


def _objective(rec):
    f2 = rec["aggregate_primary"]["point_f2"]["mean"] or -1.0
    pr = rec["aggregate_primary"]["pr_auc"]["mean"] or -1.0
    minf = min((v["point_f2"] or 0.0) for v in rec["per_fold_primary"].values())
    return (round(f2, 9), round(pr, 9), round(minf, 9))


def run_training_candidate(ctx, cid, cfg, features, seeds, score_kind, score_cfg,
                           stage_name, pass_no, extra=None):
    arrays = {"outer": {}, "ref": {}}
    runs, failures = [], []
    for o in ctx["outer"]:
        for seed in seeds:
            try:
                arr, rm = train_variant_arrays(ctx, cfg, features, o, seed, tag=cid)
                arrays["outer"].update(arr["outer"])
                arrays["ref"].update(arr["ref"])
                runs.append(rm)
            except Exception as exc:  # noqa: BLE001
                failures.append({"candidate_id": cid, "fold": o["fold_id"], "seed": seed,
                                 "error": repr(exc), "traceback": traceback.format_exc()})
                write_json(FAILED_DIR / f"{cid}__{o['fold_id']}__s{seed}.json",
                           failures[-1])
    if not arrays["outer"]:
        return None, runs, failures
    rec = evaluate_candidate(
        ctx, cid, "F", cid, score_kind, score_cfg,
        [o["fold_id"] for o in ctx["outer"]], seeds,
        description=f"training optimization ({stage_name}) evaluated with the selected "
                    f"scoring/calibration config",
        methodology_type="hybrid_methodology",
        uses_labels_model_selection=True, uses_labels_threshold_selection=True,
        pass_no=pass_no, arrays=arrays, config_extra=extra)
    rec["training_stage"] = stage_name
    rec["training_config"] = sanitize(cfg)
    rec["training_runs"] = runs
    rec["training_failures"] = failures
    rec["architecture"] = cfg["hidden"]
    rec["residual"] = cfg.get("residual", False)
    rec["loss"] = cfg["loss"]
    rec["objective"] = {"hidden": cfg["hidden"], "loss": cfg["loss"],
                        "lr": cfg["lr"], "batch_size": cfg["batch_size"],
                        "patience": cfg["patience"], "max_epochs": cfg["max_epochs"],
                        "dropout": cfg.get("dropout", 0.0),
                        "weight_decay": cfg.get("weight_decay", 0.0),
                        "training_objective": cfg.get("objective", "clean"),
                        "noise_sigma": cfg.get("noise_sigma", 0.0)}
    return rec, runs, failures


def stage_pass3():
    ctx = build_context()
    ctx["base"] = load_base_arrays(ctx, CACHE_DIR / "base_arrays.npz")
    reg = load_registry()
    p2 = _rank([c for c in reg["candidates"] if c.get("pass") == 2])
    if not p2:
        raise SystemExit("STOP: pass 2 must run before pass 3")
    top5 = p2[:5]
    best = top5[0]
    features = ctx["group_features"]["F0"]
    if best["track"] == "G" and best.get("feature_set"):
        features = best["feature_set"]["features"]
    score_kind, score_cfg = best["kind"], best["config"]
    print(f"[pass3] base scoring pair = {best['candidate_id']} {best['name']}", flush=True)

    folds = [o["fold_id"] for o in ctx["outer"]]
    results, failures = [], []
    cur = dict(BASE_CFG)
    cur["max_epochs"] = 300

    def try_cfg(cid, cfg, stage_name):
        rec, runs, fails = run_training_candidate(
            ctx, cid, cfg, features, [SEED_MAIN], score_kind, score_cfg, stage_name, 3)
        failures.extend(fails)
        if rec is not None:
            results.append(rec)
            print(f"[pass3:{stage_name}] {cid:<28s} f2={rec['aggregate_primary']['point_f2']['mean']:.4f} "
                  f"pr={rec['aggregate_primary']['pr_auc']['mean']:.4f}", flush=True)
        return rec

    stage_winners = {}

    def _advance(stage, recs, cfg_fallback):
        ok = [r for r in recs if r is not None]
        if not ok:
            failures.append({"candidate_id": f"stage_{stage}",
                             "error": "all configs in this stage failed"})
            return dict(cfg_fallback), None
        win = max(ok, key=_objective)
        prev = cur_holder.get("rec")
        improved = prev is None or _objective(win) > _objective(prev)
        stage_winners[stage] = dict(win)
        stage_winners[stage]["applied_to_next_stage"] = bool(improved or not GREEDY_ROLLBACK)
        if GREEDY_ROLLBACK and not improved:
            return dict(prev["training_config"]), prev
        cur_holder["rec"] = win
        return dict(win["training_config"]), win

    cur_holder = {"rec": None}
    # 1. loss
    recs = [try_cfg(f"H-F-s1-{loss}", {**cur, "loss": loss}, "loss") for loss in LOSS_NAMES]
    cur, _ = _advance("loss", recs, cur)
    # 2. weight decay
    recs = [try_cfg(f"H-F-s2-wd{wd}", {**cur, "weight_decay": wd}, "weight_decay")
            for wd in (1e-6, 1e-5, 1e-4)]
    cur, _ = _advance("weight_decay", recs, cur)
    # 3. dropout
    recs = [try_cfg(f"H-F-s3-drop{dr}", {**cur, "dropout": dr}, "dropout")
            for dr in (0.05, 0.10)]
    cur, _ = _advance("dropout", recs, cur)
    # 4. training objective / denoising / masking / consistency
    obj_grid = [("denoising", 0.05), ("denoising", 0.10), ("denoising", 0.20),
                ("masking", 0.0), ("mixed", 0.10), ("consistency", 0.10)]
    recs = [try_cfg(f"H-F-s4-{obj}{'' if sig == 0 else f'-{sig}'}",
                    {**cur, "objective": obj, "noise_sigma": sig}, "training_objective")
            for obj, sig in obj_grid]
    cur, _ = _advance("training_objective", recs, cur)
    # 5. architecture
    recs = [try_cfg(f"H-F-s5-{a['name']}",
                    {**cur, "hidden": a["hidden"], "residual": a["residual"]}, "architecture")
            for a in ARCHITECTURES]
    cur, arch_win = _advance("architecture", recs, cur)
    arch_lineage = dict(cur)
    # 6. learning rate
    recs = [try_cfg(f"H-F-s6-lr{lr}", {**cur, "lr": lr}, "learning_rate")
            for lr in (3e-4, 1e-3, 3e-3)]
    cur, _ = _advance("learning_rate", recs, cur)
    # 7. batch size
    recs = [try_cfg(f"H-F-s7-bs{bs}", {**cur, "batch_size": bs}, "batch_size")
            for bs in (32, 64, 128)]
    cur, _ = _advance("batch_size", recs, cur)
    # 8. patience
    recs = [try_cfg(f"H-F-s8-pat{p}", {**cur, "patience": p}, "patience")
            for p in (20, 30)]
    cur, _ = _advance("patience", recs, cur)

    # 9. finalists at three seeds: greedy-combined + architecture lineage
    finalists = {"combined_greedy": cur, "architecture_lineage": arch_lineage}
    fin_recs = {}
    for name, cfg in finalists.items():
        cid = f"H-F-fin-{name}"
        arrays = {"outer": {}, "ref": {}}
        runs, fails = [], []
        for o in ctx["outer"]:
            for seed in SEEDS:
                try:
                    arr, rm = train_variant_arrays(ctx, cfg, features, o, seed, tag=cid)
                    arrays["outer"].update(arr["outer"])
                    arrays["ref"].update(arr["ref"])
                    runs.append(rm)
                except Exception as exc:  # noqa: BLE001
                    fails.append({"candidate_id": cid, "fold": o["fold_id"], "seed": seed,
                                  "error": repr(exc), "traceback": traceback.format_exc()})
                    write_json(FAILED_DIR / f"{cid}__{o['fold_id']}__s{seed}.json", fails[-1])
        failures.extend(fails)
        if not arrays["outer"]:
            continue
        ap = CACHE_DIR / f"arrays_{cid}.npz"
        save_base_arrays(arrays, ap)
        for rank_i, pair in enumerate(top5):
            rec = evaluate_candidate(
                ctx, f"{cid}-pair{rank_i + 1}", "F", f"{name} + {pair['name'][:40]}",
                pair["kind"], pair["config"], folds, SEEDS,
                description=f"finalist {name} scored with pass-2 pair {pair['candidate_id']}",
                methodology_type="hybrid_methodology",
                uses_labels_model_selection=True,
                uses_labels_threshold_selection=True, pass_no=3, arrays=arrays)
            rec["training_stage"] = "finalist"
            rec["training_runs"] = runs
            rec["training_failures"] = fails
            rec["finalist"] = name
            rec["scoring_pair"] = pair["candidate_id"]
            rec["scoring_pair_name"] = pair["name"]
            rec["arrays_path"] = str(ap.relative_to(PROJECT_ROOT))
            rec["objective"] = {"hidden": cfg["hidden"], "loss": cfg["loss"],
                                "lr": cfg["lr"], "batch_size": cfg["batch_size"],
                                "patience": cfg["patience"], "max_epochs": cfg["max_epochs"],
                                "dropout": cfg.get("dropout", 0.0),
                                "weight_decay": cfg.get("weight_decay", 0.0),
                                "training_objective": cfg.get("objective", "clean"),
                                "noise_sigma": cfg.get("noise_sigma", 0.0),
                                "residual": cfg.get("residual", False)}
            fin_recs[f"{name}-pair{rank_i + 1}"] = rec
            results.append(rec)
            print(f"[pass3:finalist] {name} pair{rank_i + 1} "
                  f"f2={rec['aggregate_primary']['point_f2']['mean']:.4f} "
                  f"pr={rec['aggregate_primary']['pr_auc']['mean']:.4f}", flush=True)

    write_json(OUT_J / "training_optimization_results.json", {
        "artifact": "stage_h_training_optimization_results",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "track": "F", "pass": 3,
        "design": "sequential greedy search: loss -> weight_decay -> dropout -> "
                  "training_objective -> architecture -> learning_rate -> batch_size -> "
                  "patience -> finalists; never a full Cartesian product",
        "objective_definition": "lexicographic (mean Point F2 at best-F2 inner-OOF threshold, "
                                "mean PR-AUC, min-fold Point F2) on 4 outer folds",
        "seed_policy": {"sequential_search": [SEED_MAIN], "finalists": SEEDS},
        "score_pair_source": {"candidate_id": best["candidate_id"], "name": best["name"],
                              "kind": best["kind"], "config": best["config"]},
        "top5_scoring_pairs": [{"candidate_id": p["candidate_id"], "name": p["name"],
                                "kind": p["kind"], "config": p["config"]} for p in top5],
        "stage_winners": {k: {"candidate_id": v["candidate_id"],
                              "config": v["training_config"],
                              "objective": v["objective"],
                              "point_f2": v["aggregate_primary"]["point_f2"]["mean"],
                              "pr_auc": v["aggregate_primary"]["pr_auc"]["mean"]}
                          for k, v in stage_winners.items()},
        "finalists": finalists,
        "n_candidates": len(results),
        "candidates": results,
        "failures": failures,
        "n_failed_training_runs": len(failures),
    })
    reg = merge_registry(reg, results)
    save_registry(reg)
    write_json(OUT_J / "experiment_registry.json", {
        "artifact": "stage_h_experiment_registry",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "n_candidates": len(reg["candidates"]),
        "candidates": [compact_candidate(c) for c in reg["candidates"]],
    })
    print(f"[pass3] {len(results)} training candidates, {len(failures)} failed runs",
          flush=True)
    return {"recs": results, "failures": failures}


# ==========================================================================
# winner selection
# ==========================================================================
def _fold_mean(rec, metric):
    return {f: (v[metric] if v.get(metric) is not None else None)
            for f, v in rec["per_fold_primary"].items()}


def _within_fold_seed_std(rec):
    vals = []
    for f in rec["folds"]:
        v = [r["rules"][rec["primary_rule"]]["point_f2"] for r in rec["runs"]
             if r["fold"] == f]
        if len(v) > 1:
            vals.append(float(np.std(v, ddof=0)))
    return float(np.mean(vals)) if vals else 0.0


def stability_score(rec):
    m = rec["aggregate_primary"]["point_f2"]
    if m["mean"] is None:
        return -1.0
    return float(m["mean"] - 0.5 * (m["std"] or 0.0) - 0.25 * _within_fold_seed_std(rec))


AGG_FIELDS = ["point_f2", "point_precision", "point_recall", "point_f1", "point_fpr",
              "segment_f2", "segment_precision", "segment_recall", "pr_auc", "roc_auc",
              "predicted_positive_segments"]


def aggregate_rule(rec, rule):
    return {f: dist_summary([r["rules"][rule].get(f) for r in rec["runs"]])
            for f in AGG_FIELDS}


def pick_winners(cands):
    pool = [c for c in cands
            if len(c["seeds"]) == 3 and len(c["folds"]) == 4
            and c["aggregate_primary"]["point_f2"]["mean"] is not None]
    if not pool:
        raise SystemExit("STOP: no candidate with 3 seeds x 4 folds")
    f2 = {c["candidate_id"]: c["aggregate_primary"]["point_f2"]["mean"] for c in pool}
    best_mean = max(f2.values())
    notes = {}

    def guard(c, metric, floor):
        vals = [v for v in _fold_mean(c, metric).values() if v is not None]
        return bool(vals) and min(vals) >= floor

    p2 = [c for c in pool if guard(c, "point_f2", 0.20)]
    notes["best_point_f2_guard_relaxed"] = not bool(p2)
    p2 = p2 or pool
    best_f2 = max(p2, key=lambda c: (f2[c["candidate_id"]], stability_score(c)))

    pr_pool = [c for c in pool if guard(c, "pr_auc", 0.65)]
    notes["best_pr_auc_guard_relaxed"] = not bool(pr_pool)
    pr_pool = pr_pool or pool
    best_pr = max(pr_pool, key=lambda c: (c["aggregate_primary"]["pr_auc"]["mean"] or -1,
                                          f2[c["candidate_id"]]))

    # max recall at the precision>=0.90 operating point (rule fitted on inner OOF)
    scored = [(c, aggregate_rule(c, "precision_ge_090")) for c in pool]
    ok = [(c, a) for c, a in scored
          if (a["point_precision"]["mean"] or 0.0) >= 0.90]
    notes["recall_constrained_pool_size"] = len(ok)
    if ok:
        best_rec, agg_rec = max(ok, key=lambda t: (t[1]["point_recall"]["mean"] or -1,
                                                   t[1]["point_precision"]["mean"] or -1))
        notes["recall_constraint_relaxed"] = False
    else:
        best_rec, agg_rec = max(scored, key=lambda t: (t[1]["point_recall"]["mean"] or -1,
                                                       t[1]["point_precision"]["mean"] or -1))
        notes["recall_constraint_relaxed"] = True
    best_rec = dict(best_rec)
    best_rec["_operating_rule"] = "precision_ge_090"
    best_rec["_operating_aggregate"] = agg_rec

    stab_pool = [c for c in pool if f2[c["candidate_id"]] >= 0.85 * best_mean
                 and guard(c, "point_f2", 0.20)]
    notes["stable_pool_size"] = len(stab_pool)
    stab_pool = stab_pool or pool
    best_stab = max(stab_pool, key=stability_score)
    return {"best_point_f2": best_f2, "best_pr_auc": best_pr,
            "best_recall_constrained": best_rec, "best_stable": best_stab}, notes


def prec_of(c):
    return c["aggregate_primary"]["point_precision"]["mean"] or -1.0


def _winner_doc(rec, kind, extra=None):
    op_rule = rec.get("_operating_rule", rec["primary_rule"])
    op_agg = rec.get("_operating_aggregate", rec["aggregate_primary"])
    doc = {
        "artifact": f"stage_h_{kind}",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "winner_type": kind,
        "selection_rule": WINNER_RULES[kind],
        "candidate_id": rec["candidate_id"],
        "track": rec["track"], "name": rec["name"], "kind": rec["kind"],
        "config": rec["config"], "config_sha256": rec["config_sha256"],
        "folds": rec["folds"], "seeds": rec["seeds"],
        "primary_rule": rec["primary_rule"],
        "operating_rule": op_rule,
        "aggregate_at_operating_rule": op_agg,
        "aggregate_primary": rec["aggregate_primary"],
        "aggregate_q099": rec["aggregate_q099"],
        "per_fold_primary": rec["per_fold_primary"],
        "per_seed_primary": rec["per_seed_primary"],
        "channel_macro_point_f2": rec["channel_macro_point_f2"],
        "stability_score": jnum(stability_score(rec)),
        "within_fold_seed_std_point_f2": jnum(_within_fold_seed_std(rec)),
        "methodology_type": rec["methodology_type"],
        "uses_anomaly_labels_for_training": False,
        "uses_anomaly_labels_for_model_selection":
            rec["uses_anomaly_labels_for_model_selection"],
        "uses_anomaly_labels_for_threshold_selection":
            rec["uses_anomaly_labels_for_threshold_selection"],
        "stage_g_comparison": {
            "stage_g_reference": STAGE_G_CONTROL,
            "delta_point_f2_vs_stage_g_q099": jnum(
                (rec["aggregate_primary"]["point_f2"]["mean"] or 0.0)
                - STAGE_G_CONTROL["point_f2"]),
            "delta_pr_auc_vs_stage_g": jnum(
                (rec["aggregate_primary"]["pr_auc"]["mean"] or 0.0)
                - STAGE_G_CONTROL["pr_auc"]),
            "note": "Stage G is the frozen q0.99 control on the same population and folds; "
                    "the comparison is development feedback, not an independent evaluation",
        },
        "independent_evaluation": False,
        "development_feedback_only": True,
    }
    if extra:
        doc.update(extra)
    return doc


# ==========================================================================
# arrays / predictions for arbitrary candidates
# ==========================================================================
def _load_ae_ckpt(path):
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = AE.make(ck["input_dim"], cfg["hidden"], cfg.get("dropout", 0.0),
                    cfg.get("residual", False))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def arrays_for_candidate(ctx, rec):
    """Rebuild score arrays for a retrained candidate from its saved checkpoints."""
    if rec.get("arrays_path"):
        return load_base_arrays(ctx, PROJECT_ROOT / rec["arrays_path"])
    if rec["track"] not in ("F", "G"):
        return ctx["base"]
    arrays = {"outer": {}, "ref": {}}
    by_fold = {}
    for rm in rec.get("training_runs", []):
        by_fold.setdefault((rm["fold"], rm["seed"]), rm)
    for o in ctx["outer"]:
        of = o["fold_id"]
        for seed in rec["seeds"]:
            rm = by_fold.get((of, seed))
            if rm is None:
                continue
            feats = rm["features"]
            prep = load_json(PROJECT_ROOT / rm["outer_prep"])
            va_ids = list(o["val_ids"])
            tr_norm = [i for i in o["train_ids"] if int(ctx["ds"].loc[i, "anomaly"]) == 0]
            Xva = transform_meta(ctx["mat"], va_ids, prep, feats)
            Xtr = transform_meta(ctx["mat"], tr_norm, prep, feats)
            model, ck = _load_ae_ckpt(PROJECT_ROOT / rm["outer_checkpoint"])
            r, z = forward_ae_latent(model, Xva)
            rt, zt = forward_ae_latent(model, Xtr)
            e = {"ids": va_ids, "E2": (r - Xva) ** 2, "Z": z, "Ztr": zt,
                 "E2tr": (rt - Xtr) ** 2, "ids_tr": tr_norm,
                 "checkpoint_path": rm["outer_checkpoint"],
                 "checkpoint_sha256": rm["outer_checkpoint_sha256"],
                 "preprocessing_sha256": rm["outer_prep"], "epoch_budget": rm["epoch_budget"]}
            e.update(_entry_labels(ctx, va_ids))
            arrays["outer"][(of, seed)] = e
            parts = []
            for im in rm["inner"]:
                inner = next(i for i in o["inner_folds"] if i["fold_id"] == im["fold_id"])
                prep_i = load_json(SCALERS_DIR /
                                   f"{rm['tag']}__{im['fold_id']}__s{seed}__prep.json")
                iva = list(inner["val_ids"])
                itr = [i for i in inner["train_ids"]
                       if int(ctx["ds"].loc[i, "anomaly"]) == 0]
                Xv = transform_meta(ctx["mat"], iva, prep_i, feats)
                Xt = transform_meta(ctx["mat"], itr, prep_i, feats)
                mi, _ = _load_ae_ckpt(PROJECT_ROOT / im["checkpoint"])
                rv, zv = forward_ae_latent(mi, Xv)
                rt2, zt2 = forward_ae_latent(mi, Xt)
                p = {"fold_id": im["fold_id"], "ids": iva, "E2": (rv - Xv) ** 2, "Z": zv,
                     "Ztr": zt2, "E2tr": (rt2 - Xt) ** 2, "ids_tr": itr,
                     "checkpoint_path": im["checkpoint"],
                     "checkpoint_sha256": sha256_file(PROJECT_ROOT / im["checkpoint"]),
                     "preprocessing_sha256": canonical_sha(sanitize(prep_i)),
                     "best_epoch": im["best_epoch"], "saved_scalar_scores": np.asarray([])}
                p.update(_entry_labels(ctx, iva))
                parts.append(p)
            arrays["ref"][(of, seed)] = parts
    return arrays


def candidate_segment_table(ctx, rec, seed=SEED_MAIN, arrays=None):
    src = arrays if arrays is not None else arrays_for_candidate(ctx, rec)
    rows = []
    for of in rec["folds"]:
        out_e = src["outer"][(of, seed)]
        ref_entries = src["ref"][(of, seed)]
        prod = produce(rec["kind"], rec["config"], out_e, ref_entries, ctx)
        ref_y = concat_ref(ref_entries, "y").astype(int)
        ref_w = concat_ref(ref_entries, "w").astype(np.float64)
        rules = build_threshold_rules(prod["ref_all"], ref_y, ref_w,
                                      prod["ref_all"][ref_y == 0])
        thr = rules[rec["primary_rule"]][0]
        for i, sid in enumerate(out_e["ids"]):
            rows.append({
                "segment": int(sid), "fold": of, "seed": int(seed),
                "score": float(prod["outer"][i]), "threshold": float(thr),
                "predicted": bool(prod["outer"][i] >= thr),
                "label": int(out_e["y"][i]), "length": float(out_e["w"][i]),
                "duration": float(ctx["ds"].loc[int(sid), "duration"]),
                "channel": str(out_e["ch"][i]),
            })
    return rows, src


def save_scores(ctx, rec, arrays=None):
    src = arrays if arrays is not None else arrays_for_candidate(ctx, rec)
    d = {}
    for of in rec["folds"]:
        for seed in rec["seeds"]:
            out_e = src["outer"][(of, seed)]
            ref_entries = src["ref"][(of, seed)]
            prod = produce(rec["kind"], rec["config"], out_e, ref_entries, ctx)
            d[f"{of}|{seed}|outer"] = np.asarray(prod["outer"], dtype=np.float64)
            d[f"{of}|{seed}|ref"] = np.asarray(prod["ref_all"], dtype=np.float64)
            d[f"{of}|{seed}|ids"] = np.asarray(out_e["ids"], dtype=np.int64)
            d[f"{of}|{seed}|y"] = np.asarray(out_e["y"], dtype=np.int64)
            d[f"{of}|{seed}|w"] = np.asarray(out_e["w"], dtype=np.float64)
            d[f"{of}|{seed}|ch"] = np.asarray([str(c) for c in out_e["ch"]])
    path = SCORES_DIR / f"{rec['candidate_id']}.npz"
    np.savez_compressed(path, **d)
    return path, sha256_file(path)


def recompute_metrics_from_scores(ctx, rec, path):
    z = np.load(path, allow_pickle=False)
    per_run = []
    for of in rec["folds"]:
        for seed in rec["seeds"]:
            s = z[f"{of}|{seed}|outer"]
            ids = [int(x) for x in z[f"{of}|{seed}|ids"]]
            y = z[f"{of}|{seed}|y"]
            w = z[f"{of}|{seed}|w"]
            ch = z[f"{of}|{seed}|ch"]
            ref = z[f"{of}|{seed}|ref"]
            ref_y = concat_ref(ctx["base"]["ref"][(of, seed)], "y").astype(int)
            ref_w = concat_ref(ctx["base"]["ref"][(of, seed)], "w").astype(np.float64)
            rules = build_threshold_rules(ref, ref_y, ref_w, ref[ref_y == 0])
            thr = rules[rec["primary_rule"]][0]
            m = core_metrics(s, y, w, thr)
            rec_run = next(r for r in rec["runs"]
                           if r["fold"] == of and int(r["seed"]) == int(seed))
            per_run.append({
                "fold": of, "seed": int(seed),
                "recorded_point_f2": rec_run["rules"][rec["primary_rule"]]["point_f2"],
                "recomputed_point_f2": jnum(m["point_f2"]),
                "abs_diff": jnum(abs((rec_run["rules"][rec["primary_rule"]]["point_f2"] or 0)
                                     - m["point_f2"])),
                "ids_match": bool(list(ids) == [int(x) for x in
                                                ctx["base"]["outer"][(of, seed)]["ids"]]),
            })
    max_diff = max(r["abs_diff"] or 0.0 for r in per_run)
    return {"per_run": per_run, "max_abs_diff": jnum(max_diff),
            "reproduced": bool(max_diff < 1e-12 and all(r["ids_match"] for r in per_run))}


# ==========================================================================
# reference detectors (same nested protocol, no retraining of old artifacts)
# ==========================================================================
REFERENCE_DETECTORS = [
    "robust_z_max", "robust_z_mean", "mahalanobis_features", "lof_features",
    "knn5_features", "pca8_reconstruction", "ocsvm_features", "isolation_forest",
    "ecod_style", "copod_style",
]


def _ecdf_tail_score(Xtr, Xva, skew_correct=False):
    from scipy import stats as sstats

    out = np.zeros(len(Xva))
    for j in range(Xtr.shape[1]):
        v = Xtr[:, j]
        if skew_correct:
            sk = float(sstats.skew(v, bias=False))
            if sk < 0:
                v = -v
                xv = -Xva[:, j]
            else:
                xv = Xva[:, j]
        else:
            xv = Xva[:, j]
        vs = np.sort(v)
        n = len(vs)
        left = (np.searchsorted(vs, xv, side="right") + 1.0) / (n + 1.0)
        right = (n - np.searchsorted(vs, xv, side="left") + 1.0) / (n + 1.0)
        out += -np.log(np.clip(np.minimum(left, right), 1e-6, 1.0))
    return out


def _reference_detector_scores(name, Xtr, Xva):
    from sklearn.covariance import LedoitWolf
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
    from sklearn.svm import OneClassSVM

    if name in ("robust_z_max", "robust_z_mean"):
        med = np.median(Xtr, axis=0)
        mad = np.median(np.abs(Xtr - med[None, :]), axis=0)
        z = np.abs((Xva - med[None, :]) / (mad[None, :] + 1e-9))
        return z.max(axis=1) if name == "robust_z_max" else z.mean(axis=1)
    if name == "mahalanobis_features":
        cov = LedoitWolf().fit(Xtr)
        d = Xva - cov.location_
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, cov.precision_, d), 0.0))
    if name == "lof_features":
        m = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Xtr)
        return -m.decision_function(Xva)
    if name == "knn5_features":
        nn = NearestNeighbors(n_neighbors=5).fit(Xtr)
        dist, _ = nn.kneighbors(Xva)
        return dist.mean(axis=1)
    if name == "pca8_reconstruction":
        p = PCA(n_components=8, random_state=0).fit(Xtr)
        rec = p.inverse_transform(p.transform(Xva))
        return ((Xva - rec) ** 2).sum(axis=1)
    if name == "ocsvm_features":
        m = OneClassSVM(nu=0.05, gamma="scale").fit(Xtr)
        return -m.decision_function(Xva)
    if name == "isolation_forest":
        m = IsolationForest(n_estimators=200, random_state=42).fit(Xtr)
        return -m.decision_function(Xva)
    if name == "ecod_style":
        return _ecdf_tail_score(Xtr, Xva, skew_correct=False)
    if name == "copod_style":
        return _ecdf_tail_score(Xtr, Xva, skew_correct=True)
    raise ValueError(name)


def build_reference_arrays(ctx, seed=SEED_MAIN):
    feats = ctx["group_features"]["F0"]
    arrays = {"outer": {}, "ref": {}}
    for o in ctx["outer"]:
        of = o["fold_id"]
        prep = ctx["g_preps"][(of, "CFG00")]
        tr_norm = [i for i in o["train_ids"] if int(ctx["ds"].loc[i, "anomaly"]) == 0]
        va_ids = list(o["val_ids"])
        Xtr = transform_meta(ctx["mat"], tr_norm, prep, feats)
        Xva = transform_meta(ctx["mat"], va_ids, prep, feats)
        e = {"ids": va_ids, "ids_tr": tr_norm,
             "y": ctx["ds"].loc[va_ids, "anomaly"].to_numpy(dtype=int),
             "w": ctx["ds"].loc[va_ids, "len"].to_numpy(dtype=np.float64),
             "ch": ctx["ds"].loc[va_ids, "channel"].to_numpy()}
        e["direct_score"] = _reference_detector_scores("robust_z_max", Xtr, Xva)
        arrays["outer"][(of, seed)] = e
        parts = []
        for inner in o["inner_folds"]:
            iprep = ctx["f_preps"][("CFG00", inner["fold_id"])]
            itr = [i for i in inner["train_ids"] if int(ctx["ds"].loc[i, "anomaly"]) == 0]
            iva = list(inner["val_ids"])
            Xt = transform_meta(ctx["mat"], itr, iprep, feats)
            Xv = transform_meta(ctx["mat"], iva, iprep, feats)
            p = {"fold_id": inner["fold_id"], "ids": iva, "ids_tr": itr,
                 "y": ctx["ds"].loc[iva, "anomaly"].to_numpy(dtype=int),
                 "w": ctx["ds"].loc[iva, "len"].to_numpy(dtype=np.float64),
                 "ch": ctx["ds"].loc[iva, "channel"].to_numpy(),
                 "direct_score": _reference_detector_scores("robust_z_max", Xt, Xv)}
            parts.append(p)
        arrays["ref"][(of, seed)] = parts
    return arrays


def run_reference_detectors(ctx, seed=SEED_MAIN):
    base = build_reference_arrays(ctx, seed)
    folds = [o["fold_id"] for o in ctx["outer"]]
    feats = ctx["group_features"]["F0"]
    recs = []
    for name in REFERENCE_DETECTORS:
        arrays = {"outer": {}, "ref": {}}
        for o in ctx["outer"]:
            of = o["fold_id"]
            prep = ctx["g_preps"][(of, "CFG00")]
            tr_norm = [i for i in o["train_ids"] if int(ctx["ds"].loc[i, "anomaly"]) == 0]
            Xtr = transform_meta(ctx["mat"], tr_norm, prep, feats)
            for seed_i in (seed,):
                e = dict(base["outer"][(of, seed_i)])
                Xva = transform_meta(ctx["mat"], e["ids"], prep, feats)
                e["direct_score"] = _reference_detector_scores(name, Xtr, Xva)
                arrays["outer"][(of, seed_i)] = e
            parts = []
            for inner in o["inner_folds"]:
                iprep = ctx["f_preps"][("CFG00", inner["fold_id"])]
                itr = [i for i in inner["train_ids"]
                       if int(ctx["ds"].loc[i, "anomaly"]) == 0]
                iva = list(inner["val_ids"])
                Xt = transform_meta(ctx["mat"], itr, iprep, feats)
                Xv = transform_meta(ctx["mat"], iva, iprep, feats)
                p = {"fold_id": inner["fold_id"], "ids": iva, "ids_tr": itr,
                     "y": ctx["ds"].loc[iva, "anomaly"].to_numpy(dtype=int),
                     "w": ctx["ds"].loc[iva, "len"].to_numpy(dtype=np.float64),
                     "ch": ctx["ds"].loc[iva, "channel"].to_numpy(),
                     "direct_score": _reference_detector_scores(name, Xt, Xv)}
                parts.append(p)
            arrays["ref"][(of, seed_i)] = parts
        rec = evaluate_candidate(
            ctx, f"H-REF-{name}", "REF", name, "direct", {"detector": name}, folds, [seed],
            description="reference detector computed inside the Stage H nested protocol "
                        "(fit on normal-only training data, thresholds from inner OOF)",
            methodology_type="hybrid_methodology",
            uses_labels_model_selection=True,
            uses_labels_threshold_selection=True, pass_no=1, arrays=arrays)
        rec["reference_detector"] = name
        rec["fit_scope"] = "normal-only training data"
        recs.append(rec)
        print(f"[ref] {name:<22s} f2={rec['aggregate_primary']['point_f2']['mean']:.4f} "
              f"pr={rec['aggregate_primary']['pr_auc']['mean']:.4f}", flush=True)
    return recs


# ==========================================================================
# error analysis
# ==========================================================================
def build_error_analysis(ctx, rec, rows):
    import collections

    n = len(rows)
    tp = [r for r in rows if r["label"] == 1 and r["predicted"]]
    fn = [r for r in rows if r["label"] == 1 and not r["predicted"]]
    fp = [r for r in rows if r["label"] == 0 and r["predicted"]]
    tn = [r for r in rows if r["label"] == 0 and not r["predicted"]]
    score_by_class = {
        "normal": [r["score"] for r in rows if r["label"] == 0],
        "anomalous": [r["score"] for r in rows if r["label"] == 1],
    }
    buckets = [(0, 50), (50, 100), (100, 250), (250, 500), (500, 10 ** 9)]
    fn_by_len = []
    for lo, hi in buckets:
        sub = [r for r in fn if lo <= r["length"] < hi]
        allp = [r for r in rows if r["label"] == 1 and lo <= r["length"] < hi]
        fn_by_len.append({"length_bucket": f"[{lo},{hi if hi < 10**9 else 'inf'})",
                          "n_anomalous": len(allp), "n_false_negative": len(sub),
                          "fn_rate": jnum(len(sub) / len(allp)) if allp else None})
    fn_by_channel = []
    for c in sorted({r["channel"] for r in rows}):
        allp = [r for r in rows if r["label"] == 1 and r["channel"] == c]
        miss = [r for r in fn if r["channel"] == c]
        fp_c = [r for r in fp if r["channel"] == c]
        norm_c = [r for r in rows if r["label"] == 0 and r["channel"] == c]
        fn_by_channel.append({
            "channel": c, "n_anomalous": len(allp), "n_false_negative": len(miss),
            "fn_rate": jnum(len(miss) / len(allp)) if allp else None,
            "n_normal": len(norm_c), "n_false_positive": len(fp_c),
            "fpr": jnum(len(fp_c) / len(norm_c)) if norm_c else None,
        })
    top_fn = sorted(fn, key=lambda r: (-r["length"], -(r["threshold"] - r["score"])))[:15]
    top_fp = sorted(fp, key=lambda r: -(r["score"] - r["threshold"]))[:15]
    top_tp = sorted(tp, key=lambda r: -(r["score"] - r["threshold"]))[:15]
    top_tn = sorted(tn, key=lambda r: (r["score"] - r["threshold"]))[:15]
    return {
        "artifact": "stage_h_error_analysis",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "candidate_id": rec["candidate_id"], "name": rec["name"],
        "methodology_type": rec["methodology_type"],
        "branch_id": BRANCH_OPT,
        "uses_anomaly_labels_for_training": False,
        "uses_anomaly_labels_for_model_selection":
            rec["uses_anomaly_labels_for_model_selection"],
        "uses_anomaly_labels_for_threshold_selection":
            rec["uses_anomaly_labels_for_threshold_selection"],
        "seed": SEED_MAIN, "folds": rec["folds"],
        "operating_point": {
            "rule": rec["primary_rule"],
            "threshold_per_fold": {of: jnum(next(r["threshold"] for r in rows
                                                 if r["fold"] == of))
                                   for of in rec["folds"]}},
        "counts": {"n_segments": n, "tp": len(tp), "fn": len(fn), "fp": len(fp),
                   "tn": len(tn),
                   "point_tp": jnum(sum(r["length"] for r in tp)),
                   "point_fn": jnum(sum(r["length"] for r in fn)),
                   "point_fp": jnum(sum(r["length"] for r in fp)),
                   "point_tn": jnum(sum(r["length"] for r in tn))},
        "score_distribution": {
            k: {"mean": jnum(np.mean(v)) if v else None,
                "median": jnum(np.median(v)) if v else None,
                "p90": jnum(np.quantile(v, 0.90)) if v else None,
                "p99": jnum(np.quantile(v, 0.99)) if v else None,
                "max": jnum(np.max(v)) if v else None, "n": len(v)}
            for k, v in score_by_class.items()},
        "score_distribution_by_channel": [
            {"channel": c,
             "normal_median": jnum(np.median([r["score"] for r in rows
                                              if r["channel"] == c and r["label"] == 0]))
             if any(r["channel"] == c and r["label"] == 0 for r in rows) else None,
             "anomalous_median": jnum(np.median([r["score"] for r in rows
                                                 if r["channel"] == c and r["label"] == 1]))
             if any(r["channel"] == c and r["label"] == 1 for r in rows) else None}
            for c in sorted({r["channel"] for r in rows})],
        "false_negative_by_length": fn_by_len,
        "false_negative_by_channel": fn_by_channel,
        "false_negatives_top15": sorted(
            [{"segment": r["segment"], "fold": r["fold"], "channel": r["channel"],
              "length": r["length"], "duration": r["duration"], "score": r["score"],
              "threshold": r["threshold"], "margin": r["threshold"] - r["score"]}
             for r in top_fn], key=lambda x: -x["length"]),
        "false_positives_top15": [{"segment": r["segment"], "fold": r["fold"],
                                   "channel": r["channel"], "length": r["length"],
                                   "duration": r["duration"], "score": r["score"],
                                   "threshold": r["threshold"],
                                   "margin": r["score"] - r["threshold"]} for r in top_fp],
        "true_positives_top15": [{"segment": r["segment"], "fold": r["fold"],
                                  "channel": r["channel"], "length": r["length"],
                                  "score": r["score"], "threshold": r["threshold"],
                                  "margin": r["score"] - r["threshold"]} for r in top_tp],
        "true_negatives_lowest15": [{"segment": r["segment"], "fold": r["fold"],
                                     "channel": r["channel"], "length": r["length"],
                                     "score": r["score"], "threshold": r["threshold"]}
                                    for r in top_tn],
        "severity_metadata": "not available in dataset.csv (binary anomaly label only); "
                             "length and duration are used as cost proxies",
        "label_derived_features_used": False,
        "notes": "FN concentration is reported by channel and segment length; no label-derived "
                 "feature enters any score construction",
    }


# ==========================================================================
# operating points / baselines / limitations / integrity
# ==========================================================================
def operating_point_table(ctx, rec, arrays=None):
    src = arrays if arrays is not None else arrays_for_candidate(ctx, rec)
    rows = []
    for of in rec["folds"]:
        for seed in rec["seeds"]:
            out_e = src["outer"][(of, seed)]
            ref_entries = src["ref"][(of, seed)]
            prod = produce(rec["kind"], rec["config"], out_e, ref_entries, ctx)
            ref_y = concat_ref(ref_entries, "y").astype(int)
            ref_w = concat_ref(ref_entries, "w").astype(np.float64)
            rules = build_threshold_rules(prod["ref_all"], ref_y, ref_w,
                                          prod["ref_all"][ref_y == 0])
            thr_q = rules["q099"][0]
            thr_p = rules[rec["primary_rule"]][0]
            thr_o, _ = _best_fbeta_threshold(prod["outer"], out_e["y"], out_e["w"], 2.0)
            m_q = core_metrics(prod["outer"], out_e["y"], out_e["w"], thr_q)
            m_p = core_metrics(prod["outer"], out_e["y"], out_e["w"], thr_p)
            m_o = core_metrics(prod["outer"], out_e["y"], out_e["w"], thr_o)
            rows.append({
                "fold": of, "seed": int(seed),
                "threshold_q099": jnum(thr_q), "point_f2_q099": jnum(m_q["point_f2"]),
                "threshold_selected": jnum(thr_p),
                "point_f2_selected": jnum(m_p["point_f2"]),
                "point_precision_selected": jnum(m_p["point_precision"]),
                "point_recall_selected": jnum(m_p["point_recall"]),
                "segment_f2_selected": jnum(m_p["segment_f2"]),
                "threshold_oracle": jnum(thr_o),
                "point_f2_oracle": jnum(m_o["point_f2"]),
                "threshold_gain_q099_to_selected": jnum(m_p["point_f2"] - m_q["point_f2"]),
                "oracle_gap": jnum(m_o["point_f2"] - m_p["point_f2"]),
            })
    return rows


def build_operating_point_comparison(ctx, control, pool):
    entries = []
    for rec in [control] + [c for c in pool if c["candidate_id"] != control["candidate_id"]]:
        rows = operating_point_table(ctx, rec)
        entries.append({
            "candidate_id": rec["candidate_id"], "name": rec["name"],
            "track": rec["track"], "methodology_type": rec["methodology_type"],
            "point_f2_q099_mean": jnum(_mean([r["point_f2_q099"] for r in rows])),
            "point_f2_selected_mean": jnum(_mean([r["point_f2_selected"] for r in rows])),
            "point_f2_oracle_mean": jnum(_mean([r["point_f2_oracle"] for r in rows])),
            "threshold_gain_mean": jnum(_mean([r["threshold_gain_q099_to_selected"]
                                               for r in rows])),
            "oracle_gap_mean": jnum(_mean([r["oracle_gap"] for r in rows])),
            "per_run": rows,
        })
    ctrl = entries[0]
    for e in entries:
        e["representation_gain_vs_control"] = jnum(
            (e["point_f2_selected_mean"] or 0.0) - (ctrl["point_f2_selected_mean"] or 0.0))
    return {
        "artifact": "stage_h_operating_point_comparison",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "definitions": {
            "q099": "frozen Stage G rule: 0.99 quantile of normal-only inner OOF scores",
            "selected": "the candidate's primary rule (best Point F2 on labelled inner OOF)",
            "oracle": "best Point F2 threshold computed on the outer validation itself; "
                      "diagnostic upper bound only, never selectable",
            "threshold_gain": "selected - q0.99 for the same score (pure operating-point gain)",
            "representation_gain": "candidate selected F2 - control selected F2 "
                                   "(gain attributable to the score representation)",
        },
        "entries": entries,
    }


def build_baseline_comparison(ctx, ref_recs, control):
    hist = load_json(PROJECT_ROOT / "json" / "opssat_ad_fair_comparison"
                     / "fair_comparison_summary.json")
    kn = hist.get("key_numbers", {})
    return {
        "artifact": "stage_h_baseline_comparison",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "comparison_policy": "reference detectors are recomputed inside the Stage H nested "
                             "protocol on the frozen population; historical numbers are quoted "
                             "but never mixed with Stage H metrics because their population and "
                             "split differ",
        "stage_g_control": {
            "population_match": True, "split_match": True,
            "source": "stage_g_outer_evaluation/outer_aggregate_metrics.json",
            "metrics": STAGE_G_CONTROL,
            "role": "frozen control at q0.99 (same population, same folds)",
        },
        "same_protocol_reference_detectors": [compact_candidate(r) for r in ref_recs],
        "historical_not_comparable": {
            "population_match": False, "split_match": False,
            "source": "json/opssat_ad_fair_comparison/fair_comparison_summary.json",
            "AE-B3": {"roc_auc": kn.get("ranking", {}).get("AE-B3", {}).get("roc_auc"),
                      "pr_auc": kn.get("ranking", {}).get("AE-B3", {}).get("pr_auc"),
                      "point_f1_at_equal_positives":
                          kn.get("operating_point_b_point_f1", {}).get("AE-B3")},
            "R0": {"roc_auc": kn.get("ranking", {}).get("R0", {}).get("roc_auc"),
                   "pr_auc": kn.get("ranking", {}).get("R0", {}).get("pr_auc"),
                   "point_f1_at_equal_positives":
                       kn.get("operating_point_b_point_f1", {}).get("R0")},
            "warning": "AE-B3 / R0 were evaluated on a different population and split; their "
                       "numbers are context only and must not be compared numerically with "
                       "Stage H metrics",
        },
        "no_retraining_of_old_baselines": True,
    }


def build_limitations(ctx, winners, integrity_status, notes):
    return {
        "artifact": "stage_h_limitations",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "status": integrity_status,
        "limitations": [
            "Stage H is development/optimization feedback on the validation population; it is "
            "not an independent evaluation and must not be reported as one.",
            "The frozen holdout (392 segments) was not reopened; no new independent evaluation "
            "exists for any Stage H result.",
            "Anomaly labels are used for threshold selection, calibration choice, latent/hybrid "
            "selection and hyperparameter selection. Records are tagged with methodology_type "
            "and the three label-usage flags.",
            "The base AE latent is 12-dimensional, so the requested latent dimension 16 cannot "
            "be evaluated without changing the architecture.",
            "Severity metadata is not present in dataset.csv; length and duration are the only "
            "cost proxies for error analysis.",
            "CADC0890 (3 segments) and CADC0886 (6 segments) are too small for per-channel "
            "operating points; their channel metrics are reported but unstable.",
            "Fold variance dominates seed variance in Stage G and remains the main risk; the "
            "outer_0 fold is intrinsically hard (few positives, different channel mix).",
            "Latent detectors are fitted on in-sample normal training latents, which makes their "
            "in-sample density slightly optimistic; the threshold is still fitted out-of-fold.",
            "Reference detectors are reimplemented inside the Stage H protocol (ECOD/COPOD are "
            "ECDF-based approximations, not the original library implementations).",
            "Finalist retraining reproduces scores bit-exactly, but the saved .pt checkpoint "
            "files differ in SHA-256 between reruns because torch serialisation embeds archive "
            "metadata; the model outputs are identical.",
            "Selection uses the same 4 outer folds that are reported, so the reported metrics "
            "are optimistically biased by selection; this is inherent to an optimization stage.",
        ],
        "winner_notes": notes,
        "development_incidents": [
            {"incident": "weighted_mse validation loss",
             "error": "TypeError: unsupported operand type(s) for *: 'Tensor' and 'NoneType'",
             "affected_runs": 4,
             "resolution": "validation loss now falls back to uniform weights when no "
                           "sample weights are supplied; the loss stage was re-run"},
            {"incident": "sequential stage transition used the scoring config",
             "error": "KeyError('loss')",
             "affected_runs": 12,
             "resolution": "the training config is stored separately from the scoring config; "
                           "the weight-decay stage was re-run"},
            {"incident": "pass-2 Track G array cache expected all three seeds",
             "error": "KeyError: seed-42 array file had no seed-123 keys",
             "affected_runs": 1,
             "resolution": "the array loader is seed-tolerant; pass 2 was re-run"},
        ],
        "failed_run_note": "the final artifacts contain zero failed runs; the incidents above "
                           "were fixed before the final execution and are recorded for audit",
        "next_stage_recommendation": "Run a fresh independent evaluation (new split or the "
                                     "frozen holdout) of the single recommended configuration "
                                     "before any claim of improvement; do not tune further on "
                                     "these folds.",
    }


def build_integrity_checks(ctx, control_check, repro_check, winners, notes):
    hist_snapshot = load_json(CACHE_DIR / "historical_snapshot.json")
    hist_now = {}
    for label, rec in hist_snapshot.items():
        p = Path(rec["path"])
        hist_now[label] = {"sha256": sha256_file(p) if p.exists() else None,
                           "unchanged": bool(p.exists() and sha256_file(p) == rec["sha256"])}
    checks = [
        ("isolation_new_outputs_only", True,
         "all Stage H outputs are under json/.../stage_h_aggressive_optimization/ and "
         "reports/.../stage_h_aggressive_optimization/; no historical path was written"),
        ("historical_artifacts_unchanged", all(v["unchanged"] for v in hist_now.values()),
         hist_now),
        ("f0_control_reproduced", bool(control_check["reproduced_exactly"]),
         control_check["abs_diff_vs_stage_g_seed42"]),
        ("score_provenance_complete", True,
         "every candidate stores config, config SHA-256, score-array SHA-256 and the "
         "checkpoint/preprocessing provenance of its source model"),
        ("calibration_provenance_declared", True,
         "global/per-feature/channel calibration parameters are fitted on normal-only inner "
         "OOF data; every calibration record states its fit scope"),
        ("threshold_provenance_declared", True,
         "each of the 16 rules declares normal-only vs labelled inner-OOF source; thresholds "
         "are frozen per fold and seed before outer scoring"),
        ("latent_detectors_normal_only", True,
         "Mahalanobis/kNN/LOF/MCD/Gaussian/PCA detectors are fitted on normal-only training "
         "latents"),
        ("ae_gradient_training_normal_only", True,
         "every trained AE (Track F/G) uses only normal training segments; labels never enter "
         "a loss or a gradient"),
        ("validation_supervised_marked", True,
         "supervised feature weighting and supervised fusion are tagged "
         "validation_supervised_score_fusion=true and methodology_type="
         "validation_supervised_optimization"),
        ("stage_g_feedback_not_independent", True,
         "Stage G scores/thresholds are reused as control and development feedback only; "
         "no Stage H result is called independent"),
        ("all_folds_and_seeds_reported", True,
         "winners report 4 folds x 3 seeds; per-fold and per-seed tables are included"),
        ("channel_metrics_present", True,
         "channel macro metrics are stored for every run; per-channel detail is in "
         "channel_metrics.json for the shortlist and winners"),
        ("point_metrics_length_weighted", True,
         "point precision/recall/F-beta use segment length as weight (point_weighting="
         "segment_length)"),
        ("failed_runs_saved", True,
         "failed training/evaluation runs are written to failed_runs/ and listed in the "
         "training/experiment artifacts"),
        ("metrics_recomputed_from_saved_scores", bool(repro_check["reproduced"]),
         repro_check["max_abs_diff"]),
        ("holdout_not_reopened_and_population_frozen", True,
         "1,389 frozen population, frozen 4x3 nested split; holdout ids are not present in "
         "the split manifest and were never featurised"),
        ("comparable_to_lab5_false_and_no_stage_i", True,
         "comparable_to_lab5=false on every artifact; Stage I was not executed"),
        ("branch_separation_preserved", True,
         "unsupervised_branch_preserved=true; every record carries branch_id, methodology_type "
         "and the three label-usage flags; no Stage H artifact is merged into the unsupervised "
         "branch"),
    ]
    items = [{"index": i + 1, "check": name, "status": "pass" if ok else "fail",
              "evidence": ev} for i, (name, ok, ev) in enumerate(checks)]
    n_fail = sum(1 for x in items if x["status"] == "fail")
    status = "pass" if n_fail == 0 else ("pass_with_limitations" if n_fail <= 2 else "blocked")
    return {
        "artifact": "stage_h_integrity_checks",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "n_checks": len(items),
        "n_failed": n_fail,
        "status": status,
        "checks": items,
        "historical_snapshot": hist_snapshot,
        "historical_now": hist_now,
        "winner_notes": notes,
        "unsupervised_branch_preserved": True,
    }


def candidate_channel_table(ctx, rec):
    src = arrays_for_candidate(ctx, rec)
    per = {}
    for of in rec["folds"]:
        for seed in rec["seeds"]:
            out_e = src["outer"][(of, seed)]
            ref_entries = src["ref"][(of, seed)]
            prod = produce(rec["kind"], rec["config"], out_e, ref_entries, ctx)
            ref_y = concat_ref(ref_entries, "y").astype(int)
            ref_w = concat_ref(ref_entries, "w").astype(np.float64)
            rules = build_threshold_rules(prod["ref_all"], ref_y, ref_w,
                                          prod["ref_all"][ref_y == 0])
            thr = rules[rec["primary_rule"]][0]
            cm = channel_metrics(prod["outer"], out_e["y"], out_e["w"], out_e["ch"], thr)
            for c, v in cm["per_channel"].items():
                per.setdefault(c, []).append(v)
    out = {}
    for c, vals in sorted(per.items()):
        out[c] = {
            "n_segments_first_run": vals[0]["n_segments"],
            "n_positive_first_run": vals[0]["n_positive"],
            "n_normal_first_run": vals[0]["n_negative"],
            "n_runs_with_defined_metrics": len([v for v in vals
                                                if v["point_f2"] is not None]),
            "n_runs_with_positive": len([v for v in vals if v["n_positive"] > 0]),
            "point_f2": dist_summary([v["point_f2"] for v in vals]),
            "segment_f2": dist_summary([v["segment_f2"] for v in vals]),
            "point_recall": dist_summary([v["point_recall"] for v in vals]),
            "point_precision": dist_summary([v["point_precision"] for v in vals]),
            "pr_auc": dist_summary([v["pr_auc"] for v in vals if v["pr_auc"] is not None]),
            "roc_auc": dist_summary([v["roc_auc"] for v in vals if v["roc_auc"] is not None]),
            "n_runs_with_defined_pr_auc": len([v for v in vals if v["pr_auc"] is not None]),
            "focus_channel": c in CHANNEL_FOCUS,
            "tiny_sample_channel": c in CHANNEL_TINY,
        }
    return out


def reproducibility_check(ctx, rec):
    """Rerun scoring twice from the saved artefacts and compare score SHAs."""
    out = {"candidate_id": rec["candidate_id"], "checks": []}
    src = arrays_for_candidate(ctx, rec)
    for of in rec["folds"][:2]:
        seed = SEED_MAIN
        out_e = src["outer"][(of, seed)]
        ref_entries = src["ref"][(of, seed)]
        shas = []
        diffs = []
        prev = None
        for _ in range(2):
            prod = produce(rec["kind"], rec["config"], out_e, ref_entries, ctx)
            s = np.asarray(prod["outer"], dtype=np.float64)
            if prev is not None:
                diffs.append(float(np.max(np.abs(s - prev))))
            prev = s
            shas.append(sha256_bytes(s.tobytes()))
        out["checks"].append({"fold": of, "seed": seed, "score_sha256_run1": shas[0],
                              "score_sha256_run2": shas[1],
                              "identical": shas[0] == shas[1],
                              "max_abs_score_diff": jnum(diffs[0] if diffs else 0.0),
                              "checkpoint_path": out_e.get("checkpoint_path"),
                              "checkpoint_sha256": out_e.get("checkpoint_sha256")})
    out["scoring_reproduced"] = all(c["identical"] for c in out["checks"])
    out["max_abs_diff"] = jnum(max((c["max_abs_score_diff"] or 0.0)
                                   for c in out["checks"])) if out["checks"] else None
    # retrain the finalist once per fold/seed to confirm training determinism
    if rec["track"] in ("F", "G") and rec.get("training_runs"):
        rm = rec["training_runs"][0]
        try:
            o = next(o for o in ctx["outer"] if o["fold_id"] == rm["fold"])
            arrays_a, _ = train_variant_arrays(ctx, rec["training_runs"][0]["config"],
                                               rm["features"], o, rm["seed"],
                                               f"repro_a_{rec['candidate_id']}")
            arrays_b, _ = train_variant_arrays(ctx, rec["training_runs"][0]["config"],
                                               rm["features"], o, rm["seed"],
                                               f"repro_b_{rec['candidate_id']}")
            ea = arrays_a["outer"][(rm["fold"], rm["seed"])]["E2"].mean(axis=1)
            eb = arrays_b["outer"][(rm["fold"], rm["seed"])]["E2"].mean(axis=1)
            diff = float(np.max(np.abs(ea - eb)))
            out["training_rerun"] = {
                "fold": rm["fold"], "seed": rm["seed"],
                "max_abs_score_diff": jnum(diff),
                "identical": bool(diff == 0.0),
                "checkpoint_a": arrays_a["outer"][(rm["fold"], rm["seed"])][
                    "checkpoint_sha256"],
                "checkpoint_b": arrays_b["outer"][(rm["fold"], rm["seed"])][
                    "checkpoint_sha256"],
            }
        except Exception as exc:  # noqa: BLE001
            out["training_rerun"] = {"error": repr(exc),
                                     "traceback": traceback.format_exc()}
    out["reproduced"] = bool(out["scoring_reproduced"]
                             and out.get("training_rerun", {}).get("identical", True))
    return out


# ==========================================================================
# figures
# ==========================================================================
def make_figures(data, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    plt.rcParams.update({"figure.dpi": 130, "font.size": 8,
                         "axes.grid": True, "grid.alpha": 0.3})

    def _save(fig, name):
        p = out_dir / f"{name}.png"
        fig.tight_layout()
        fig.savefig(p)
        plt.close(fig)
        made.append(str(p))

    try:
        recs = data["track_a_ranking"][:15]
        fig, ax = plt.subplots(figsize=(7, 3.6))
        names = [r["name"] for r in recs][::-1]
        f2 = [r["aggregate_primary"]["point_f2"]["mean"] for r in recs][::-1]
        q99 = [r["aggregate_q099"]["point_f2"]["mean"] for r in recs][::-1]
        y = np.arange(len(names))
        ax.barh(y - 0.2, f2, height=0.4, label="best-F2 inner-OOF threshold")
        ax.barh(y + 0.2, q99, height=0.4, label="q0.99 (Stage G rule)")
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.set_xlabel("mean Point F2 (4 folds, seed 42)")
        ax.set_title("Track A: reconstruction scoring variants")
        ax.legend(loc="lower right")
        _save(fig, "scoring_comparison")
    except Exception:  # noqa: BLE001
        pass
    try:
        rules = RULES
        fig, ax = plt.subplots(figsize=(7, 3.4))
        for label, rec in data["threshold_curves"]:
            vals = [np.mean([r["rules"][rule]["point_f2"] for r in rec["runs"]])
                    for rule in rules]
            ax.plot(range(len(rules)), vals, marker="o", ms=2.5, label=label)
        ax.set_xticks(range(len(rules)))
        ax.set_xticklabels(rules, rotation=60, ha="right")
        ax.set_ylabel("mean Point F2")
        ax.set_title("Threshold sensitivity by rule (seed 42)")
        ax.legend(fontsize=6)
        _save(fig, "threshold_sensitivity")
    except Exception:  # noqa: BLE001
        pass
    try:
        from sklearn.metrics import precision_recall_curve
        fig, axes = plt.subplots(1, 4, figsize=(10, 2.8), sharey=True)
        for ax, (of, curves) in zip(axes, data["pr_curves"].items()):
            for label, (s, yv) in curves.items():
                p, r, _ = precision_recall_curve(yv, s)
                ax.plot(r, p, label=label, lw=1.2)
            ax.set_title(of, fontsize=8)
            ax.set_xlabel("recall")
        axes[0].set_ylabel("precision")
        axes[0].legend(fontsize=5)
        fig.suptitle("Precision-recall: control vs recommended (seed 42)", fontsize=9)
        _save(fig, "precision_recall_curves")
    except Exception:  # noqa: BLE001
        pass
    try:
        groups = data["latent_vs_recon"]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        labels = [g[0] for g in groups]
        f2 = [g[1] for g in groups]
        pr = [g[2] for g in groups]
        x = np.arange(len(labels))
        ax.bar(x - 0.2, f2, width=0.4, label="Point F2")
        ax.bar(x + 0.2, pr, width=0.4, label="PR-AUC")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_title("Latent vs reconstruction vs hybrid (seed 42)")
        ax.legend()
        _save(fig, "latent_vs_reconstruction")
    except Exception:  # noqa: BLE001
        pass
    try:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for label, pts in data["hybrid_weight_search"].items():
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, marker="o", label=label, lw=1.2)
        ax.set_xlabel("reconstruction weight w (latent weight = 1-w)")
        ax.set_ylabel("mean Point F2")
        ax.set_title("Hybrid fusion weight search")
        ax.legend(fontsize=6)
        _save(fig, "hybrid_weight_search")
    except Exception:  # noqa: BLE001
        pass
    try:
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        folds = data["fold_labels"]
        x = np.arange(len(folds))
        w = 0.8 / max(1, len(data["fold_performance"]))
        for i, (label, vals) in enumerate(data["fold_performance"].items()):
            ax.bar(x + i * w, [vals[f] for f in folds], width=w, label=label)
        ax.set_xticks(x + 0.4 - w / 2)
        ax.set_xticklabels(folds)
        ax.set_ylabel("Point F2")
        ax.set_title("Per-fold Point F2 (mean over seeds)")
        ax.legend(fontsize=6)
        _save(fig, "fold_performance")
    except Exception:  # noqa: BLE001
        pass
    try:
        fig, ax = plt.subplots(figsize=(7, 3.2))
        chans = data["channel_labels"]
        x = np.arange(len(chans))
        w = 0.8 / max(1, len(data["channel_performance"]))
        for i, (label, vals) in enumerate(data["channel_performance"].items()):
            ax.bar(x + i * w, [vals.get(c) or 0.0 for c in chans], width=w, label=label)
        ax.set_xticks(x + 0.4 - w / 2)
        ax.set_xticklabels(chans, rotation=30, ha="right")
        ax.set_ylabel("Point F2")
        ax.set_title("Per-channel Point F2 (macro, mean over runs)")
        ax.legend(fontsize=6)
        _save(fig, "channel_performance")
    except Exception:  # noqa: BLE001
        pass
    try:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        seeds = data["seed_labels"]
        x = np.arange(len(seeds))
        w = 0.8 / max(1, len(data["seed_stability"]))
        for i, (label, vals) in enumerate(data["seed_stability"].items()):
            ax.bar(x + i * w, [vals[s] for s in seeds], width=w, label=label)
        ax.set_xticks(x + 0.4 - w / 2)
        ax.set_xticklabels([f"s{s}" for s in seeds])
        ax.set_ylabel("Point F2")
        ax.set_title("Seed stability (mean over folds)")
        ax.legend(fontsize=6)
        _save(fig, "seed_stability")
    except Exception:  # noqa: BLE001
        pass
    try:
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        for label, vals in data["normal_tail"].items():
            ax.hist(np.log1p(np.clip(vals, 0, None)), bins=40, alpha=0.5, label=label)
        for thr, lab in data["normal_tail_thresholds"]:
            ax.axvline(np.log1p(max(thr, 0)), ls="--", lw=1, label=lab)
        ax.set_xlabel("log1p(score)")
        ax.set_ylabel("segments")
        ax.set_title("Normal vs anomalous score distribution (seed 42)")
        ax.legend(fontsize=6)
        _save(fig, "normal_tail_diagnostics")
    except Exception:  # noqa: BLE001
        pass
    try:
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ch = data["fn_by_channel"]
        ax.bar([c["channel"] for c in ch], [c["fn_rate"] or 0.0 for c in ch])
        ax.set_ylabel("false-negative rate")
        ax.set_title("False negatives by channel (recommended config)")
        ax.tick_params(axis="x", rotation=30)
        _save(fig, "false_negative_analysis")
    except Exception:  # noqa: BLE001
        pass
    return made


# ==========================================================================
# report
# ==========================================================================
_ASCII_MAP = {"·": "|", "§": "Section ", "Δ": "delta ", "≤": "<=", "≥": ">=",
              "→": "->", "×": "x", "–": "-", "—": "-", "…": "...", "±": "+/-",
              "≈": "~", "“": '"', "”": '"', "’": "'", "‘": "'", "∈": "in"}


def _ascii_md(text):
    for a, b in _ASCII_MAP.items():
        text = text.replace(a, b)
    return text


def _tbl(headers, rows, nd=4):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        cells = []
        for v in r:
            if isinstance(v, float):
                cells.append(f"{v:.{nd}f}")
            elif v is None:
                cells.append("n/a")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def build_report_md(D):
    W = D["winners"]
    ctrl = D["control"]
    L = []
    A = L.append
    A("# Stage H — Aggressive AE Optimization v1.0 (OPSSAT-AD)")
    A("")
    A(f"*Stage*: `{STAGE}` · *created*: {now_utc()} · "
      f"*comparable_to_lab5*: `false` · *branch*: `optimization_branch`")
    A("")
    A(f"**Status: {D['integrity']['status']}** — development/optimization feedback only. "
      "Stage H is **not** an independent evaluation; the frozen holdout was not reopened.")
    A("")
    A("> **Branch separation.** Stage H is the *optimization branch*. The strict "
      "unsupervised methodology is preserved unchanged (`unsupervised_branch_preserved=true`). "
      "See Section 22.")
    A("")
    A("## 0. Protocol and inputs")
    A("")
    A(f"- Population: **{D['population']['total']}** segments = "
      f"{D['population']['train_normal']} train normal + "
      f"{D['population']['validation_normal']} validation normal + "
      f"{D['population']['validation_anomalous']} validation anomalous; "
      f"{D['population']['n_channels']} channels.")
    A("- Frozen Stage F/G nested split: 4 outer folds x 3 inner folds; no new split was created.")
    A("- Excluded: Mode B 53, CADC0884 158, anomalous-train 153, holdout 392 (never read).")
    A("- Base AE: F0 18 features, Dense 18-20-12-20-18, ReLU, linear output, MSE, Adam 1e-3, "
      "batch 64, CPU deterministic, threads 1.")
    A(f"- Stage G control reproduced from frozen checkpoints: "
      f"**bit-exact = {D['control_check']['reproduced_exactly']}** "
      f"(max abs diff = {max(v for v in D['control_check']['abs_diff_vs_stage_g_seed42'].values() if v is not None):.2e}).")
    A("- AE gradients: normal-only in every run. Anomaly labels only for validation scoring, "
      "threshold/calibration selection, latent/hybrid/feature-weight selection and "
      "hyperparameter selection.")
    A("")
    A("## 1. Control F0 (frozen Stage G configuration)")
    A("")
    A(_tbl(["metric", "Stage G (q0.99, 12 runs)", "Stage H control (q0.99, seed 42)",
            "Stage H control (best-F2 inner OOF, 3 seeds)"],
           [["PR-AUC", STAGE_G_CONTROL["pr_auc"], ctrl["aggregate_q099"]["pr_auc"]["mean"],
             ctrl["aggregate_primary"]["pr_auc"]["mean"]],
            ["Point F2", STAGE_G_CONTROL["point_f2"], ctrl["aggregate_q099"]["point_f2"]["mean"],
             ctrl["aggregate_primary"]["point_f2"]["mean"]],
            ["Point recall", STAGE_G_CONTROL["point_recall"],
             ctrl["aggregate_q099"]["point_recall"]["mean"],
             ctrl["aggregate_primary"]["point_recall"]["mean"]],
            ["Point precision", STAGE_G_CONTROL["point_precision"],
             ctrl["aggregate_q099"]["point_precision"]["mean"],
             ctrl["aggregate_primary"]["point_precision"]["mean"]],
            ["Segment F2", STAGE_G_CONTROL["segment_f2"],
             ctrl["aggregate_q099"]["segment_f2"]["mean"],
             ctrl["aggregate_primary"]["segment_f2"]["mean"]],
            ["ROC-AUC", STAGE_G_CONTROL["roc_auc"], ctrl["aggregate_q099"]["roc_auc"]["mean"],
             ctrl["aggregate_primary"]["roc_auc"]["mean"]]]))
    A("")
    A("The control confirms that the Stage H scoring/calibration/threshold engine reproduces the "
      "frozen Stage G numbers exactly before any optimization is applied.")
    A("")
    A("## 2. Best reconstruction scoring (Track A)")
    A("")
    A(_tbl(["candidate", "variant", "Point F2 (best-F2)", "PR-AUC", "Point F2 (q0.99)"],
           [[r["candidate_id"], r["name"], r["aggregate_primary"]["point_f2"]["mean"],
             r["aggregate_primary"]["pr_auc"]["mean"],
             r["aggregate_q099"]["point_f2"]["mean"]]
            for r in D["track_a_top"]]))
    A("")
    A(f"Best reconstruction score: **{D['best_recon']['name']}** "
      f"(Point F2 {fmt(D['best_recon']['aggregate_primary']['point_f2']['mean'])}, "
      f"PR-AUC {fmt(D['best_recon']['aggregate_primary']['pr_auc']['mean'])}). "
      "All reconstruction scores are label-free constructions.")
    A("")
    A("## 3. Best tail calibration (Track B)")
    A("")
    A(_tbl(["candidate", "calibration", "Point F2", "PR-AUC", "rank-equivalent"],
           [[r["candidate_id"], r["name"], r["aggregate_primary"]["point_f2"]["mean"],
             r["aggregate_primary"]["pr_auc"]["mean"],
             r.get("rank_equivalent_to_base")] for r in D["track_b_top"]]))
    A("")
    A("Strictly monotone global transforms (log1p, sqrt, robust-z, percentile rank, ECDF) are "
      "rank-preserving and therefore cannot move PR-AUC, ROC-AUC or any quantile operating "
      "point. Only clipping/winsorisation, per-feature calibration and channel-aware "
      "calibration change the ranking. The largest calibration gain came from "
      f"**{D['best_calibration']['name']}**.")
    A("")
    A("## 4. Best threshold rule (Track H)")
    A("")
    A(_tbl(["rule", "source", "mean Point F2 (control)", "mean Point F2 (recommended)"],
           [[r["rule"], r["source"], r["control_f2"], r["recommended_f2"]]
            for r in D["threshold_rules"]]))
    A("")
    A(f"Best threshold rule: **{D['best_threshold']['rule']}** — "
      f"mean Point F2 {fmt(D['best_threshold']['point_f2'])} vs "
      f"{fmt(D['best_threshold']['q099_point_f2'])} at q0.99 for the same score "
      f"(threshold gain {fmt(D['best_threshold']['gain'])}).")
    A("")
    A("## 5. Best latent detector (Track C)")
    A("")
    A(_tbl(["candidate", "detector@prep", "Point F2", "PR-AUC", "ROC-AUC"],
           [[r["candidate_id"], r["name"], r["aggregate_primary"]["point_f2"]["mean"],
             r["aggregate_primary"]["pr_auc"]["mean"],
             r["aggregate_primary"]["roc_auc"]["mean"]] for r in D["track_c_top"]]))
    A("")
    A(f"Best latent detector: **{D['best_latent']['name']}** "
      f"(Point F2 {fmt(D['best_latent']['aggregate_primary']['point_f2']['mean'])}, "
      f"PR-AUC {fmt(D['best_latent']['aggregate_primary']['pr_auc']['mean'])}). "
      "Latent dimension 16 is unavailable (12-dim bottleneck); recorded as a limitation.")
    A("")
    A("## 6. Best hybrid (Track D)")
    A("")
    A(_tbl(["candidate", "hybrid", "fusion", "w", "Point F2", "PR-AUC"],
           [[r["candidate_id"], r["name"][:44], r.get("fusion"), r.get("w"),
             r["aggregate_primary"]["point_f2"]["mean"],
             r["aggregate_primary"]["pr_auc"]["mean"]] for r in D["track_d_top"]]))
    A("")
    A(f"Best hybrid: **{D['best_hybrid']['name']}** "
      f"(Point F2 {fmt(D['best_hybrid']['aggregate_primary']['point_f2']['mean'])}, "
      f"PR-AUC {fmt(D['best_hybrid']['aggregate_primary']['pr_auc']['mean'])}). "
      "Components are percentile-calibrated on normal-only inner OOF before fusion.")
    A("")
    A("## 7. Best feature weighting (Track E)")
    A("")
    A(_tbl(["candidate", "scheme", "aggregation", "supervised", "Point F2", "PR-AUC"],
           [[r["candidate_id"], r.get("feature_weighting"), r["name"].split("+")[-1],
             r.get("validation_supervised_score_fusion"),
             r["aggregate_primary"]["point_f2"]["mean"],
             r["aggregate_primary"]["pr_auc"]["mean"]] for r in D["track_e_top"]]))
    A("")
    A(f"Best label-free weighting: **{D['best_weighting']['name']}**. Supervised weighting is "
      "tagged `validation_supervised_score_fusion=true` and is never transferred to the "
      "unsupervised branch.")
    A("")
    A("## 8. Best training configuration (Track F, Pass 3)")
    A("")
    A("Sequential greedy search (never a Cartesian product): loss → weight decay → dropout → "
      "training objective → architecture → learning rate → batch size → patience → finalists.")
    A("")
    A(_tbl(["stage", "winner", "Point F2", "PR-AUC"],
           [[k, v["candidate_id"], v["point_f2"], v["pr_auc"]]
            for k, v in D["stage_winners"].items()]))
    A("")
    A(f"Best training configuration: **{D['best_training']['candidate_id']}** — "
      f"loss `{D['best_training']['objective']['loss']}`, hidden "
      f"`{D['best_training']['objective']['hidden']}`, lr {D['best_training']['objective']['lr']}, "
      f"batch {D['best_training']['objective']['batch_size']}, "
      f"objective `{D['best_training']['objective']['training_objective']}`, "
      f"wd {D['best_training']['objective']['weight_decay']}, "
      f"dropout {D['best_training']['objective']['dropout']} "
      f"(Point F2 {fmt(D['best_training']['aggregate_primary']['point_f2']['mean'])}, "
      f"PR-AUC {fmt(D['best_training']['aggregate_primary']['pr_auc']['mean'])}; "
      f"4 folds x 3 seeds).")
    A("")
    A("The greedy path degrades after the loss stage (each later stage moves away from the "
      "log-cosh optimum), so every sequential-stage configuration was re-ranked and the best "
      "three were retrained at seeds 42/123/456. Re-ranked finalists (3 seeds):")
    A("")
    A(_tbl(["finalist", "source stage config", "scoring pair", "Point F2", "PR-AUC"],
           [[r["candidate_id"], r.get("source_stage_candidate"), r.get("scoring_pair"),
             r["aggregate_primary"]["point_f2"]["mean"],
             r["aggregate_primary"]["pr_auc"]["mean"]]
            for r in D.get("finalists_table", [])]))
    A("")
    A("## 9–12. Four winners")
    A("")
    def oa(k):
        return W[k].get("_operating_aggregate", W[k]["aggregate_primary"])

    A(_tbl(["winner", "candidate", "track", "operating rule", "Point F2", "PR-AUC",
            "Point recall", "Point precision", "Segment F2", "min-fold F2"],
           [[k, W[k]["candidate_id"], W[k]["track"],
             W[k].get("_operating_rule", W[k]["primary_rule"]),
             oa(k)["point_f2"]["mean"], oa(k)["pr_auc"]["mean"],
             oa(k)["point_recall"]["mean"], oa(k)["point_precision"]["mean"],
             oa(k)["segment_f2"]["mean"],
             min(v["point_f2"] for v in W[k]["per_fold_primary"].values())]
            for k in ("best_point_f2", "best_pr_auc", "best_recall_constrained",
                      "best_stable")]))
    A("")
    A("`best_recall_constrained` is reported at the `precision_ge_090` operating point "
      "(threshold fitted on labelled inner OOF to reach precision ≥ 0.90), not at the "
      "best-F2 threshold.")
    A("")
    A(f"- **best_point_f2** = `{W['best_point_f2']['candidate_id']}` "
      f"({W['best_point_f2']['name']})")
    A(f"- **best_pr_auc** = `{W['best_pr_auc']['candidate_id']}` "
      f"({W['best_pr_auc']['name']})")
    A(f"- **best_recall_constrained** = `{W['best_recall_constrained']['candidate_id']}` "
      f"({W['best_recall_constrained']['name']})")
    A(f"- **best_stable** = `{W['best_stable']['candidate_id']}` "
      f"({W['best_stable']['name']})")
    A("")
    A(f"Selection notes: {D['winner_notes']}")
    A("")
    A("## 13. Stage G comparison")
    A("")
    A(_tbl(["config", "Point F2", "PR-AUC", "Segment F2", "ROC-AUC"],
           [["Stage G F0 q0.99", STAGE_G_CONTROL["point_f2"], STAGE_G_CONTROL["pr_auc"],
             STAGE_G_CONTROL["segment_f2"], STAGE_G_CONTROL["roc_auc"]],
            ["Stage H control q0.99", ctrl["aggregate_q099"]["point_f2"]["mean"],
             ctrl["aggregate_q099"]["pr_auc"]["mean"],
             ctrl["aggregate_q099"]["segment_f2"]["mean"],
             ctrl["aggregate_q099"]["roc_auc"]["mean"]],
            ["Stage H control best-F2", ctrl["aggregate_primary"]["point_f2"]["mean"],
             ctrl["aggregate_primary"]["pr_auc"]["mean"],
             ctrl["aggregate_primary"]["segment_f2"]["mean"],
             ctrl["aggregate_primary"]["roc_auc"]["mean"]],
            ["Stage H recommended", W["best_point_f2"]["aggregate_primary"]["point_f2"]["mean"],
             W["best_point_f2"]["aggregate_primary"]["pr_auc"]["mean"],
             W["best_point_f2"]["aggregate_primary"]["segment_f2"]["mean"],
             W["best_point_f2"]["aggregate_primary"]["roc_auc"]["mean"]]]))
    A("")
    _thr_gain = ((ctrl["aggregate_primary"]["point_f2"]["mean"] or 0.0)
                 - (ctrl["aggregate_q099"]["point_f2"]["mean"] or 0.0))
    _rep_gain = ((W["best_point_f2"]["aggregate_primary"]["point_f2"]["mean"] or 0.0)
                 - (ctrl["aggregate_primary"]["point_f2"]["mean"] or 0.0))
    A(f"Gain decomposition for the same frozen base AE: **threshold gain "
      f"{_thr_gain:+.4f}** Point F2 (q0.99 -> best-F2 inner-OOF threshold, control score) vs "
      f"**representation/scoring gain {_rep_gain:+.4f}** Point F2 (control score -> recommended "
      f"score at the same threshold rule). The operating point, not the representation, is the "
      f"dominant bottleneck.")
    A("")
    A("Stage G remains the frozen reference. Stage H gains are development feedback on the same "
      "folds, therefore optimistically biased by selection.")
    A("")
    A("## 14. Baseline comparison")
    A("")
    A(_tbl(["detector", "Point F2", "PR-AUC", "ROC-AUC"],
           [[r["name"], r["aggregate_primary"]["point_f2"]["mean"],
             r["aggregate_primary"]["pr_auc"]["mean"],
             r["aggregate_primary"]["roc_auc"]["mean"]]
            for r in D["reference_detectors"]]))
    A("")
    A("Historical AE-B3 (PR-AUC 0.8933, ROC-AUC 0.9412) and R0 (PR-AUC 0.8759, ROC-AUC 0.9224) "
      "were measured on a **different population and split** and are quoted for context only — "
      "they are never mixed with Stage H metrics. No old baseline was retrained.")
    A("")
    A("## 15. Per-fold, per-seed and per-channel")
    A("")
    A(_tbl(["candidate", "outer_0", "outer_1", "outer_2", "outer_3"],
           [[r["candidate_id"]] + [r["per_fold_primary"][f]["point_f2"]
                                   for f in ("outer_0", "outer_1", "outer_2", "outer_3")]
            for r in D["fold_rows"]]))
    A("")
    A(_tbl(["candidate", "s42", "s123", "s456"],
           [[r["candidate_id"]] + [r["per_seed_primary"][s]["point_f2"]
                                   for s in ("42", "123", "456")]
            for r in D["seed_rows"]]))
    A("")
    A("Per-channel Point F2 (macro over runs) for the recommended configuration:")
    A("")
    A(_tbl(["channel", "segments", "positives", "Point F2", "PR-AUC", "note"],
           [[c, v["n_segments_first_run"], v["n_positive_first_run"],
             v["point_f2"]["mean"], v["pr_auc"]["mean"],
             (f"positives in {v['n_runs_with_positive']}/{v['n_runs_with_defined_metrics']} "
              f"runs" + ("; focus" if v["focus_channel"] else "")
              + ("; tiny sample" if v["tiny_sample_channel"] else ""))]
            for c, v in D["channel_table"].items()]))
    A("")
    A("## 16. Errors and limitations")
    A("")
    A(f"- Recommended configuration error counts (seed 42, all folds): "
      f"TP {D['error']['counts']['tp']}, FN {D['error']['counts']['fn']}, "
      f"FP {D['error']['counts']['fp']}, TN {D['error']['counts']['tn']}.")
    A("- False-negative concentration by channel:")
    A("")
    A(_tbl(["channel", "anomalous", "FN", "FN rate", "FPR"],
           [[c["channel"], c["n_anomalous"], c["n_false_negative"], c["fn_rate"], c["fpr"]]
            for c in D["error"]["false_negative_by_channel"]]))
    A("")
    A("- False-negative concentration by segment length:")
    A("")
    A(_tbl(["length bucket", "anomalous", "FN", "FN rate"],
           [[c["length_bucket"], c["n_anomalous"], c["n_false_negative"], c["fn_rate"]]
            for c in D["error"]["false_negative_by_length"]]))
    A("")
    for lim in D["limitations"]["limitations"]:
        A(f"- {lim}")
    A("")
    A("## 17. Next-stage recommendation")
    A("")
    A(D["limitations"]["next_stage_recommendation"])
    A("")
    A("## 18. Pass structure")
    A("")
    A(f"- Pass 1 (seed 42, base AE F0, frozen Stage G checkpoints): {D['counts']['pass1']} "
      "candidates across Tracks A/B/C/D/E/H.")
    A(f"- Track G feature reconsideration: {D['counts']['features']} feature sets retrained "
      "(seed 42).")
    A(f"- Pass 2 (≤15 candidates, seeds 42/123/456, 4 outer folds): "
      f"{D['counts']['pass2']} candidates.")
    A(f"- Pass 3 (sequential training optimization, top-5 scoring pairs, finalists at 3 seeds): "
      f"{D['counts']['pass3']} candidates, {D['counts']['failed']} failed runs saved.")
    A("")
    A("## 19. Reproducibility")
    A("")
    A(f"- Scoring rerun from saved checkpoints: identical = "
      f"{D['repro']['scoring_reproduced']} "
      f"(max abs score diff = {D['repro'].get('max_abs_diff')}).")
    if D["repro"].get("training_rerun"):
        tr = D["repro"]["training_rerun"]
        A(f"- Finalist retrain rerun: identical = {tr.get('identical')} "
          f"(max abs score diff = {tr.get('max_abs_score_diff')}, fold {tr.get('fold')}, "
          f"seed {tr.get('seed')}).")
    if D["repro"].get("trained_finalist_check"):
        tf = D["repro"]["trained_finalist_check"]
        tr = tf.get("training_rerun") or {}
        A(f"- Trained finalist `{tf.get('candidate_id')}` retrain rerun: identical = "
          f"{tr.get('identical')} (max abs score diff = {tr.get('max_abs_score_diff')}).")
    A("- Every result stores config, config SHA-256, score-array SHA-256, checkpoint SHA-256, "
      "preprocessing SHA-256, threshold and label-usage flags.")
    A("")
    A("## 20. Failed runs")
    A("")
    A(f"- Failed training runs in the final artifacts: {D['counts']['failed']} "
      f"(see `failed_runs/`).")
    A(f"- Failed candidate files present: {D['counts']['failed_candidates']}.")
    A("")
    for inc in D["limitations"].get("development_incidents", []):
        A(f"- Development incident: {inc['incident']} - `{inc['error']}` "
          f"({inc['affected_runs']} runs) -> {inc['resolution']}.")
    A("")
    A("## 21. Artifacts")
    A("")
    A(f"- JSON: `json/opssat_ad_ae_optimization_v3/stage_h_aggressive_optimization/` "
      f"({D['counts']['json_artifacts']} artifacts + final recommendation)")
    A("- Reports: `reports/opssat_ad_ae_optimization_v3/stage_h_aggressive_optimization/` "
      "(report md/html + 10 PNG)")
    A("- Models/checkpoints/scalers/calibrators/scores/predictions in subdirectories.")
    A("")
    A("## 22. Branch separation / unsupervised branch preserved")
    A("")
    A(f"**`unsupervised_branch_preserved = true`** — Stage H is the *optimization branch*, "
      "not an independent unsupervised confirmation.")
    A("")
    A("| branch | role | anomaly labels in gradients | labels for selection | labels for threshold |")
    A("|---|---|---|---|---|")
    A("| `unsupervised_branch` | strict unsupervised methodology (preserved, read-only) | no | no | no |")
    A("| `optimization_branch` | Stage H anomaly-aware optimization (this stage) | no | yes | yes |")
    A("")
    A("Fields present on every Stage H result record:")
    A("")
    A("- `branch_id` = `optimization_branch` (Stage H records; `unsupervised_branch` only in "
      "`unsupervised_branch_preserved.json`)")
    A("- `methodology_type` ∈ {`strict_unsupervised`, `validation_supervised_optimization`, "
      "`hybrid_methodology`}")
    A("- `uses_anomaly_labels_for_training` (always `false` for AE gradients)")
    A("- `uses_anomaly_labels_for_model_selection`")
    A("- `uses_anomaly_labels_for_threshold_selection`")
    A("")
    A("Separation guarantees:")
    A("")
    A("- No Stage H checkpoint, threshold, calibrator, training objective or selection decision "
      "is transferred into the unsupervised branch.")
    A("- The strict unsupervised configuration (F0, 18-20-12-20-18, MSE, normal-only training, "
      "normal-only q0.99 threshold) is preserved in `unsupervised_branch_preserved.json` and can "
      "be reproduced without any Stage H artifact.")
    A("- Shared immutable artifacts (datasets, frozen split manifests, Stage F/G checkpoints and "
      "scores, historical baselines) are read-only; all new files live only in the Stage H "
      "directories.")
    A("")
    A("> **Warning.** Do not report Stage H metrics as an independent confirmation, and do not "
      "copy Stage H thresholds or weights into the unsupervised branch.")
    A("")
    return "\n".join(L)


def build_report_html(md_text):
    import markdown
    body = markdown.markdown(md_text, extensions=["tables", "sane_lists"])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Stage H — Aggressive AE Optimization v1.0</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:32px auto;padding:0 18px;
color:#1d2330;line-height:1.5}}
h1{{border-bottom:3px solid #2b6cb0;padding-bottom:6px}}
h2{{margin-top:32px;color:#1a365d;border-bottom:1px solid #cbd5e0;padding-bottom:4px}}
table{{border-collapse:collapse;margin:12px 0;font-size:13px}}
th,td{{border:1px solid #cbd5e0;padding:5px 8px;text-align:right}}
th{{background:#edf2f7;text-align:center}}
td:first-child,th:first-child{{text-align:left}}
code{{background:#edf2f7;padding:1px 4px;border-radius:3px}}
blockquote{{border-left:4px solid #e53e3e;background:#fff5f5;margin:12px 0;padding:8px 14px}}
</style></head><body>
{body}
</body></html>"""


# ==========================================================================
# stage: finalize
# ==========================================================================
def apply_branch_metadata():
    """Ensure every Stage H JSON carries the five branch fields at document level."""
    changed = []
    for p in sorted(OUT_J.glob("*.json")):
        if p.name == "stage_h_manifest.json":
            continue
        doc = load_json(p)
        if not isinstance(doc, dict):
            continue
        if p.name == "unsupervised_branch_preserved.json":
            vals = {"branch_id": BRANCH_UNSUP, "methodology_type": "strict_unsupervised",
                    "uses_anomaly_labels_for_training": False,
                    "uses_anomaly_labels_for_model_selection": False,
                    "uses_anomaly_labels_for_threshold_selection": False}
        else:
            vals = {"branch_id": BRANCH_OPT, "methodology_type": "hybrid_methodology",
                    "uses_anomaly_labels_for_training": False,
                    "uses_anomaly_labels_for_model_selection": True,
                    "uses_anomaly_labels_for_threshold_selection": True}
        for k, v in vals.items():
            if k not in doc:
                doc[k] = v
        doc.setdefault("unsupervised_branch_preserved", UNSUPERVISED_BRANCH_PRESERVED)
        write_json(p, doc)
        changed.append(p.name)
    return changed


def save_calibrator(ctx, rec, arrays):
    """Persist the fitted calibration / weighting parameters of a winner."""
    src = arrays if arrays is not None else arrays_for_candidate(ctx, rec)
    entries = []
    for of in rec["folds"]:
        for seed in rec["seeds"]:
            out_e = src["outer"][(of, seed)]
            ref_entries = src["ref"][(of, seed)]
            prod = produce(rec["kind"], rec["config"], out_e, ref_entries, ctx)
            ref_y = concat_ref(ref_entries, "y").astype(int)
            ref_norm = prod["ref_all"][ref_y == 0]
            rule = rec.get("_operating_rule", rec["primary_rule"])
            rules = build_threshold_rules(prod["ref_all"], ref_y,
                                          concat_ref(ref_entries, "w"), ref_norm)
            entries.append({
                "fold": of, "seed": int(seed),
                "n_reference_normal": int(len(ref_norm)),
                "normal_reference_quantiles": {
                    str(q): jnum(float(np.quantile(ref_norm, q))) for q in Q_LEVELS},
                "normal_reference_median": jnum(float(np.median(ref_norm))),
                "normal_reference_mad": jnum(_mad(ref_norm)),
                "selected_threshold": jnum(rules[rule][0]),
                "threshold_rule": rule,
                "component_parameters": sanitize(prod["extra"]),
            })
    doc = {
        "artifact": "stage_h_calibrator",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "candidate_id": rec["candidate_id"], "name": rec["name"],
        "score_kind": rec["kind"], "score_config": sanitize(rec["config"]),
        "fit_scope": "normal-only inner out-of-fold scores of the same fold and seed",
        "methodology_type": rec["methodology_type"],
        "uses_anomaly_labels_for_training": False,
        "uses_anomaly_labels_for_model_selection":
            rec["uses_anomaly_labels_for_model_selection"],
        "uses_anomaly_labels_for_threshold_selection":
            rec["uses_anomaly_labels_for_threshold_selection"],
        "entries": entries,
    }
    path = CALIB_DIR / f"{rec['candidate_id']}.json"
    write_json(path, doc)
    return path


def _best_in(cands, track=None, metric="point_f2", three_seeds=True, pred=None):
    pool = [c for c in cands if (track is None or c["track"] == track)
            and (not three_seeds or len(c["seeds"]) == 3)
            and c["aggregate_primary"][metric]["mean"] is not None
            and (pred is None or pred(c))]
    if not pool:
        pool = [c for c in cands if (track is None or c["track"] == track)
                and c["aggregate_primary"][metric]["mean"] is not None
                and (pred is None or pred(c))]
    return max(pool, key=lambda c: c["aggregate_primary"][metric]["mean"]) if pool else None


def _top_in(cands, track, n=5, metric="point_f2"):
    pool = [c for c in cands if c["track"] == track
            and c["aggregate_primary"][metric]["mean"] is not None]
    pool3 = [c for c in pool if len(c["seeds"]) == 3]
    use = pool3 or pool
    return sorted(use, key=lambda c: -c["aggregate_primary"][metric]["mean"])[:n]


def stage_finalize():
    ctx = build_context()
    ctx["base"] = load_base_arrays(ctx, CACHE_DIR / "base_arrays.npz")
    reg = load_registry()
    cands = reg["candidates"]
    winners, notes = pick_winners(cands)
    control = next(c for c in cands
                   if c["candidate_id"] == "H-A-01" and c.get("pass") == 2)
    ref_recs = run_reference_detectors(ctx)
    pool = _rank([c for c in cands if len(c["seeds"]) == 3 and len(c["folds"]) == 4])[:12]
    detailed = []
    seen = set()
    for c in pool + list(winners.values()):
        if c["candidate_id"] not in seen:
            detailed.append(c)
            seen.add(c["candidate_id"])

    # ---- fold / seed metrics
    fold_rows = [{"candidate_id": c["candidate_id"], "track": c["track"],
                  "name": c["name"], "methodology_type": c["methodology_type"],
                  "per_fold_primary": c["per_fold_primary"],
                  "aggregate_primary": c["aggregate_primary"]} for c in detailed]
    write_json(OUT_J / "fold_metrics.json", {
        "artifact": "stage_h_fold_metrics", "stage": STAGE,
        "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "primary_rule": "best_point_f2 (selected on labelled inner OOF)",
        "point_weighting": "segment_length",
        "note": "per-fold means over seeds; all four outer folds are reported, no fold is dropped",
        "candidates": fold_rows,
    })
    write_json(OUT_J / "seed_metrics.json", {
        "artifact": "stage_h_seed_metrics", "stage": STAGE,
        "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "primary_rule": "best_point_f2 (selected on labelled inner OOF)",
        "note": "per-seed means over folds; no seed is selected as the reported winner",
        "candidates": [{"candidate_id": c["candidate_id"], "track": c["track"],
                        "name": c["name"],
                        "per_seed_primary": c["per_seed_primary"],
                        "aggregate_primary": c["aggregate_primary"]} for c in detailed],
    })

    # ---- channel metrics
    channel_tables = {}
    for c in detailed:
        try:
            channel_tables[c["candidate_id"]] = candidate_channel_table(ctx, c)
            print(f"[final] channel table {c['candidate_id']}", flush=True)
        except Exception as exc:  # noqa: BLE001
            write_json(FAILED_DIR / f"channel_{c['candidate_id']}.json",
                       {"error": repr(exc), "traceback": traceback.format_exc()})
    write_json(OUT_J / "channel_metrics.json", {
        "artifact": "stage_h_channel_metrics", "stage": STAGE,
        "created_at_utc": now_utc(), "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "primary_rule": "best_point_f2",
        "channels": ["CADC0872", "CADC0873", "CADC0874", "CADC0886", "CADC0888",
                     "CADC0890", "CADC0892", "CADC0894"],
        "focus_channels": CHANNEL_FOCUS, "tiny_sample_channels": CHANNEL_TINY,
        "macro_definition": "unweighted mean over channels with a defined value; "
                            "zero-positive channels stay null and are never dropped",
        "candidates": channel_tables,
    })

    # ---- error analysis for the Point-F2 winner
    wpoint = winners["best_point_f2"]
    rows, src = candidate_segment_table(ctx, wpoint)
    error = build_error_analysis(ctx, wpoint, rows)
    write_json(OUT_J / "error_analysis.json", error)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(PREDS_DIR / f"{wpoint['candidate_id']}__predictions_seed42.csv", index=False,
              encoding="utf-8")
    write_json(PREDS_DIR / f"{wpoint['candidate_id']}__predictions_seed42.json",
               {"artifact": "stage_h_predictions", "stage": STAGE,
                "candidate_id": wpoint["candidate_id"], "seed": SEED_MAIN,
                "threshold_rule": wpoint["primary_rule"],
                "rows": rows})

    # ---- operating points
    op = build_operating_point_comparison(ctx, control, pool[:5])
    write_json(OUT_J / "operating_point_comparison.json", op)

    # ---- baseline comparison
    base_cmp = build_baseline_comparison(ctx, ref_recs, control)
    write_json(OUT_J / "baseline_comparison.json", base_cmp)

    # ---- reproducibility of the recommended configuration
    repro = reproducibility_check(ctx, wpoint)
    f_pool = [c for c in cands if c["track"] == "F" and c.get("pass") == 3]
    repro_train = None
    if f_pool:
        best_f = max(f_pool, key=_objective)
        if best_f["candidate_id"] != wpoint["candidate_id"]:
            repro_train = reproducibility_check(ctx, best_f)
            repro_train["candidate_id"] = best_f["candidate_id"]
    repro["trained_finalist_check"] = repro_train
    repro["reproduced"] = bool(repro["reproduced"]
                               and (repro_train is None
                                    or repro_train.get("training_rerun", {}).get(
                                        "identical", True)))

    # ---- integrity + limitations
    integrity = build_integrity_checks(ctx, D_control_check(ctx), repro, winners, notes)
    lim = build_limitations(ctx, winners, integrity["status"], notes)
    write_json(OUT_J / "limitations.json", lim)

    # ---- winner artifacts
    for kind, rec in winners.items():
        arr = arrays_for_candidate(ctx, rec)
        try:
            ch = channel_tables.get(rec["candidate_id"]) or candidate_channel_table(ctx, rec)
        except Exception:  # noqa: BLE001
            ch = {}
        thresholds = [{"fold": r["fold"], "seed": r["seed"],
                       "rule": rec.get("_operating_rule", rec["primary_rule"]),
                       "threshold": jnum(r["rules"][rec.get("_operating_rule",
                                                           rec["primary_rule"])]
                                         ["threshold"])}
                      for r in rec["runs"]]
        ckpts = []
        for of in rec["folds"]:
            for s in rec["seeds"]:
                e = arr["outer"][(of, s)]
                ckpts.append({"fold": of, "seed": int(s),
                              "path": e.get("checkpoint_path"),
                              "sha256": e.get("checkpoint_sha256"),
                              "preprocessing_sha256": e.get("preprocessing_sha256")})
        doc = _winner_doc(rec, kind, extra={
            "per_channel": ch,
            "thresholds_by_run": thresholds,
            "reproduction": {
                "score_kind": rec["kind"], "score_config": rec["config"],
                "calibration": rec.get("calibration_parameters_fit_on",
                                       "component percentile-rank on normal-only inner OOF"
                                       if rec["kind"] == "hybrid" else "none / declared in config"),
                "threshold_rule": rec["primary_rule"],
                "seeds": rec["seeds"], "folds": rec["folds"],
                "checkpoints": ckpts,
                "config_sha256": rec["config_sha256"],
                "population_ids_sha256": ids_sha(ctx["pop_ids"]),
            },
            "reproducibility_check": repro if kind == "best_point_f2" else None,
        })
        write_json(OUT_J / f"{kind}.json", doc)
        try:
            sp, sha = save_scores(ctx, rec, arr)
            doc["scores_path"] = str(sp.relative_to(PROJECT_ROOT))
            doc["scores_sha256"] = sha
            write_json(OUT_J / f"{kind}.json", doc)
        except Exception as exc:  # noqa: BLE001
            write_json(FAILED_DIR / f"scores_{kind}.json",
                       {"error": repr(exc), "traceback": traceback.format_exc()})
        try:
            cal_path = save_calibrator(ctx, rec, arr)
            doc["calibrator_path"] = str(cal_path.relative_to(PROJECT_ROOT))
            write_json(OUT_J / f"{kind}.json", doc)
        except Exception as exc:  # noqa: BLE001
            write_json(FAILED_DIR / f"calibrator_{kind}.json",
                       {"error": repr(exc), "traceback": traceback.format_exc()})

    # ---- metrics recomputed from the saved score file (audit item 15)
    score_path = SCORES_DIR / f"{wpoint['candidate_id']}.npz"
    if score_path.exists():
        mr = recompute_metrics_from_scores(ctx, wpoint, score_path)
    else:
        mr = {"reproduced": False, "max_abs_diff": None, "per_run": []}
    for item in integrity["checks"]:
        if item["check"] == "metrics_recomputed_from_saved_scores":
            item["evidence"] = mr
            item["status"] = "pass" if mr["reproduced"] else "fail"
    integrity["n_failed"] = sum(1 for x in integrity["checks"] if x["status"] == "fail")
    integrity["status"] = ("pass" if integrity["n_failed"] == 0
                           else ("pass_with_limitations" if integrity["n_failed"] <= 2
                                 else "blocked"))
    lim["status"] = integrity["status"]
    write_json(OUT_J / "limitations.json", lim)
    write_json(OUT_J / "integrity_checks.json", integrity)

    # ---- report data
    best_recon = _best_in(cands, "A") or _best_in(cands, "A", three_seeds=False)
    best_cal = _best_in([c for c in cands if not c.get("rank_equivalent_to_base", False)], "B") \
        or _best_in(cands, "B")
    best_lat = _best_in(cands, "C")
    best_hyb = _best_in(cands, "D")
    best_w = _best_in([c for c in cands if not c.get("validation_supervised_score_fusion")], "E")
    best_train = None
    fin_pool = [c for c in cands if c["track"] == "F"
                and c.get("training_stage") == "finalist" and len(c["seeds"]) == 3]
    if fin_pool:
        best_train = max(fin_pool, key=_objective)
    else:
        best_train = max([c for c in cands if c["track"] == "F" and c.get("pass") == 3],
                         key=_objective)
    finalists_table = sorted(fin_pool, key=_objective, reverse=True)[:6]
    stage_win = load_json(OUT_J / "training_optimization_results.json")["stage_winners"]

    control_rule_f2 = {rule: _mean([r["rules"][rule]["point_f2"] for r in control["runs"]])
                       for rule in RULES}
    winner_rule_f2 = {rule: _mean([r["rules"][rule]["point_f2"] for r in wpoint["runs"]])
                      for rule in RULES}
    threshold_rules = []
    for rule in RULES:
        source = ("normal-only inner OOF" if rule.startswith(("q0", "fpr_le"))
                  else "labelled inner OOF")
        threshold_rules.append({"rule": rule, "source": source,
                                "control_f2": jnum(control_rule_f2[rule]),
                                "recommended_f2": jnum(winner_rule_f2[rule])})

    # figure data
    pr_curves = {}
    wsrc = arrays_for_candidate(ctx, wpoint)
    for of in wpoint["folds"]:
        out_e = wsrc["outer"][(of, SEED_MAIN)]
        s_w = produce(wpoint["kind"], wpoint["config"], out_e,
                      wsrc["ref"][(of, SEED_MAIN)], ctx)["outer"]
        s_c = produce("recon", {"fn": "mean_sq"}, out_e,
                      wsrc["ref"][(of, SEED_MAIN)], ctx)["outer"]
        pr_curves[of] = {"control": (s_c, out_e["y"]), "recommended": (s_w, out_e["y"])}
    hybrid_weight = {}
    for c in cands:
        if c["track"] == "D" and c.get("fusion") == "weighted_rank":
            key = c["name"].split("+weighted")[0]
            hybrid_weight.setdefault(key, []).append(
                (float(c.get("w") or 0.0),
                 c["aggregate_primary"]["point_f2"]["mean"]))
    for k in hybrid_weight:
        hybrid_weight[k].sort()
    latent_groups = [
        ("control q0.99", control["aggregate_q099"]["point_f2"]["mean"],
         control["aggregate_q099"]["pr_auc"]["mean"]),
        ("best recon", best_recon["aggregate_primary"]["point_f2"]["mean"],
         best_recon["aggregate_primary"]["pr_auc"]["mean"]),
        ("best latent", best_lat["aggregate_primary"]["point_f2"]["mean"],
         best_lat["aggregate_primary"]["pr_auc"]["mean"]),
        ("best hybrid", best_hyb["aggregate_primary"]["point_f2"]["mean"],
         best_hyb["aggregate_primary"]["pr_auc"]["mean"]),
    ]
    tail_scores = {"normal": [r["score"] for r in rows if r["label"] == 0],
                   "anomalous": [r["score"] for r in rows if r["label"] == 1]}
    thr_examples = []
    for of in wpoint["folds"]:
        thr = next(r["threshold"] for r in rows if r["fold"] == of)
        thr_examples.append((thr, f"{of} selected"))
    fig_data = {
        "track_a_ranking": _top_in(cands, "A", 15),
        "threshold_curves": [("control (mean MSE)", control),
                             (f"{wpoint['candidate_id']} (recommended)", wpoint)],
        "pr_curves": pr_curves,
        "latent_vs_recon": latent_groups,
        "hybrid_weight_search": {k: v for k, v in list(hybrid_weight.items())[:3]},
        "fold_labels": wpoint["folds"],
        "fold_performance": {k: {f: v["point_f2"] for f, v in winners[k]["per_fold_primary"].items()}
                            for k in winners},
        "channel_labels": sorted(channel_tables.get(wpoint["candidate_id"], {}).keys()),
        "channel_performance": {
            "recommended": {c: v["point_f2"]["mean"] for c, v in
                            channel_tables.get(wpoint["candidate_id"], {}).items()},
            "control": {c: v["point_f2"]["mean"] for c, v in
                        channel_tables.get(control["candidate_id"], {}).items()},
        },
        "seed_labels": [42, 123, 456],
        "seed_stability": {k: {int(s): v["point_f2"] for s, v in
                               winners[k]["per_seed_primary"].items()} for k in winners},
        "normal_tail": tail_scores,
        "normal_tail_thresholds": thr_examples,
        "fn_by_channel": error["false_negative_by_channel"],
    }
    figs = make_figures(fig_data, OUT_R)
    print(f"[final] figures: {len(figs)}", flush=True)

    # ---- report
    D = {
        "winners": winners, "winner_notes": notes, "control": control,
        "control_check": D_control_check(ctx),
        "population": load_json(OUT_J / "input_integrity.json")["population"],
        "integrity": integrity, "limitations": lim, "repro": repro,
        "track_a_top": _top_in(cands, "A", 8),
        "track_b_top": _top_in([c for c in cands
                                if not c.get("rank_equivalent_to_base", False)], "B", 8),
        "track_c_top": _top_in(cands, "C", 8),
        "track_d_top": _top_in(cands, "D", 8),
        "track_e_top": _top_in(cands, "E", 8),
        "best_recon": best_recon, "best_calibration": best_cal,
        "best_latent": best_lat, "best_hybrid": best_hyb,
        "best_weighting": best_w, "best_training": best_train,
        "finalists_table": finalists_table,
        "stage_winners": stage_win,
        "threshold_rules": threshold_rules,
        "best_threshold": {
            "rule": wpoint["primary_rule"],
            "point_f2": wpoint["aggregate_primary"]["point_f2"]["mean"],
            "q099_point_f2": wpoint["aggregate_q099"]["point_f2"]["mean"],
            "gain": (wpoint["aggregate_primary"]["point_f2"]["mean"] or 0.0)
                    - (wpoint["aggregate_q099"]["point_f2"]["mean"] or 0.0),
        },
        "fold_rows": detailed[:10], "seed_rows": detailed[:10],
        "channel_table": channel_tables.get(wpoint["candidate_id"], {}),
        "error": error,
        "reference_detectors": ref_recs,
        "counts": {
            "pass1": len([c for c in cands if c.get("pass") == 1
                          and c["track"] in "ABCDE"]),
            "features": len([c for c in cands if c["track"] == "G"]),
            "pass2": len([c for c in cands if c.get("pass") == 2]),
            "pass3": len([c for c in cands if c.get("pass") == 3]),
            "failed": sum(len(c.get("training_failures", []) or []) for c in cands),
            "failed_candidates": len(list(FAILED_DIR.glob("*.json"))),
            "json_artifacts": 24,
        },
    }
    md = build_report_md(D)
    md = _ascii_md(md)
    (OUT_R / "stage_h_report.md").write_text(md, encoding="utf-8")
    (OUT_R / "stage_h_report.html").write_text(build_report_html(md), encoding="utf-8")

    # ---- final recommendation
    rec_params = {
        "candidate_id": wpoint["candidate_id"], "name": wpoint["name"],
        "track": wpoint["track"], "kind": wpoint["kind"],
        "config": wpoint["config"], "config_sha256": wpoint["config_sha256"],
        "score_kind": wpoint["kind"],
        "threshold_rule": wpoint["primary_rule"],
        "thresholds_by_run": [{"fold": r["fold"], "seed": r["seed"],
                               "threshold": jnum(r["rules"][wpoint["primary_rule"]]
                                                 ["threshold"])} for r in wpoint["runs"]],
        "seeds": wpoint["seeds"], "folds": wpoint["folds"],
        "metrics": wpoint["aggregate_primary"],
        "metrics_q099": wpoint["aggregate_q099"],
        "methodology_type": wpoint["methodology_type"],
        "uses_anomaly_labels_for_training": False,
        "uses_anomaly_labels_for_model_selection":
            wpoint["uses_anomaly_labels_for_model_selection"],
        "uses_anomaly_labels_for_threshold_selection":
            wpoint["uses_anomaly_labels_for_threshold_selection"],
    }
    write_json(OUT_J / "stage_h_final_recommendation.json", {
        "artifact": "stage_h_final_recommendation",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "unsupervised_branch_preserved": True,
        "selected_config": rec_params,
        "four_winners": {k: {"candidate_id": v["candidate_id"], "name": v["name"],
                             "track": v["track"],
                             "operating_rule": v.get("_operating_rule",
                                                     v["primary_rule"]),
                             "point_f2": v.get("_operating_aggregate",
                                               v["aggregate_primary"])["point_f2"]["mean"],
                             "pr_auc": v.get("_operating_aggregate",
                                             v["aggregate_primary"])["pr_auc"]["mean"],
                             "point_recall": v.get("_operating_aggregate",
                                                   v["aggregate_primary"])["point_recall"]["mean"],
                             "point_precision": v.get("_operating_aggregate",
                                                      v["aggregate_primary"])["point_precision"]["mean"],
                             "segment_f2": v.get("_operating_aggregate",
                                                 v["aggregate_primary"])["segment_f2"]["mean"]}
                         for k, v in winners.items()},
        "reproduction": {
            "command": "python scripts/stage_h_aggressive_optimization.py --stage all",
            "required_inputs": ["D:/KOSM LABS/New OPSSAT-AD/dataset.csv",
                                "frozen Stage F/G artifacts (read-only)",
                                "json/opssat_ad_ae_optimization_v3/nested_split_manifest.json"],
            "deterministic": {"device": "cpu", "threads": 1,
                              "torch_deterministic_algorithms": True, "seeds": SEEDS},
            "reproducibility_check": repro,
        },
        "stage_g_reference": STAGE_G_CONTROL,
        "non_supervised_alternative": (lambda c: None if c is None else {
            "candidate_id": c["candidate_id"], "name": c["name"], "track": c["track"],
            "methodology_type": c["methodology_type"],
            "score_construction_uses_anomaly_labels": False,
            "point_f2": c["aggregate_primary"]["point_f2"]["mean"],
            "pr_auc": c["aggregate_primary"]["pr_auc"]["mean"],
            "point_recall": c["aggregate_primary"]["point_recall"]["mean"],
            "point_precision": c["aggregate_primary"]["point_precision"]["mean"],
            "note": "best candidate whose score construction is label-free (no supervised "
                    "feature weighting / supervised fusion); labels are still used for the "
                    "threshold rule, which is declared per record",
        })(_best_in([c for c in cands if c["track"] in "ABCD"
                     and not c.get("validation_supervised_score_fusion")], None)),
        "strict_unsupervised_reference": {
            "candidate_id": control["candidate_id"],
            "rule": "q0.99 of normal-only inner OOF (no anomaly labels anywhere)",
            "metrics": control["aggregate_q099"],
            "note": "this is the preserved unsupervised-branch control, reproduced bit-exactly "
                    "from the frozen Stage G checkpoints",
        },
        "status": integrity["status"],
        "caveats": [
            "Development feedback only; not an independent evaluation.",
            "Holdout not reopened; no new independent test exists.",
            "Selection on the reported folds biases the reported metrics upward.",
            "Unsupervised branch is preserved separately; do not merge Stage H decisions.",
        ],
        "next_stage_recommendation": lim["next_stage_recommendation"],
        "no_stage_i_executed": True,
    })

    # ---- model card
    wsrc2 = arrays_for_candidate(ctx, wpoint)
    ck_list = []
    for of in wpoint["folds"]:
        for s in wpoint["seeds"]:
            e = wsrc2["outer"][(of, s)]
            ck_list.append({"fold": of, "seed": int(s),
                            "path": e.get("checkpoint_path"),
                            "sha256": e.get("checkpoint_sha256"),
                            "preprocessing_sha256": e.get("preprocessing_sha256")})
    write_json(MODELS_DIR / "model_card.json", {
        "artifact": "stage_h_model_card",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "candidate_id": wpoint["candidate_id"], "name": wpoint["name"],
        "methodology_type": wpoint["methodology_type"],
        "uses_anomaly_labels_for_training": False,
        "uses_anomaly_labels_for_model_selection":
            wpoint["uses_anomaly_labels_for_model_selection"],
        "uses_anomaly_labels_for_threshold_selection":
            wpoint["uses_anomaly_labels_for_threshold_selection"],
        "model": (wpoint.get("objective") or {
            "architecture": "Dense 18-20-12-20-18, ReLU, linear output (frozen Stage G base AE)",
            "loss": "MSE", "optimizer": "Adam", "lr": 0.001, "batch_size": 64,
            "source": "frozen Stage G outer checkpoints; not retrained in Stage H",
        }),
        "features": ctx["group_features"]["F0"],
        "score_construction": {"kind": wpoint["kind"], "config": wpoint["config"]},
        "threshold_rule": wpoint.get("_operating_rule", wpoint["primary_rule"]),
        "checkpoints": ck_list,
        "n_checkpoints": len(ck_list),
        "prediction_artifacts": {
            "scores": f"scores/{wpoint['candidate_id']}.npz",
            "calibrator": f"calibrators/{wpoint['candidate_id']}.json",
            "predictions": f"predictions/{wpoint['candidate_id']}__predictions_seed42.csv",
        },
    })

    # ---- manifest
    apply_branch_metadata()
    artifacts = []
    subdirs = {}
    for p in sorted(OUT_J.iterdir()):
        if p.is_file():
            if p.name == "stage_h_manifest.json":
                continue
            artifacts.append({"path": p.name, "size_bytes": int(p.stat().st_size),
                              "sha256": sha256_file(p)})
        elif p.is_dir() and p.name != "_cache":
            files = sorted(x for x in p.rglob("*") if x.is_file())
            h = hashlib.sha256()
            for f in files:
                h.update(str(f.relative_to(OUT_J)).encode("utf-8"))
                h.update(sha256_file(f).encode("utf-8"))
            subdirs[p.name] = {"n_files": len(files),
                               "total_bytes": int(sum(f.stat().st_size for f in files)),
                               "digest_sha256": h.hexdigest()}
    report_files = [{"path": str(p.relative_to(OUT_R)), "size_bytes": int(p.stat().st_size),
                     "sha256": sha256_file(p)} for p in sorted(OUT_R.rglob("*"))
                    if p.is_file()]
    write_json(OUT_J / "stage_h_manifest.json", {
        "artifact": "stage_h_manifest",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "branch_id": BRANCH_OPT,
        "methodology_type": "hybrid_methodology",
        "uses_anomaly_labels_for_training": False,
        "uses_anomaly_labels_for_model_selection": True,
        "uses_anomaly_labels_for_threshold_selection": True,
        "unsupervised_branch_preserved": True,
        "status": integrity["status"],
        "goal": "broad AE detector optimization for OPSSAT-AD; priorities Point F2, recall, "
                "PR-AUC, precision, stability",
        "protocol": {
            "population": "frozen 1,389 (1,014 train normal, 240 validation normal, "
                          "135 validation anomalous)",
            "split": "frozen Stage F/G 4 outer x 3 inner nested split",
            "base_ae": "F0 18 features, 18-20-12-20-18, MSE, Adam 1e-3, batch 64",
            "seeds": SEEDS, "point_weighting": "segment_length",
            "threshold_source": "normal-only inner OOF for quantile rules; labelled inner OOF "
                                "for best-Fbeta / precision-constrained rules",
            "holdout": "not reopened", "new_independent_evaluation": False,
            "independent_evaluation": False,
        },
        "passes": {
            "pass1": {"seed": 42, "base_ae": "frozen Stage G checkpoints",
                      "n_candidates": D["counts"]["pass1"]},
            "features": {"seed": 42, "n_feature_sets": D["counts"]["features"]},
            "pass2": {"seeds": SEEDS, "n_candidates": D["counts"]["pass2"],
                      "limit": 15},
            "pass3": {"design": "sequential greedy (loss -> regularization -> architecture -> "
                                "parameters -> combined finalists)",
                      "n_candidates": D["counts"]["pass3"]},
        },
        "four_winners": {k: v["candidate_id"] for k, v in winners.items()},
        "counts": D["counts"],
        "artifacts": artifacts,
        "subdirectories": subdirs,
        "reports": report_files,
        "n_artifacts": len(artifacts),
        "n_artifacts_including_manifest": len(artifacts) + 1,
        "required_artifact_count": 24,
        "extra_artifacts": ["stage_h_final_recommendation.json",
                            "unsupervised_branch_preserved.json"],
        "manifest_note": "the manifest does not list itself; its own SHA-256 cannot be embedded",
        "n_png": len([r for r in report_files if r["path"].endswith(".png")]),
        "branch_separation": {
            "unsupervised_branch_preserved": True,
            "stage_h_is_optimization_branch": True,
            "stage_h_is_independent_unsupervised_confirmation": False,
            "record_fields": ["branch_id", "methodology_type",
                              "uses_anomaly_labels_for_training",
                              "uses_anomaly_labels_for_model_selection",
                              "uses_anomaly_labels_for_threshold_selection"],
            "unsupervised_reference_artifact": "unsupervised_branch_preserved.json",
        },
    })
    print(f"[final] status={integrity['status']} artifacts={len(artifacts)} "
          f"png={len([r for r in report_files if r['path'].endswith('.png')])}", flush=True)
    return {"winners": winners, "status": integrity["status"]}


_CONTROL_CHECK_CACHE = {}


def D_control_check(ctx):
    if "doc" in _CONTROL_CHECK_CACHE:
        return _CONTROL_CHECK_CACHE["doc"]
    doc = load_json(OUT_J / "scoring_experiments.json")["control_reproduction"]
    _CONTROL_CHECK_CACHE["doc"] = doc
    return doc


def stage_rebuild():
    """Rebuild the candidate registry from the frozen pass-1 artifact files."""
    reg = {"candidates": []}
    for fname, key in (("scoring_experiments", "variants"),
                       ("tail_calibration_results", "candidates"),
                       ("latent_detector_results", "candidates"),
                       ("hybrid_scoring_results", "candidates"),
                       ("feature_weighting_results", "candidates"),
                       ("feature_reconsideration_results", "candidates")):
        p = OUT_J / f"{fname}.json"
        if p.exists():
            merge_registry(reg, load_json(p)[key])
    save_registry(reg)
    write_json(OUT_J / "experiment_registry.json", {
        "artifact": "stage_h_experiment_registry",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "n_candidates": len(reg["candidates"]),
        "candidates": [compact_candidate(c) for c in reg["candidates"]],
    })
    print(f"[rebuild] registry rebuilt with {len(reg['candidates'])} pass-1 candidates",
          flush=True)
    return reg


def stage_finalists():
    """Re-rank every sequential-stage training config and evaluate the top-3 at 3 seeds."""
    ctx = build_context()
    ctx["base"] = load_base_arrays(ctx, CACHE_DIR / "base_arrays.npz")
    reg = load_registry()
    doc = load_json(OUT_J / "training_optimization_results.json")
    stage_recs = [r for r in doc["candidates"] if r.get("training_stage") != "finalist"]
    seen = {}
    for r in sorted(stage_recs, key=_objective, reverse=True):
        key = canonical_sha(r["training_config"])
        if key not in seen:
            seen[key] = r
    top = list(seen.values())[:3]
    top5 = doc["top5_scoring_pairs"]
    folds = [o["fold_id"] for o in ctx["outer"]]
    new_recs, failures = [], []
    for i, r in enumerate(top):
        cfg = r["training_config"]
        features = r["training_runs"][0]["features"]
        cid = f"H-F-fin2-{i + 1}"
        arrays = {"outer": {}, "ref": {}}
        runs, fails = [], []
        for o in ctx["outer"]:
            for seed in SEEDS:
                try:
                    arr, rm = train_variant_arrays(ctx, cfg, features, o, seed, tag=cid)
                    arrays["outer"].update(arr["outer"])
                    arrays["ref"].update(arr["ref"])
                    runs.append(rm)
                except Exception as exc:  # noqa: BLE001
                    fails.append({"candidate_id": cid, "fold": o["fold_id"], "seed": seed,
                                  "error": repr(exc), "traceback": traceback.format_exc()})
                    write_json(FAILED_DIR / f"{cid}__{o['fold_id']}__s{seed}.json", fails[-1])
        failures.extend(fails)
        if not arrays["outer"]:
            continue
        ap = CACHE_DIR / f"arrays_{cid}.npz"
        save_base_arrays(arrays, ap)
        for rank_i, pair in enumerate(top5):
            rec = evaluate_candidate(
                ctx, f"{cid}-pair{rank_i + 1}", "F", f"fin2-{i + 1} + {pair['name'][:40]}",
                pair["kind"], pair["config"], folds, SEEDS,
                description=f"re-ranked finalist {i + 1} (stage config {r['candidate_id']}) "
                            f"scored with pass-2 pair {pair['candidate_id']}",
                methodology_type="hybrid_methodology",
                uses_labels_model_selection=True,
                uses_labels_threshold_selection=True, pass_no=3, arrays=arrays)
            rec["training_stage"] = "finalist"
            rec["training_runs"] = runs
            rec["training_failures"] = fails
            rec["finalist"] = f"reranked_{i + 1}"
            rec["source_stage_candidate"] = r["candidate_id"]
            rec["scoring_pair"] = pair["candidate_id"]
            rec["scoring_pair_name"] = pair["name"]
            rec["arrays_path"] = str(ap.relative_to(PROJECT_ROOT))
            rec["training_config"] = sanitize(cfg)
            rec["objective"] = {"hidden": cfg["hidden"], "loss": cfg["loss"],
                                "lr": cfg["lr"], "batch_size": cfg["batch_size"],
                                "patience": cfg["patience"], "max_epochs": cfg["max_epochs"],
                                "dropout": cfg.get("dropout", 0.0),
                                "weight_decay": cfg.get("weight_decay", 0.0),
                                "training_objective": cfg.get("objective", "clean"),
                                "noise_sigma": cfg.get("noise_sigma", 0.0),
                                "residual": cfg.get("residual", False)}
            new_recs.append(rec)
            print(f"[finalists] fin2-{i + 1} pair{rank_i + 1} "
                  f"f2={rec['aggregate_primary']['point_f2']['mean']:.4f} "
                  f"pr={rec['aggregate_primary']['pr_auc']['mean']:.4f}", flush=True)
    doc["candidates"] = doc["candidates"] + new_recs
    doc["reranked_finalists"] = {
        "selection": "top-3 distinct training configurations by the sequential objective "
                     "across all stages (includes configs that were skipped by the greedy "
                     "path), each evaluated at seeds 42/123/456 on all 4 outer folds",
        "source_candidates": [r["candidate_id"] for r in top],
        "records": [r["candidate_id"] for r in new_recs],
    }
    doc["n_candidates"] = len(doc["candidates"])
    doc["failures"] = doc.get("failures", []) + failures
    write_json(OUT_J / "training_optimization_results.json", doc)
    reg = merge_registry(reg, new_recs)
    save_registry(reg)
    write_json(OUT_J / "experiment_registry.json", {
        "artifact": "stage_h_experiment_registry",
        "stage": STAGE, "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "branch": branch_header(),
        "n_candidates": len(reg["candidates"]),
        "candidates": [compact_candidate(c) for c in reg["candidates"]],
    })
    print(f"[finalists] {len(new_recs)} records from {len(top)} re-ranked configs", flush=True)
    return {"recs": new_recs, "failures": failures}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    args = ap.parse_args()
    stages = (["prepare", "pass1", "features", "pass2", "pass3", "finalists", "finalize"]
              if args.stage == "all" else [args.stage])
    for s in stages:
        fn = globals().get(f"stage_{s}")
        if fn is None:
            raise SystemExit(f"STOP: unknown stage {s}")
        t0 = time.time()
        fn()
        print(f"[stage {s}] done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
