#!/usr/bin/env python3
"""Read-only integrity check for the canonical Lab 5 package.

Run from anywhere:

    python verify_artifacts.py

The script never trains, never writes into the project and never touches the
source working directory. It verifies:

  1. the presence of the required data, report and Stage J artifact files;
  2. the dataset files and their row/column/label counts;
  3. the frozen split and the evaluation segment ids;
  4. the feature cache and the fitted scaler;
  5. the trained checkpoints;
  6. the headline metrics and the confusion matrix, recomputed from the saved
     evaluation predictions;
  7. the presence of the reports, tables and figures;
  8. the absence of absolute source-machine paths in code, JSON, CSV and reports;
  9. basic hygiene (no environments, caches or archives).

Exit code 0 means every check passed.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
J = ROOT / "json" / "round_j_architecture_benchmark"
R = ROOT / "reports"

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        detail = fn()
        RESULTS.append((name, True, detail or ""))
    except Exception as exc:  # noqa: BLE001 - the report must list every failure
        RESULTS.append((name, False, f"{type(exc).__name__}: {exc}"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ids_sha(ids) -> str:
    text = "\n".join(str(int(value)) for value in sorted(ids))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def close(actual: float, expected: float, tol: float = 1e-6) -> bool:
    return abs(float(actual) - float(expected)) <= tol


# --------------------------------------------------------------------------
# 1. Core files
# --------------------------------------------------------------------------
def check_core_files() -> str:
    required = [
        ROOT / "README.md",
        ROOT / "requirements.txt",
        ROOT / ".gitignore",
        ROOT / "verify_artifacts.py",
        ROOT / "data" / "raw" / "dataset.csv",
        ROOT / "data" / "raw" / "segments.csv",
        ROOT / "data" / "raw" / "LICENSE",
        R / "5 lab.html",
        R / "5 lab_codecore.html",
        R / "5 lab.txt",
        R / "5 lab_codecore.txt",
        J / "stage_j_final_summary.json",
        J / "split_manifest.json",
        J / "evaluation_predictions.csv",
        J / "evaluation_scores.csv",
        J / "operating_point_comparison.json",
        J / "ranking_comparison.json",
        J / "stability_comparison.json",
        J / "bootstrap_comparison.json",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    assert not missing, "missing required files: " + ", ".join(missing)
    empty = [str(path.relative_to(ROOT)) for path in required if path.stat().st_size == 0]
    assert not empty, "empty required files: " + ", ".join(empty)
    return f"{len(required)} required files present"


# --------------------------------------------------------------------------
# 2. Dataset
# --------------------------------------------------------------------------
def check_dataset() -> str:
    import pandas as pd

    dataset = pd.read_csv(ROOT / "data" / "raw" / "dataset.csv")
    assert dataset.shape == (2123, 23), f"dataset.csv shape {dataset.shape}"
    assert dataset["segment"].is_unique, "segment ids are not unique"
    labels = dataset["anomaly"].value_counts().to_dict()
    assert labels == {0: 1689, 1: 434}, f"label counts {labels}"
    assert dataset["channel"].nunique() == 9, "expected 9 channels"

    segments = pd.read_csv(ROOT / "data" / "raw" / "segments.csv")
    assert segments.shape == (303493, 8), f"segments.csv shape {segments.shape}"
    assert segments["segment"].nunique() == 2123, "segment count in segments.csv"
    sampling = segments["sampling"].value_counts().to_dict()
    assert sampling == {1: 237165, 5: 66328}, f"sampling counts {sampling}"
    return "2,123 segments / 303,493 points / 1,689 normal + 434 anomalous"


# --------------------------------------------------------------------------
# 3. Split
# --------------------------------------------------------------------------
def check_split() -> str:
    import pandas as pd

    manifest = load_json(J / "split_manifest.json")
    expected = {
        "train_normal": 1014,
        "normal_calibration": 121,
        "evaluation_normal": 119,
        "evaluation_anomalous": 135,
        "evaluation_total": 254,
    }
    assert manifest["expected_counts"] == expected, manifest["expected_counts"]
    for name, count in expected.items():
        assert manifest["partitions"][name]["n"] == count, name
    assert manifest["all_pass"] is True
    assert all(manifest["checks"].values()), manifest["checks"]
    assert manifest["holdout"]["used"] is False, manifest["holdout"]
    assert "392-segment holdout" in manifest["holdout"]["note"], manifest["holdout"]
    assert manifest["comparable_to_lab5"] is False

    predictions = pd.read_csv(J / "evaluation_predictions.csv")
    best = predictions[predictions["candidate_id"] == "A7-L4__s123"]
    assert len(best) == 254, f"A7-L4__s123 predictions: {len(best)}"
    assert ids_sha(best["segment_id"]) == manifest["partitions"]["evaluation_total"]["ids_sha256"]

    scaler = load_json(J / "scalers" / "CFG00_standard_scaler.json")
    assert scaler["n_fit"] == 1014
    assert scaler["fit_ids_sha256"] == manifest["partitions"]["train_normal"]["ids_sha256"]
    return "1,014 train / 121 calibration / 254 evaluation (119 + 135), holdout 392 unused"


# --------------------------------------------------------------------------
# 4. Features and scaler
# --------------------------------------------------------------------------
def check_features() -> str:
    import numpy as np

    cache_path = (
        ROOT
        / "json"
        / "opssat_ad_ae_optimization_v3"
        / "stage_f_feature_screening"
        / "_cache"
        / "feature_matrix_raw.npz"
    )
    with np.load(cache_path, allow_pickle=True) as cache:
        values = cache["values"]
        columns = [str(column) for column in cache["columns"]]
        segment_ids = cache["segment_ids"]
    assert values.shape == (1389, 65), f"feature matrix shape {values.shape}"
    assert len(segment_ids) == 1389
    assert len(columns) == 65

    scaler = load_json(J / "scalers" / "CFG00_standard_scaler.json")
    assert len(scaler["features"]) == 18, len(scaler["features"])
    assert all(feature in columns for feature in scaler["features"])
    return "1,389 x 65 cache; 18 CFG00 features fitted on 1,014 normal segments"


# --------------------------------------------------------------------------
# 5. Checkpoints
# --------------------------------------------------------------------------
def check_checkpoints() -> str:
    import torch

    checkpoints = sorted((J / "checkpoints").rglob("*.pt"))
    assert len(checkpoints) == 39, f"expected 39 checkpoints, found {len(checkpoints)}"
    payload = torch.load(
        J / "checkpoints" / "A7-L4" / "A7-L4__s123.pt",
        map_location="cpu",
        weights_only=False,
    )
    for key in ("state_dict", "input_dim", "hidden", "latent", "seed", "features", "scaler_sha256"):
        assert key in payload, f"checkpoint key missing: {key}"
    assert payload["input_dim"] == 18
    assert payload["hidden"] == [24]
    assert payload["latent"] == 4
    assert payload["seed"] == 123
    assert len(payload["features"]) == 18

    scaler = load_json(J / "scalers" / "CFG00_standard_scaler.json")
    canonical = hashlib.sha256(
        json.dumps(scaler, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert payload["scaler_sha256"] == canonical, "checkpoint/scaler hash mismatch"
    return f"39 checkpoints load; A7-L4__s123 VAE latent 4, 18 inputs, scaler hash matches"


# --------------------------------------------------------------------------
# 6. Metrics and confusion matrix
# --------------------------------------------------------------------------
def check_metrics() -> str:
    import pandas as pd

    summary = load_json(J / "stage_j_final_summary.json")
    assert summary["verdict"] == "PASS"
    assert summary["comparable_to_lab5"] is False
    assert summary["counts"] == {
        "train_normal": 1014,
        "normal_calibration": 121,
        "evaluation_normal": 119,
        "evaluation_anomalous": 135,
        "evaluation_total": 254,
        "ae_variants": 13,
        "ae_runs": 39,
        "baselines": 16,
        "candidates": 55,
    }, summary["counts"]
    assert summary["best"]["ae_by_operating_point_f1"] == "A7-L4__s123"
    assert summary["best"]["ae_by_ranking_pr_auc"] == "A2__s42"
    assert summary["best"]["baseline_by_operating_point_f1"] == "B4-lof35"

    operating = load_json(J / "operating_point_comparison.json")
    rows = {(row["candidate_id"], row["q"]): row for row in operating["rows"]}
    best = rows[("A7-L4__s123", 0.98)]
    assert best["tp"] == 68 and best["fn"] == 67 and best["fp"] == 0 and best["tn"] == 119
    assert close(best["precision"], 1.0)
    assert close(best["recall"], 0.503704)
    assert close(best["f1"], 0.669951)
    assert close(best["pr_auc_average_precision"], 0.859196)
    assert close(best["roc_auc"], 0.799502)
    assert close(best["threshold"], 6.467858155)
    baseline = rows[("B4-lof35", 0.98)]
    assert close(baseline["f1"], 0.319018)
    assert close(rows[("A2__s42", 0.98)]["pr_auc_average_precision"], 0.909365)
    assert close(rows[("A2__s42", 0.98)]["roc_auc"], 0.885714)

    ranking = load_json(J / "ranking_comparison.json")
    assert ranking["by_pr_auc"][0]["candidate_id"] == "A2__s42"
    assert close(ranking["by_pr_auc"][0]["value"], 0.909365)
    assert ranking["by_roc_auc"][0]["candidate_id"] == "A2__s42"
    assert close(ranking["by_roc_auc"][0]["value"], 0.885714)

    stability = load_json(J / "stability_comparison.json")
    a4 = next(item for item in stability["variants"] if item["variant_id"] == "A4")
    assert close(a4["pr_auc_mean"], 0.896101)
    assert close(a4["pr_auc_std"], 0.004783)
    assert stability["best_ae_by_stability_pr_auc"] == "A4"

    predictions = pd.read_csv(J / "evaluation_predictions.csv")
    labels = pd.read_csv(ROOT / "data" / "raw" / "dataset.csv", usecols=["segment", "anomaly"])
    best_pred = predictions[predictions["candidate_id"] == "A7-L4__s123"].merge(
        labels, left_on="segment_id", right_on="segment", how="left"
    )
    assert len(best_pred) == 254
    assert best_pred["anomaly"].notna().all()
    tp = int(((best_pred["pred_q0.98"] == 1) & (best_pred["anomaly"] == 1)).sum())
    fn = int(((best_pred["pred_q0.98"] == 0) & (best_pred["anomaly"] == 1)).sum())
    fp = int(((best_pred["pred_q0.98"] == 1) & (best_pred["anomaly"] == 0)).sum())
    tn = int(((best_pred["pred_q0.98"] == 0) & (best_pred["anomaly"] == 0)).sum())
    assert (tp, fn, fp, tn) == (68, 67, 0, 119), (tp, fn, fp, tn)
    return "A7-L4 F1 0.669951; confusion 68/67/0/119; A2 ranking 0.909365/0.885714; A4 0.896101 +/- 0.004783"


# --------------------------------------------------------------------------
# 7. Reports and figures
# --------------------------------------------------------------------------
def check_reports() -> str:
    required = [
        R / "5 lab.html",
        R / "5 lab_codecore.html",
        R / "5 lab.txt",
        R / "figures" / "fig_a7l4_vae_architecture.png",
        R / "figures" / "fig5_key_comparison_no_fpr.png",
        R / "figures" / "fig5_learning_curve_a7l4_s123.png",
        R / "figures" / "fig5_confusion_matrix_a7l4_s123.png",
    ]
    for path in required:
        assert path.is_file(), f"missing report artifact: {path.relative_to(ROOT)}"
    figures = sorted((R / "figures").glob("*.png"))
    assert len(figures) >= 10, f"only {len(figures)} figures"

    html = (R / "5 lab.html").read_text(encoding="utf-8")
    codecore = (R / "5 lab_codecore.html").read_text(encoding="utf-8")
    for text, name in ((html, "5 lab.html"), (codecore, "5 lab_codecore.html")):
        assert "A7-L4__s123" in text, f"{name} does not name the winner"
        assert "0.670" in text, f"{name} does not contain the F1 value"
        assert "<script" not in text.lower(), f"{name} contains a script tag"
        assert "http://" not in text and "https://" not in text, f"{name} is not offline"
    return f"reports + {len(figures)} figures present; both HTML reports are offline"


# --------------------------------------------------------------------------
# 8. Independence from the source machine
# --------------------------------------------------------------------------
def check_independence() -> str:
    offenders: list[str] = []
    skip = {Path(__file__).resolve(), (ROOT / "scripts" / "reproduce_stage_j.py").resolve()}
    suffixes = {".py", ".ps1", ".json", ".csv", ".md", ".txt", ".html"}
    markers = ("D:" + "\\KOSM LABS", "C:" + "\\Users", "AppData" + "\\Local", "Anomaly Fifth " + "Lab")
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        if path.resolve() in skip:
            continue
        if path.stat().st_size > 30_000_000:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if any(marker in text for marker in markers):
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, "absolute source paths in: " + ", ".join(offenders)
    return "no absolute source-machine paths in .py/.ps1/.json/.csv/.md/.txt/.html"


# --------------------------------------------------------------------------
# 9. Git hygiene
# --------------------------------------------------------------------------
def check_git_hygiene() -> str:
    forbidden = [
        ROOT / ".venv",
        ROOT / ".git",
        ROOT / "__pycache__",
        ROOT / ".pytest_cache",
        ROOT / "_unneeded",
    ]
    present = [str(path.relative_to(ROOT)) for path in forbidden if path.exists()]
    caches = [str(path.relative_to(ROOT)) for path in ROOT.rglob("__pycache__")]
    present.extend(caches)
    assert not present, "forbidden paths present: " + ", ".join(present)
    archives = list(ROOT.rglob("*.7z")) + list(ROOT.rglob("*.zip"))
    assert not archives, f"archives present: {archives[:3]}"
    assert (ROOT / ".gitignore").is_file(), ".gitignore missing"
    assert (ROOT / "requirements.txt").is_file(), "requirements.txt missing"

    files = [path for path in ROOT.rglob("*") if path.is_file() and ".git" not in path.parts]
    largest = max(files, key=lambda path: path.stat().st_size)
    size_mb = largest.stat().st_size / (1024 * 1024)
    assert size_mb < 100, f"largest file {largest} is {size_mb:.1f} MiB"
    return f"{len(files)} files; largest {largest.name} {size_mb:.1f} MiB (< GitHub 100 MiB)"


def main() -> int:
    print(f"Canonical Lab 5 verification: {ROOT}\n")
    check("core files", check_core_files)
    check("dataset", check_dataset)
    check("split", check_split)
    check("features + scaler", check_features)
    check("checkpoints", check_checkpoints)
    check("metrics + confusion matrix", check_metrics)
    check("reports + figures", check_reports)
    check("independence", check_independence)
    check("git hygiene", check_git_hygiene)

    width = max(len(name) for name, _, _ in RESULTS)
    for name, ok, detail in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name.ljust(width)}  {detail}")
    failed = [name for name, ok, _ in RESULTS if not ok]
    print()
    if failed:
        print(f"SUMMARY: FAIL ({len(failed)} of {len(RESULTS)} checks failed)")
        return 1
    print(f"SUMMARY: PASS ({len(RESULTS)} of {len(RESULTS)} checks passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
