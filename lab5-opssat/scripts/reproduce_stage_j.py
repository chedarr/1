#!/usr/bin/env python3
"""Full Stage J reproduction in an isolated scratch tree.

The canonical artifacts are never overwritten: the project is copied into
``_reproduction/stage_j_<timestamp>/`` and every stage runs there.

    python scripts/reproduce_stage_j.py

Expected runtime on a modern CPU: about 3 minutes (training is the slow part).
The script compares the fresh artifacts with the canonical ones and exits with
0 only when all metric-bearing artifacts match.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = Path("json") / "round_j_architecture_benchmark"

# Keys that legitimately change between runs (wall-clock / runtime only).
VOLATILE = {
    "created_at_utc",
    "labels_loaded_at",
    "freeze_completed_at_utc",
    "runtime_sec",
    "generated_at_utc",
    "timestamp",
    "started_at_utc",
    "finished_at_utc",
}

ARTIFACTS = [
    "stage_j_final_summary.json",
    "operating_point_comparison.json",
    "ranking_comparison.json",
    "stability_comparison.json",
    "bootstrap_comparison.json",
    "threshold_calibration.json",
    "channel_metrics.json",
    "split_manifest.json",
    "normal_validation_results.json",
    "architecture_registry.json",
    "baseline_registry.json",
    "segment_metrics.json",
    "frozen_candidate_manifest.json",
    "training_results.json",
]

CSV_ARTIFACTS = ["evaluation_predictions.csv", "evaluation_scores.csv"]


def normalize(value):
    if isinstance(value, dict):
        return {key: normalize(item) for key, item in value.items() if key not in VOLATILE}
    if isinstance(value, list):
        return [normalize(item) for item in value]
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = ROOT / "_reproduction" / f"stage_j_{stamp}"
    print(f"Canonical project : {ROOT}")
    print(f"Scratch tree      : {dest}")
    print("Copying data/, json/, reports/ ...")

    dest.mkdir(parents=True, exist_ok=False)
    for name in ("data", "json", "reports"):
        shutil.copytree(ROOT / name, dest / name)

    stage_dir = dest / STAGE
    command = [sys.executable, "stage_j_run.py", "all"]
    print(f"Running           : {' '.join(command)}")
    started = time.time()
    completed = subprocess.run(command, cwd=stage_dir)
    elapsed = time.time() - started
    print(f"Stage J finished  : exit={completed.returncode}, {elapsed:.1f} s")
    if completed.returncode != 0:
        print("FAIL: Stage J returned a non-zero exit code")
        return 1

    failures: list[str] = []
    for name in ARTIFACTS:
        canonical = json.loads((ROOT / STAGE / name).read_text(encoding="utf-8"))
        fresh = json.loads((dest / STAGE / name).read_text(encoding="utf-8"))
        if name == "frozen_candidate_manifest.json":
            # This manifest hashes the files it freezes. Those files carry their
            # own creation timestamps, so their file hashes legitimately differ;
            # the candidate list and thresholds do not.
            for payload in (canonical, fresh):
                payload.pop("manifest_sha256", None)
                for artifact in payload.get("artifacts", {}).values():
                    artifact.pop("sha256_file", None)
        if normalize(canonical) != normalize(fresh):
            failures.append(f"json differs: {name}")
            print(f"[FAIL] {name}")
        else:
            print(f"[PASS] {name}")

    for name in CSV_ARTIFACTS:
        canonical_path = ROOT / STAGE / name
        fresh_path = dest / STAGE / name
        if sha256_file(canonical_path) == sha256_file(fresh_path):
            print(f"[PASS] {name} (byte-identical)")
            continue
        import pandas as pd

        canonical = pd.read_csv(canonical_path)
        fresh = pd.read_csv(fresh_path)
        if canonical.shape != fresh.shape or list(canonical.columns) != list(fresh.columns):
            failures.append(f"csv shape/columns differ: {name}")
            print(f"[FAIL] {name} (shape/columns)")
            continue
        prediction_columns = [column for column in canonical.columns if column.startswith("pred_")]
        if not canonical[prediction_columns].equals(fresh[prediction_columns]):
            failures.append(f"csv predictions differ: {name}")
            print(f"[FAIL] {name} (predictions)")
            continue
        numeric = canonical.select_dtypes("number").columns
        delta = (canonical[numeric] - fresh[numeric]).abs().max().max()
        if delta > 1e-9:
            failures.append(f"csv scores differ: {name} (max delta {delta})")
            print(f"[FAIL] {name} (scores, max delta {delta})")
        else:
            print(f"[PASS] {name} (predictions exact, scores within 1e-9)")

    print()
    if failures:
        print(f"SUMMARY: FAIL ({len(failures)} differences)")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("SUMMARY: PASS - reproduced metrics match the canonical artifacts")
    print(f"Fresh run kept at: {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
