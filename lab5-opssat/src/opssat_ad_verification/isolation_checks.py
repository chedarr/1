from __future__ import annotations

from pathlib import Path


def stage_c_to_f_dirs_absent(root: Path) -> bool:
    names = ["stage_c", "stage_d", "stage_e", "stage_f"]
    base = root / "json" / "opssat_ad_ae_improvement"
    return not any((base / n).exists() for n in names)


def training_artifacts_absent(stage_b_dir: Path) -> bool:
    forbidden = ["model.pt", "model.pth", "checkpoint.pt", "training_log.json"]
    return not any((stage_b_dir / n).exists() for n in forbidden)
