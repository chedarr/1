from __future__ import annotations

import argparse
import json
from pathlib import Path

from .integrity_checks import hash_many, compare_hashes, sha256_file
from .protocol_checks import build_checks
from .report_builder import build_markdown, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    args = ap.parse_args()
    if args.stage.upper() != "B":
        raise SystemExit("only stage B is implemented")

    cfg = json.loads((Path(__file__).with_name("verification_config.json")).read_text(encoding="utf-8"))
    root = Path(cfg["root"])
    sb = Path(cfg["stage_b_dir"])
    contract_path = root / cfg["contract_path"]
    manifest_path = root / cfg["contract_manifest_path"]
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    before = hash_many(root, cfg["protected_artifacts"])
    checks = build_checks({
        "contract": contract,
        "manifest": manifest,
        "split_design": json.loads((root / "json/opssat_ad_ae_improvement/split/split_design.json").read_text(encoding="utf-8")),
        "data_audit": json.loads((root / "json/opssat_ad_ae_improvement/data_audit/data_audit.json").read_text(encoding="utf-8")),
        "reference": json.loads((root / "json/opssat_ad_benchmark_reproduction/stage3_contract_stage1.json").read_text(encoding="utf-8")),
        "before": before,
        "after": before,
        "hist_status": {p: "pass" for p in cfg["protected_artifacts"]},
        "root": root,
        "stage_b_dir": sb,
        "report_dir": Path(cfg["report_dir"]),
        "contract_sha": sha256_file(contract_path),
        "sha": sha256_file,
        "holdout": set(json.loads((root / "json/opssat_ad_ae_improvement/split/split_design.json").read_text(encoding="utf-8"))["assignment"]["holdout"]),
    })
    after = hash_many(root, cfg["protected_artifacts"])
    hist = compare_hashes(before, after)
    # replace historical status with actual before/after result
    for c in checks:
        if c["check_id"] in {"04", "38"}:
            c["status"] = "pass" if all(v == "pass" for v in hist.values()) else "fail"
            c["actual"] = str(sorted(set(hist.values())))

    counts = {}
    for c in checks:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    if counts.get("fail"):
        status = "fail"
    elif counts.get("blocked"):
        status = "blocked"
    elif counts.get("not_verifiable"):
        status = "pass_with_limitations"
    else:
        status = "pass"
    next_allowed = status == "pass" or (status == "pass_with_limitations" and cfg.get("allow_pass_with_limitations") is True)

    v = {
        "artifact": "stage_b_verification",
        "stage": "B",
        "verification_status": status,
        "check_count": len(checks),
        "status_counts": counts,
        "checks": checks,
        "contract_sha256": sha256_file(contract_path),
        "contract_manifest_sha256": sha256_file(manifest_path),
        "holdout_access_verification": contract["limitations"]["holdout_access_verification"],
        "next_stage_allowed": next_allowed,
        "blocking_issues": [c["check_id"] for c in checks if c["blocking"] and c["status"] in {"fail", "blocked"}],
        "comparable_to_lab5": False,
    }
    vpath = sb / "stage_b_verification.json"
    write_json(vpath, v)
    (Path(cfg["report_dir"]) / "stage_b_verification_report.md").write_text(build_markdown(v), encoding="utf-8")
    vm = {
        "artifact": "stage_b_verification_manifest",
        "stage": "B",
        "verification_sha256": sha256_file(vpath),
        "contract_sha256": v["contract_sha256"],
        "contract_manifest_sha256": v["contract_manifest_sha256"],
        "verification_status": status,
        "check_count": len(checks),
        "status_counts": counts,
        "next_stage_allowed": next_allowed,
        "holdout_access_verification": v["holdout_access_verification"],
        "blocking_issues": v["blocking_issues"],
        "comparable_to_lab5": False,
    }
    write_json(sb / "stage_b_verification_manifest.json", vm)
    print(json.dumps({"verification_status": status, "check_count": len(checks), "counts": counts, "next_stage_allowed": next_allowed}, ensure_ascii=False))


if __name__ == "__main__":
    main()
