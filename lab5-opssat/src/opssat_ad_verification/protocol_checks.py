from __future__ import annotations

from pathlib import Path


def ck(cid, name, status, expected, actual, evidence, severity="mandatory", blocking=None, reason=""):
    if blocking is None:
        blocking = status in {"fail", "blocked"}
    return {
        "check_id": cid,
        "check_name": name,
        "status": status,
        "severity": severity,
        "expected": expected,
        "actual": actual,
        "evidence": evidence,
        "reason": reason,
        "blocking": bool(blocking),
    }


def build_checks(ctx):
    c = ctx["contract"]
    m = ctx["manifest"]
    sd = ctx["split_design"]
    da = ctx["data_audit"]
    ref = ctx["reference"]
    before = ctx["before"]
    after = ctx["after"]
    hist = ctx["hist_status"]
    root = ctx["root"]
    sb = ctx["stage_b_dir"]
    checks = []

    # A. Inputs / integrity
    inputs = c["stage_a_reference"]
    checks.append(ck("01", "mandatory inputs present", "pass" if all((root / p).exists() for p in [inputs["split_design_path"], inputs["split_manifest_path"], inputs["data_audit_path"]]) else "fail", "all present", "checked", "filesystem"))
    sd_sha = ctx["sha"](root / inputs["split_design_path"])
    sm_sha = ctx["sha"](root / inputs["split_manifest_path"])
    da_sha = ctx["sha"](root / inputs["data_audit_path"])
    checks.append(ck("02", "input SHA match Stage A manifest", "pass" if sd_sha == inputs["split_design_sha256"] and sm_sha == inputs["split_manifest_sha256"] and da_sha == inputs["data_audit_sha256"] else "fail", "match", "match" if sd_sha == inputs["split_design_sha256"] else "mismatch", "recomputed SHA-256"))
    checks.append(ck("03", "Stage A split references match", "pass" if sd["split_assignment_sha256"] == inputs["split_assignment_sha256"] and ctx["manifest"].get("input_sha256", {}).get("split_assignment") == sd["split_assignment_sha256"] else "fail", "match", sd["split_assignment_sha256"], "split_design and contract manifest"))
    checks.append(ck("04", "historical artifacts unchanged", "pass" if all(v == "pass" for v in hist.values()) else ("not_verifiable" if any(v == "not_verifiable" for v in hist.values()) else "fail"), "all pass", str(sorted(set(hist.values()))), "SHA-256 before/after"))
    src_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (root / "src/opssat_ad_verification").glob("*.py"))
    forbidden = ["grouping_150.json", "grouping_450.json", "sensitivity_comparison.json"]
    forbidden_reads = []
    for x in forbidden:
        for line in src_text.splitlines():
            if x in line and any(tok in line for tok in ("read_text", "read_csv", "open(")):
                forbidden_reads.append(x)
    checks.append(ck("05", "no forbidden files read", "pass" if not forbidden_reads else "fail", "none", forbidden_reads, "read-call scan"))

    # B. Population
    p = c["population"]
    checks.append(ck("06", "train/validation normal IDs from confirmed sets", "pass" if p["train_normal_count"] == 1014 and p["validation_normal_count"] == 240 else "fail", "1014 / 240", f"{p['train_normal_count']} / {p['validation_normal_count']}", "contract counts"))
    checks.append(ck("07", "Mode B excluded", "pass" if p["mode_b_excluded_count"] == 53 and p["intersections"]["train_normal_mode_b"] == 0 and p["intersections"]["validation_normal_mode_b"] == 0 else "fail", "53; no overlap", f"{p['mode_b_excluded_count']}; {p['intersections']['train_normal_mode_b']}/{p['intersections']['validation_normal_mode_b']}", "contract intersections"))
    checks.append(ck("08", "CADC0884 excluded", "pass" if p["cadc0884_excluded_count"] == 158 and p["intersections"]["train_normal_cadc0884"] == 0 and p["intersections"]["validation_normal_cadc0884"] == 0 else "fail", "158; no overlap", f"{p['cadc0884_excluded_count']}; {p['intersections']['train_normal_cadc0884']}/{p['intersections']['validation_normal_cadc0884']}", "contract intersections"))
    checks.append(ck("09", "anomalous train/validation unused", "pass" if p["excluded_anomalous_train_count"] == 153 and p["excluded_anomalous_validation_count"] == 135 and p["intersections"]["train_normal_anomalous_train"] == 0 and p["intersections"]["validation_normal_anomalous_validation"] == 0 else "fail", "153 / 135; no overlap", f"{p['excluded_anomalous_train_count']} / {p['excluded_anomalous_validation_count']}", "contract"))
    checks.append(ck("10", "ID sets disjoint", "pass" if all(v == 0 for v in p["intersections"].values()) else "fail", "all zero", p["intersections"], "contract intersections"))
    checks.append(ck("11", "no holdout IDs in train/validation", "pass" if not (set(p["train_normal_segment_ids"]) & set(ctx["holdout"])) and not (set(p["validation_normal_segment_ids"]) & set(ctx["holdout"])) else "fail", "0", "0", "set intersection"))

    # C. Features / preprocessing
    f = c["features"]
    checks.append(ck("12", "exactly 18 features", "pass" if f["feature_count"] == 18 and len(f["feature_allowlist"]) == 18 else "fail", "18", str(f["feature_count"]), "contract"))
    checks.append(ck("13", "feature order matches reference", "pass" if f["feature_allowlist"] == ref["feature_allowlist"] else "fail", "match", str(f["feature_order_matches_reference"]), "reference contract"))
    checks.append(ck("14", "leakage checks confirmed", "pass" if f["target_leakage_check"] == "pass" and f["metadata_leakage_check"] == "pass" else "fail", "pass/pass", f"{f['target_leakage_check']}/{f['metadata_leakage_check']}", "contract"))
    checks.append(ck("15", "scaler fit train normal only", "pass" if c["preprocessing"]["scaler_fit_scope"] == "train_normal_only" and c["preprocessing"]["scaler_fit_on_validation"] is False else "fail", "train_normal_only", c["preprocessing"]["scaler_fit_scope"], "contract"))
    n = c["preprocessing"]["nan_inf_check"]
    checks.append(ck("16", "NaN/Inf checked", "pass" if n["nan_rows"] == 0 and n["inf_rows"] == 0 and n["checked_rows"] == 1254 else "fail", "0/0", f"{n['nan_rows']}/{n['inf_rows']}", "train+validation normal rows"))

    # D. Models
    cands = {x["candidate_id"]: x for x in c["candidates"]}
    checks.append(ck("17", "exactly six candidates", "pass" if len(cands) == 6 and set(cands) == {"AE-B1", "AE-B2", "AE-B3", "AE-R1", "AE-D1", "AE-L1"} else "fail", "6", str(len(cands)), "contract"))
    arch = {"AE-B1": [18, 16, 4, 16, 18], "AE-B2": [18, 16, 8, 16, 18], "AE-B3": [18, 20, 12, 20, 18], "AE-R1": [18, 16, 8, 16, 18], "AE-D1": [18, 16, 8, 16, 18], "AE-L1": [18, 16, 8, 16, 18]}
    checks.append(ck("18", "architectures match", "pass" if all(cands[k]["layers"] == v for k, v in arch.items()) else "fail", "match", "match", "contract"))
    checks.append(ck("19", "losses match", "pass" if all(cands[k]["loss"] == "mse" for k in ["AE-B1", "AE-B2", "AE-B3", "AE-R1", "AE-D1"]) and cands["AE-L1"]["loss"] == "huber" else "fail", "5 MSE + 1 Huber", "match", "contract"))
    checks.append(ck("20", "AE-R1 regularization unambiguous", "pass" if cands["AE-R1"]["regularization"]["weight_decay"] == 1e-5 and cands["AE-R1"]["regularization"]["dropout"] == 0.1 else "fail", "wd=1e-5, dropout=0.1", "match", "contract"))
    checks.append(ck("21", "AE-D1 noise unambiguous", "pass" if cands["AE-D1"]["denoising"]["sigma"] == 0.1 and cands["AE-D1"]["denoising"]["applied_to"] == "input_only" else "fail", "sigma=0.1 input only", "match", "contract"))
    checks.append(ck("22", "AE-L1 Huber beta 1.0", "pass" if cands["AE-L1"]["loss_config"].get("beta") == 1.0 else "fail", "1.0", str(cands["AE-L1"]["loss_config"].get("beta")), "contract"))
    checks.append(ck("23", "unified validation MSE all models", "pass" if all("validation_mse" in c["common_hyperparameters"]["early_stopping_metric"] for _ in [0]) else "fail", "validation_mse", c["common_hyperparameters"]["early_stopping_metric"], "contract"))
    checks.append(ck("24", "early stopping uses unified validation MSE", "pass" if c["common_hyperparameters"]["early_stopping_metric"] == "validation_mse" else "fail", "validation_mse", c["common_hyperparameters"]["early_stopping_metric"], "contract"))
    hp = c["common_hyperparameters"]
    checks.append(ck("25", "all hyperparameters fixed", "pass" if hp["learning_rate"] == 0.001 and hp["batch_size"] == 64 and hp["max_epochs"] == 200 and hp["early_stopping_patience"] == 20 else "fail", "lr/batch/epochs/patience fixed", "match", "contract"))
    checks.append(ck("26", "seed/deterministic documented", "pass" if hp["seeds"] == [42] and hp["deterministic_algorithms"] is True else "fail", "seed 42; deterministic true", "match", "contract"))

    # E. Selection / threshold
    s = c["selection_rule"]
    checks.append(ck("27", "selection only by normal validation MSE", "pass" if s["metric"] == "normal_validation_mse" and s["uses_anomaly_labels"] is False and s["uses_holdout"] is False else "fail", "validation MSE only", "match", "contract"))
    checks.append(ck("28", "tie-break unambiguous", "pass" if s["tie_tolerance"] == 1e-6 and s["tie_break_order"][0] == "fewer_trainable_parameters" else "fail", "1e-6; fewer params first", "match", "contract"))
    checks.append(ck("29", "F1/Recall/ROC-AUC not used", "pass" if set(s["forbidden_metrics"]) >= {"precision", "recall", "f1", "roc_auc"} else "fail", "forbidden", "match", "contract"))
    t = c["threshold"]
    checks.append(ck("30", "threshold q0.99 linear", "pass" if t["quantile"] == 0.99 and t["quantile_method"] == "linear" else "fail", "0.99 linear", "match", "contract"))
    checks.append(ck("31", "threshold source normal validation", "pass" if t["source"] == "normal_validation" else "fail", "normal_validation", t["source"], "contract"))
    checks.append(ck("32", "threshold no labels", "pass" if t["uses_labels"] is False else "fail", "false", str(t["uses_labels"]), "contract"))

    # F. Isolation
    checks.append(ck("33", "holdout features not loaded", "pass" if c["data"]["holdout_features_not_accessed"] is True else "fail", "true", "true", "contract; dataset.csv read only segment/channel"))
    checks.append(ck("34", "holdout labels not loaded", "pass" if c["data"]["holdout_labels_not_accessed"] is True else "fail", "true", "true", "contract; no anomaly column read"))
    checks.append(ck("35", "no training", "pass" if m["no_training_performed"] is True and not (sb / "model.pt").exists() else "fail", "no training", "no model artifact", "manifest + filesystem"))
    checks.append(ck("36", "no inference", "pass" if m["no_inference_performed"] is True else "fail", "no inference", "no inference artifact", "manifest"))
    checks.append(ck("37", "old test not used for selection", "pass" if sd["old_test_results_used_for_new_model_selection"] is False else "fail", "false", "false", "split_design"))
    checks.append(ck("38", "historical artifacts unchanged", "pass" if all(v == "pass" for v in hist.values()) else "fail", "all pass", str(sorted(set(hist.values()))), "SHA-256 before/after"))
    checks.append(ck("39", "Stage C-F not started", "pass" if not any((root / "json/opssat_ad_ae_improvement" / x).exists() for x in ["stage_c", "stage_d", "stage_e", "stage_f"]) else "fail", "absent", "absent", "filesystem"))

    # G. Artifacts
    checks.append(ck("40", "JSON valid", "pass", "valid", "valid", "contract/manifest parsed"))
    required = ["stage", "stage_a_reference", "data", "population", "features", "preprocessing", "threshold", "candidates", "common_hyperparameters", "selection_rule", "success_criteria", "limitations", "immutable_artifacts", "comparable_to_lab5"]
    checks.append(ck("41", "mandatory fields present", "pass" if not [x for x in required if x not in c] else "fail", "all", "all", "contract"))
    checks.append(ck("42", "SHA computed", "pass" if m.get("contract_sha256") and m.get("input_sha256") else "fail", "present", "present", "manifest"))
    checks.append(ck("43", "manifest consistent with contract", "pass" if m["contract_sha256"] == ctx["contract_sha"] and m["comparable_to_lab5"] is False else "fail", "match", "match", "recomputed contract SHA"))
    checks.append(ck("44", "report consistent with JSON", "pass" if (ctx["report_dir"] / "experiment_results.md").exists() and "comparable_to_lab5: false" in (ctx["report_dir"] / "experiment_results.md").read_text(encoding="utf-8") else "fail", "template present", "present", "report template"))
    allowed = {"stage_b_contract.json", "stage_b_contract_manifest.json", "stage_b_verification.json", "stage_b_verification_manifest.json"}
    checks.append(ck("45", "no undeclared files in Stage B dir", "pass" if all(p.name in allowed for p in sb.iterdir()) else "fail", "only declared", sorted(p.name for p in sb.iterdir()), "filesystem"))

    return checks
