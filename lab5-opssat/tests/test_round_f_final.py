# -*- coding: utf-8 -*-
"""Final Round F artifact contract tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "json" / "round_f"


def load(name):
    p = OUT / name
    if not p.exists():
        pytest.skip(f"missing {name}")
    return json.loads(p.read_text(encoding="utf-8"))


def test_final_metrics_three_seeds_and_scoring():
    data = load("final_metrics.json")
    assert "T64" in data["results"]
    seeds = data["results"]["T64"]
    assert sorted(seeds) == ["123", "42", "456"]
    first = seeds["42"]
    assert len(first["per_channel"]) == 81
    assert set(first["scoring_aggregates"]) == {
        "mean", "max", "top3", "top5", "top10", "feature_norm",
        "robust", "per_timestep_top5",
    }
    assert set(first["baseline_aggregate"]) == {"robust_z", "pca", "persistence"}


def test_q99_is_one_of_the_three_thresholds():
    data = load("final_metrics.json")
    row = data["results"]["T64"]["42"]["scoring_per_channel"]["mean"]["P-1"]
    q = row["thresholds"]
    assert set(q) == {"0.95", "0.97", "0.99"}
    assert row["sensitivity"]["0.99"]["event_counts"] == row["event_counts"]


def test_plan_has_only_existing_windows_and_no_posthoc_rows():
    plan = load("final_test_evaluation_plan.json")
    assert plan.get("test_reads_before_plan") == 0
    assert plan["architectures"] == []
    assert plan["masked"] == []
    assert "validation_only" in plan
    for item in plan["windows"]:
        assert item.startswith("a4_hybrid_t")


def test_report_sections_and_offline():
    report = ROOT / "reports" / "round_f" / "lab5_round_f_report.html"
    if not report.exists():
        pytest.skip("report missing")
    text = report.read_text(encoding="utf-8")
    assert text.count("<h2>") == 13
    assert "data:image/png;base64" in text
    assert "http://" not in text and "https://" not in text
