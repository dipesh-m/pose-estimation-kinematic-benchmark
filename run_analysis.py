#!/usr/bin/env python3
"""
Run the full OpenCap vs. MoCap benchmarking analysis.

Loads IK files for all scenario/camera combinations, performs temporal
alignment, computes agreement metrics, generates comparison plots and
marker skeleton overlays, and writes results to results/.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from src.analysis import (
    SAGITTAL_JOINTS, COMPARABLE_JOINTS,
    build_candidates, parse_mot_file, duration,
    align_pair, compute_metrics, metric_summary,
    score_candidate, score_pair, marker_error, scenario_slug,
)
from src.visualization import (
    plot_joint_comparison, plot_rmse_bars,
    plot_camera_scatter, plot_skeleton_overlay, build_summary,
)

# ---------------------------------------------------------------------------
# Paths (relative to project root)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent

MOCAP_IK_DIR = ROOT / "data" / "mocap" / "kinematics"
MOCAP_MARKER_DIR = ROOT / "data" / "mocap" / "markers"
OPENCAP_FRONT_KIN = ROOT / "data" / "opencap_front" / "kinematics"
OPENCAP_SIDE_KIN = ROOT / "data" / "opencap_side" / "kinematics"
OPENCAP_FRONT_MARKER = ROOT / "data" / "opencap_front" / "markers"
OPENCAP_SIDE_MARKER = ROOT / "data" / "opencap_side" / "markers"

RESULTS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def audit_candidates():
    """Evaluate all trial combinations and return audit table + aligned data."""
    rows = []
    aligned_by_candidate = {}

    for candidate in build_candidates():
        mocap = parse_mot_file(MOCAP_IK_DIR / candidate.mocap_ik)
        front = parse_mot_file(OPENCAP_FRONT_KIN / candidate.front)
        side = parse_mot_file(OPENCAP_SIDE_KIN / candidate.side)
        if mocap is None or front is None or side is None:
            continue

        min_required = 5.0 if candidate.scenario_type in ("gait", "static") else 2.0
        if min(duration(mocap), duration(front), duration(side)) < min_required:
            continue

        mf, fa, front_lag, front_corr, _ = align_pair(mocap, front, candidate.scenario_type)
        ms, sa, side_lag, side_corr, _ = align_pair(mocap, side, candidate.scenario_type)
        if len(mf) < 60 or len(ms) < 60:
            continue

        metrics_front = compute_metrics(mf, fa)
        metrics_side = compute_metrics(ms, sa)
        select_joints = (SAGITTAL_JOINTS
                         if candidate.scenario_type in ("gait", "cyclic")
                         else COMPARABLE_JOINTS)
        front_sum = metric_summary(metrics_front, select_joints)
        side_sum = metric_summary(metrics_side, select_joints)
        err = marker_error(candidate.mocap_ik, MOCAP_IK_DIR)
        score = score_candidate(
            candidate.scenario_type, front_sum, side_sum,
            front_lag, side_lag, err,
        )

        cid = f"{candidate.scenario}|{candidate.mocap_ik}|{candidate.front}|{candidate.side}"
        aligned_by_candidate[cid] = {
            "candidate": candidate,
            "mocap_front": mf, "front": fa,
            "mocap_side": ms, "side": sa,
            "metrics_front": metrics_front, "metrics_side": metrics_side,
            "front_lag": front_lag, "side_lag": side_lag,
            "front_corr": front_corr, "side_corr": side_corr,
        }
        rows.append({
            "Candidate_ID": cid, "Scenario": candidate.scenario,
            "MoCap_IK": candidate.mocap_ik,
            "Front_File": candidate.front, "Side_File": candidate.side,
            "Front_Lag_s": front_lag / 60.0, "Side_Lag_s": side_lag / 60.0,
            "Front_Align_Corr": front_corr, "Side_Align_Corr": side_corr,
            "Front_Pair_Score": score_pair(
                candidate.scenario_type, front_sum["rmse"],
                front_sum["centered_rmse"], front_sum["r"],
                front_sum["cmc"], front_lag / 60.0, err),
            "Side_Pair_Score": score_pair(
                candidate.scenario_type, side_sum["rmse"],
                side_sum["centered_rmse"], side_sum["r"],
                side_sum["cmc"], side_lag / 60.0, err),
            "Selection_Score": score,
        })

    audit = pd.DataFrame(rows).sort_values(
        ["Scenario", "Selection_Score"], ascending=[True, False])
    return audit, aligned_by_candidate


def select_trials(audit, aligned):
    """Pick the best front and side trial for each scenario."""
    selected = {}
    for scenario, group in audit.groupby("Scenario", sort=False):
        front_winner = (group.sort_values("Front_Pair_Score", ascending=False)
                        .drop_duplicates(["MoCap_IK", "Front_File"]).iloc[0])
        side_winner = (group.sort_values("Side_Pair_Score", ascending=False)
                       .drop_duplicates(["MoCap_IK", "Side_File"]).iloc[0])
        fd = aligned[front_winner["Candidate_ID"]]
        sd = aligned[side_winner["Candidate_ID"]]
        selected[scenario] = {
            "candidate_front": fd["candidate"],
            "candidate_side": sd["candidate"],
            "mocap_front": fd["mocap_front"], "front": fd["front"],
            "mocap_side": sd["mocap_side"], "side": sd["side"],
            "metrics_front": fd["metrics_front"],
            "metrics_side": sd["metrics_side"],
            "front_lag": fd["front_lag"], "side_lag": sd["side_lag"],
            "front_corr": fd["front_corr"], "side_corr": sd["side_corr"],
            "front_pair_score": front_winner["Front_Pair_Score"],
            "side_pair_score": side_winner["Side_Pair_Score"],
        }
    return selected


def main():
    print("Auditing trial candidates...")
    audit, aligned = audit_candidates()

    selected = select_trials(audit, aligned)
    selected_table, summary = build_summary(selected, RESULTS_DIR)
    selected_table.to_csv(RESULTS_DIR / "selected_trials.csv", index=False)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)

    print("Generating kinematic comparison plots...")
    for scenario, data in selected.items():
        plot_joint_comparison(scenario, data, FIGURES_DIR)

    plot_rmse_bars(selected, summary, FIGURES_DIR)
    plot_camera_scatter(summary, FIGURES_DIR)

    print("Generating marker skeleton overlays...")
    marker_rows = []
    for scenario, data in selected.items():
        marker_rows.append(plot_skeleton_overlay(
            scenario, data, "front",
            MOCAP_MARKER_DIR, OPENCAP_FRONT_MARKER, FIGURES_DIR))
        marker_rows.append(plot_skeleton_overlay(
            scenario, data, "side",
            MOCAP_MARKER_DIR, OPENCAP_SIDE_MARKER, FIGURES_DIR))
    marker_summary = pd.DataFrame(marker_rows)
    marker_summary.to_csv(RESULTS_DIR / "marker_overlay_summary.csv", index=False)

    # Print results
    sag = summary[summary["Metric_Set"] == "Sagittal"]
    print("\n" + "=" * 72)
    print("SAGITTAL KINEMATICS SUMMARY")
    print("=" * 72)
    print(sag[["Scenario", "Camera", "RMSE_deg", "Centered_RMSE_deg",
               "Pearson_r", "CMC"]].round(3).to_string(index=False))
    print(f"\nResults written to {RESULTS_DIR}")
    print(f"Figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
