"""
Visualization module for kinematic benchmarking results.

Generates sagittal-plane waveform comparisons, RMSE bar charts,
camera-position scatter plots, and marker skeleton overlays.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import (
    SAGITTAL_JOINTS, SKELETON_EDGES,
    COMPARABLE_JOINTS, LOWER_BODY_JOINTS,
    TrialCandidate, scenario_slug, metric_summary,
    parse_trc_file, rename_opencap_markers, marker_frame, similarity_align,
)

COLORS = {
    "mocap": "#1f77b4",
    "front": "#d62728",
    "side": "#2ca02c",
    "gray": "#555555",
}

LABELS = {
    "mocap": "MoCap / AddBiomechanics",
    "front": "OpenCap Front",
    "side": "OpenCap Side",
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#333333",
    "text.color": "#333333",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.color": "#cfcfcf",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def plot_joint_comparison(scenario: str, data: dict, output_dir: Path) -> None:
    """Sagittal lower-body kinematics: MoCap vs OpenCap front & side."""
    mocap_front, front = data["mocap_front"], data["front"]
    mocap_side, side = data["mocap_side"], data["side"]

    joints = [j for j in SAGITTAL_JOINTS if j in mocap_front.columns]
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=False)
    fig.suptitle(f"{scenario}: Sagittal lower-body kinematics", fontweight="bold", y=0.995)

    for ax, joint in zip(axes.ravel(), joints):
        n_front = min(len(mocap_front), len(front))
        n_side = min(len(mocap_side), len(side))
        ax.plot(mocap_front["time"].to_numpy()[:n_front],
                mocap_front[joint].to_numpy()[:n_front],
                color=COLORS["mocap"], linewidth=2.2, label="MoCap ref (front pair)")
        ax.plot(front["time"].to_numpy()[:n_front],
                front[joint].to_numpy()[:n_front],
                color=COLORS["front"], linewidth=1.5, label=LABELS["front"])
        ax.plot(mocap_side["time"].to_numpy()[:n_side],
                mocap_side[joint].to_numpy()[:n_side],
                color=COLORS["mocap"], linewidth=1.8, linestyle=":",
                label="MoCap ref (side pair)")
        ax.plot(side["time"].to_numpy()[:n_side],
                side[joint].to_numpy()[:n_side],
                color=COLORS["side"], linewidth=1.5, linestyle="--",
                label=LABELS["side"])
        ax.set_title(joint.replace("_", " ").title())
        ax.set_ylabel("Angle (deg)")
        ax.set_xlabel("Time after alignment (s)")
        ax.axhline(0, color="#777777", linewidth=0.6)

    for ax in axes.ravel()[len(joints):]:
        ax.set_visible(False)
    axes.ravel()[0].legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / f"{scenario_slug(scenario)}_sagittal_kinematics.png")
    plt.close(fig)


def plot_rmse_bars(selected: dict, summary: pd.DataFrame, output_dir: Path) -> None:
    """RMSE bar chart comparing front vs side camera across scenarios."""
    scenarios = list(selected.keys())
    front = summary[(summary["Metric_Set"] == "Sagittal") & (summary["Camera"] == "Front")]
    side = summary[(summary["Metric_Set"] == "Sagittal") & (summary["Camera"] == "Side")]
    front_vals = [front[front["Scenario"] == s]["RMSE_deg"].iloc[0] for s in scenarios]
    side_vals = [side[side["Scenario"] == s]["RMSE_deg"].iloc[0] for s in scenarios]

    x = np.arange(len(scenarios))
    width = 0.34
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width / 2, front_vals, width, color=COLORS["front"], label=LABELS["front"])
    ax.bar(x + width / 2, side_vals, width, color=COLORS["side"], label=LABELS["side"])
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(" ", "\n") for s in scenarios])
    ax.set_ylabel("Mean sagittal RMSE (deg)")
    ax.set_title("Sagittal-plane RMSE by scenario and camera position", fontweight="bold")
    ax.axhline(5, color="#777777", linestyle="--", linewidth=0.8)
    ax.axhline(10, color="#777777", linestyle=":", linewidth=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "rmse_summary.png")
    plt.close(fig)


def plot_camera_scatter(summary: pd.DataFrame, output_dir: Path) -> None:
    """Front vs side RMSE scatter plot."""
    sag = summary[summary["Metric_Set"] == "Sagittal"]
    rows = []
    for scenario in sag["Scenario"].unique():
        f = sag[(sag["Scenario"] == scenario) & (sag["Camera"] == "Front")]
        s = sag[(sag["Scenario"] == scenario) & (sag["Camera"] == "Side")]
        if not f.empty and not s.empty:
            rows.append((scenario, f["RMSE_deg"].iloc[0], s["RMSE_deg"].iloc[0]))

    fig, ax = plt.subplots(figsize=(7, 7))
    for scenario, front_rmse, side_rmse in rows:
        ax.scatter(front_rmse, side_rmse, s=80, label=scenario,
                   edgecolor="white", linewidth=0.8)
        ax.text(front_rmse, side_rmse, " " + scenario.split()[0], fontsize=8, va="center")
    lim = max([max(r[1], r[2]) for r in rows] + [10]) * 1.1
    ax.plot([0, lim], [0, lim], color="#555555", linestyle="--", linewidth=1)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Front camera RMSE (deg)")
    ax.set_ylabel("Side camera RMSE (deg)")
    ax.set_title("Front vs side camera error by scenario", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "front_vs_side_rmse.png")
    plt.close(fig)


def _draw_skeleton_3d(ax, markers, color, label):
    points = np.vstack(list(markers.values())) if markers else np.empty((0, 3))
    if len(points):
        ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                   s=12, color=color, alpha=0.8, label=label)
    for a, b in SKELETON_EDGES:
        if a in markers and b in markers:
            pa, pb = markers[a], markers[b]
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]],
                    color=color, linewidth=1.8)


def _draw_skeleton_2d(ax, markers, dims, color, label):
    if markers:
        points = np.vstack(list(markers.values()))
        ax.scatter(points[:, dims[0]], points[:, dims[1]],
                   s=12, color=color, alpha=0.75, label=label)
    for a, b in SKELETON_EDGES:
        if a in markers and b in markers:
            pa, pb = markers[a], markers[b]
            ax.plot([pa[dims[0]], pb[dims[0]]], [pa[dims[1]], pb[dims[1]]],
                    color=color, linewidth=1.5)


def _set_axes_equal_3d(ax):
    ranges, mids = [], []
    for getter in [ax.get_xlim3d, ax.get_ylim3d, ax.get_zlim3d]:
        low, high = getter()
        ranges.append(abs(high - low))
        mids.append((high + low) / 2)
    radius = max(ranges) / 2
    ax.set_xlim3d(mids[0] - radius, mids[0] + radius)
    ax.set_ylim3d(mids[1] - radius, mids[1] + radius)
    ax.set_zlim3d(mids[2] - radius, mids[2] + radius)


def plot_skeleton_overlay(
    scenario: str, data: dict, source: str,
    mocap_marker_dir: Path, opencap_marker_dir: Path, output_dir: Path,
) -> dict:
    """Generate marker skeleton overlay for a given scenario and camera."""
    candidate: TrialCandidate = data[f"candidate_{source}"]
    mocap_path = mocap_marker_dir / candidate.mocap_marker
    if source == "front":
        opencap_path = opencap_marker_dir / candidate.front.replace(".mot", ".trc")
    else:
        opencap_path = opencap_marker_dir / candidate.side.replace(".mot", ".trc")

    mocap_df, _ = parse_trc_file(mocap_path)
    opencap_df, _ = parse_trc_file(opencap_path)
    opencap_df = rename_opencap_markers(opencap_df)

    if mocap_df is None or opencap_df is None:
        return {"Scenario": scenario, "Camera": source.title(),
                "Marker_Frame_Used": -1, "Marker_RMSE_m": math.nan, "Common_Markers": 0}

    if candidate.scenario_type == "static":
        frac = 0.50
    else:
        knee = data[f"mocap_{source}"]["knee_angle_r"].to_numpy()
        frac = float(np.argmax(knee) / max(1, len(knee) - 1))

    idx_m = int(frac * (len(mocap_df) - 1))
    idx_o = int(frac * (len(opencap_df) - 1))

    mocap_markers = marker_frame(mocap_df, idx_m)
    opencap_markers = marker_frame(opencap_df, idx_o)
    opencap_aligned, marker_rmse, common = similarity_align(opencap_markers, mocap_markers)

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0])
    fig.suptitle(
        f"{scenario}: {source.title()} marker skeleton overlay after rigid/scale alignment",
        fontweight="bold",
    )

    ax3 = fig.add_subplot(gs[0, :], projection="3d")
    _draw_skeleton_3d(ax3, mocap_markers, COLORS["mocap"], LABELS["mocap"])
    _draw_skeleton_3d(ax3, opencap_aligned, COLORS[source], LABELS[source])
    ax3.set_xlabel("X (m)")
    ax3.set_ylabel("Y (m)")
    ax3.set_zlabel("Z (m)")
    ax3.view_init(elev=18, azim=-70)
    ax3.legend(loc="upper left")
    _set_axes_equal_3d(ax3)

    views = [("Sagittal (X-Y)", (0, 1)), ("Frontal (Z-Y)", (2, 1)), ("Transverse (X-Z)", (0, 2))]
    for i, (title, dims) in enumerate(views):
        ax = fig.add_subplot(gs[1, i])
        _draw_skeleton_2d(ax, mocap_markers, dims, COLORS["mocap"], LABELS["mocap"])
        _draw_skeleton_2d(ax, opencap_aligned, dims, COLORS[source], LABELS[source])
        ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(["X", "Y", "Z"][dims[0]] + " (m)")
        ax.set_ylabel(["X", "Y", "Z"][dims[1]] + " (m)")

    fig.tight_layout()
    fig.savefig(output_dir / f"{scenario_slug(scenario)}_{source}_marker_skeleton_overlay.png")
    plt.close(fig)

    return {
        "Scenario": scenario, "Camera": source.title(),
        "Marker_Frame_Used": idx_m, "Marker_RMSE_m": marker_rmse,
        "Common_Markers": common,
        "MoCap_Marker_File": mocap_path.name,
        "OpenCap_Marker_File": opencap_path.name,
    }


def build_summary(selected: dict, metrics_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build summary and selected-trials DataFrames from the analysis results."""
    metric_rows, selected_rows = [], []
    for scenario, data in selected.items():
        candidate_front: TrialCandidate = data["candidate_front"]
        candidate_side: TrialCandidate = data["candidate_side"]
        selected_rows.append({
            "Scenario": scenario,
            "Front_MoCap_IK": candidate_front.mocap_ik,
            "Front_File": candidate_front.front,
            "Side_MoCap_IK": candidate_side.mocap_ik,
            "Side_File": candidate_side.side,
            "Front_Lag_s": data["front_lag"] / 60.0,
            "Side_Lag_s": data["side_lag"] / 60.0,
            "Front_Align_Corr": data["front_corr"],
            "Side_Align_Corr": data["side_corr"],
            "Front_Pair_Score": data["front_pair_score"],
            "Side_Pair_Score": data["side_pair_score"],
        })
        for camera, metrics in [("Front", data["metrics_front"]), ("Side", data["metrics_side"])]:
            for name, joints in [
                ("Comparable", COMPARABLE_JOINTS),
                ("Lower body", LOWER_BODY_JOINTS),
                ("Sagittal", SAGITTAL_JOINTS),
            ]:
                s = metric_summary(metrics, joints)
                metric_rows.append({
                    "Scenario": scenario, "Camera": camera, "Metric_Set": name,
                    "RMSE_deg": s["rmse"], "Centered_RMSE_deg": s["centered_rmse"],
                    "MAE_deg": s["mae"], "Pearson_r": s["r"], "CMC": s["cmc"],
                })
            out_name = f"{scenario_slug(scenario)}_{camera.lower()}_joint_metrics.csv"
            metrics.to_csv(metrics_dir / out_name, index=False)
    return pd.DataFrame(selected_rows), pd.DataFrame(metric_rows)
