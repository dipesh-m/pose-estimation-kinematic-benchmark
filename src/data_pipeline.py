"""
Data pipeline utilities for TRC marker file processing.

Provides functions to load OpenSim .trc files, align marker naming
conventions between OpenCap and MoCap systems, and resample trajectories
to a common time base using cubic-spline interpolation.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from .analysis import MARKER_MAPPING


def load_trc_file(file_path: str | Path) -> tuple[pd.DataFrame, float]:
    """
    Read an OpenSim .trc marker file.

    Returns the marker DataFrame and the original data rate (Hz).
    """
    file_path = Path(file_path)
    with open(file_path, "r") as f:
        lines = f.readlines()

    data_rate = float(lines[2].split()[0])
    raw_markers = lines[3].strip().split("\t")
    markers = [m.strip() for m in raw_markers if m.strip()]

    clean_columns = ["Frame#", "Time"]
    for marker in markers[2:]:
        clean_columns.extend([f"{marker}_X", f"{marker}_Y", f"{marker}_Z"])

    df = pd.read_csv(file_path, skiprows=5, sep="\t", header=None)
    df = df.dropna(axis=1, how="all")
    df = df.iloc[:, :len(clean_columns)]
    df.columns = clean_columns
    df = df.dropna(subset=["Time"])

    return df, data_rate


def align_columns(
    df_opencap: pd.DataFrame,
    df_mocap: pd.DataFrame,
    marker_dict: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Rename OpenCap marker columns to match MoCap naming and filter to common set."""
    if marker_dict is None:
        marker_dict = MARKER_MAPPING

    full_mapping = {}
    for opencap_name, mocap_name in marker_dict.items():
        for axis in ("X", "Y", "Z"):
            full_mapping[f"{opencap_name}_{axis}"] = f"{mocap_name}_{axis}"

    df_renamed = df_opencap.rename(columns=full_mapping)
    mocap_cols = set(df_mocap.columns)
    opencap_cols = set(df_renamed.columns)
    keep = ["Time"] + [c for c in df_mocap.columns if c in opencap_cols and c != "Time"]
    return df_renamed[keep]


def resample_to_target(
    df_source: pd.DataFrame, target_times: np.ndarray,
) -> pd.DataFrame:
    """Resample a marker DataFrame to match target time points via cubic spline."""
    df_resampled = pd.DataFrame({"Time": target_times})
    cols = [c for c in df_source.columns
            if c not in ("Frame#", "Time") and not c.startswith("Unnamed")]
    for col in cols:
        if pd.api.types.is_numeric_dtype(df_source[col]):
            spline = CubicSpline(df_source["Time"], df_source[col])
            df_resampled[col] = spline(target_times)
    return df_resampled


def process_and_align_trajectories(
    opencap_side_path: str | Path,
    opencap_front_path: str | Path,
    mocap_path: str | Path,
    output_path: str | Path,
) -> None:
    """
    Full pipeline: load, align, resample, and save matched trajectories.

    Outputs three CSV files (MoCap cleaned, OpenCap side resampled,
    OpenCap front resampled) derived from the output_path base name.
    """
    output_path = str(output_path)

    df_opencap_side, fps_side = load_trc_file(opencap_side_path)
    df_opencap_front, fps_front = load_trc_file(opencap_front_path)
    df_mocap, fps_mocap = load_trc_file(mocap_path)

    df_opencap_side = align_columns(df_opencap_side, df_mocap)
    df_opencap_front = align_columns(df_opencap_front, df_mocap)

    print(f"  Rates: OpenCap Side={fps_side}Hz | Front={fps_front}Hz | MoCap={fps_mocap}Hz")

    mapped = set(df_opencap_side.columns)
    mocap_keep = [c for c in df_mocap.columns if c in mapped or c == "Time"]
    df_mocap = df_mocap[mocap_keep]

    start = max(df_opencap_side["Time"].min(), df_opencap_front["Time"].min(), df_mocap["Time"].min())
    end = min(df_opencap_side["Time"].max(), df_opencap_front["Time"].max(), df_mocap["Time"].max())
    df_mocap_clipped = df_mocap[(df_mocap["Time"] >= start) & (df_mocap["Time"] <= end)].copy()
    target = df_mocap_clipped["Time"].values

    df_side_resampled = resample_to_target(df_opencap_side, target)
    df_front_resampled = resample_to_target(df_opencap_front, target)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_mocap_clipped.to_csv(output_path.replace(".csv", "_mocap_cleaned.csv"), index=False)
    df_side_resampled.to_csv(output_path.replace(".csv", "_opencap_side_resampled.csv"), index=False)
    df_front_resampled.to_csv(output_path.replace(".csv", "_opencap_front_resampled.csv"), index=False)
