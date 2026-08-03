"""
Core analysis module for OpenCap monocular vs. motion capture benchmarking.

Handles IK/TRC file parsing, temporal alignment via cross-correlation,
joint-angle metric computation (RMSE, centered RMSE, MAE, Pearson r, CMC),
trial candidate scoring, and marker-based skeleton comparison.
"""

from __future__ import annotations

import math
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Joint definitions
# ---------------------------------------------------------------------------

SAGITTAL_JOINTS = [
    "hip_flexion_r", "knee_angle_r", "ankle_angle_r",
    "hip_flexion_l", "knee_angle_l", "ankle_angle_l",
]

LOWER_BODY_JOINTS = [
    "hip_flexion_r", "hip_adduction_r", "hip_rotation_r",
    "knee_angle_r", "ankle_angle_r",
    "hip_flexion_l", "hip_adduction_l", "hip_rotation_l",
    "knee_angle_l", "ankle_angle_l",
]

COMPARABLE_JOINTS = [
    "pelvis_tilt", "pelvis_list",
    "hip_flexion_r", "hip_adduction_r", "hip_rotation_r",
    "knee_angle_r", "ankle_angle_r", "subtalar_angle_r",
    "hip_flexion_l", "hip_adduction_l", "hip_rotation_l",
    "knee_angle_l", "ankle_angle_l", "subtalar_angle_l",
    "lumbar_extension", "lumbar_bending", "lumbar_rotation",
    "arm_flex_r", "arm_add_r", "elbow_flex_r",
    "arm_flex_l", "arm_add_l", "elbow_flex_l",
]

JOINT_GROUPS = OrderedDict({
    "Sagittal lower body": SAGITTAL_JOINTS,
    "Right hip": ["hip_flexion_r", "hip_adduction_r", "hip_rotation_r"],
    "Left hip": ["hip_flexion_l", "hip_adduction_l", "hip_rotation_l"],
    "Trunk and pelvis": [
        "pelvis_tilt", "pelvis_list",
        "lumbar_extension", "lumbar_bending",
    ],
})

# ---------------------------------------------------------------------------
# Marker / skeleton definitions
# ---------------------------------------------------------------------------

MARKER_MAPPING = {
    "C7": "C7", "sternum": "STRN",
    "r_ASIS": "RASI", "l_ASIS": "LASI",
    "r_PSIS": "RPSI", "l_PSIS": "LPSI",
    "r_shoulder": "RSHO", "l_shoulder": "LSHO",
    "r_elbow": "RELB", "l_elbow": "LELB",
    "r_wrist_radius": "RWRA", "l_wrist_radius": "LWRA",
    "r_wrist_ulna": "RWRB", "l_wrist_ulna": "LWRB",
    "r_index": "RFIN", "l_index": "LFIN",
    "r_knee": "RKNE", "l_knee": "LKNE",
    "r_ankle": "RANK", "l_ankle": "LANK",
    "r_calc": "RHEE", "l_calc": "LHEE",
    "r_toe": "RTOE", "l_toe": "LTOE",
}

SKELETON_EDGES = [
    ("C7", "STRN"), ("C7", "RSHO"), ("C7", "LSHO"),
    ("RSHO", "RELB"), ("RELB", "RWRA"), ("RELB", "RWRB"),
    ("LSHO", "LELB"), ("LELB", "LWRA"), ("LELB", "LWRB"),
    ("RASI", "LASI"), ("RASI", "RPSI"), ("LASI", "LPSI"), ("RPSI", "LPSI"),
    ("RASI", "RKNE"), ("RKNE", "RANK"), ("RANK", "RTOE"), ("RANK", "RHEE"),
    ("LASI", "LKNE"), ("LKNE", "LANK"), ("LANK", "LTOE"), ("LANK", "LHEE"),
]


# ---------------------------------------------------------------------------
# Trial candidate definition
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrialCandidate:
    scenario: str
    key: str
    mocap_ik: str
    mocap_marker: str
    front: str
    side: str
    scenario_type: str
    speed: float


def build_candidates() -> list[TrialCandidate]:
    """Enumerate all usable MoCap × OpenCap trial combinations per scenario."""
    specs: list[TrialCandidate] = []

    def add(scenario, mocap_bases, front_files, side_files, scenario_type, speed):
        for mocap_base in mocap_bases:
            for front in front_files:
                for side in side_files:
                    specs.append(TrialCandidate(
                        scenario=scenario, key="best_usable",
                        mocap_ik=f"{mocap_base}_ik.mot",
                        mocap_marker=f"{mocap_base}.trc",
                        front=front, side=side,
                        scenario_type=scenario_type, speed=speed,
                    ))

    add("Static T-Pose", ["static_segment_0"],
        ["StaticTPose.mot"], ["StaticTPose.mot"], "static", 0.0)

    add("Slow Walking",
        ["slow walking_segment_0", "slow walking02_segment_0",
         "slow walking03_segment_0", "slow walking04_segment_0"],
        ["SlowWalking.mot", "SlowWalking2.mot", "SlowWalking4.mot", "SlowWalking_1.mot"],
        ["SlowWalking.mot", "SlowWalking2.mot", "SlowWalking3.mot",
         "SlowWalking4.mot", "SlowWalkin.mot"],
        "gait", 0.8)

    add("Fast Walking",
        ["fast walking01_segment_0", "fast walking02_segment_0",
         "fast walking03_segment_0", "fast walking04_segment_0"],
        ["FastWalking1_1.mot", "FastWalking1_2.mot", "FastWalking2.mot",
         "FastWalking3.mot", "FastWalking4.mot"],
        ["FastWalking1.mot", "FastWalking1_1.mot", "FastWalking2.mot",
         "FastWalking3.mot", "FastWalking4.mot"],
        "gait", 1.3)

    add("Jogging",
        ["jogging01_segment_0", "jogging02_segment_0",
         "jogging03_segment_0", "jogging04_segment_0"],
        ["Jogging1.mot", "Jogging2.mot", "Jogging3.mot", "Jogging4.mot"],
        ["Jogging1.mot", "Jogging2_1.mot", "Jogging3_good.mot", "Jogging4.mot"],
        "gait", 2.0)

    add("Squat",
        ["squat01_segment_0", "squat02_segment_0",
         "squat03_segment_0", "squat04_segment_0"],
        ["Squat1.mot", "Squat1_1.mot", "Squat2.mot", "Squat2_1.mot",
         "Squat3.mot", "Squat3_1.mot", "Squat4.mot", "Squat4_1.mot"],
        ["Squat1.mot", "Squat2.mot", "Squat3.mot", "Squat4.mot"],
        "cyclic", 0.0)

    return specs


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def parse_mot_file(path: Path) -> pd.DataFrame | None:
    """Parse an OpenSim .mot inverse-kinematics file."""
    if not path.exists():
        return None
    header_end = 0
    in_degrees = None
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for i, line in enumerate(fh):
            stripped = line.strip()
            if stripped.startswith("inDegrees="):
                in_degrees = "yes" in stripped.lower()
            if stripped == "endheader":
                header_end = i + 1
                break
    df = pd.read_csv(path, sep="\t", skiprows=header_end)
    df.columns = df.columns.str.strip()
    df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=["time"]).astype(float)
    if in_degrees is False:
        angle_cols = [c for c in df.columns
                      if c != "time" and not c.endswith(("_tx", "_ty", "_tz"))]
        df.loc[:, angle_cols] = np.degrees(df[angle_cols])
    return df.reset_index(drop=True)


def parse_trc_file(path: Path) -> tuple[pd.DataFrame, float] | tuple[None, None]:
    """Parse an OpenSim .trc marker file."""
    if not path.exists():
        return None, None
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(lines) < 6:
        return None, None
    rate = float(lines[2].split()[0])
    marker_names = [item.strip() for item in lines[3].split("\t") if item.strip()]
    markers = marker_names[2:]
    columns = ["Frame#", "Time"]
    for m in markers:
        columns.extend([f"{m}_X", f"{m}_Y", f"{m}_Z"])
    df = pd.read_csv(path, sep="\t", skiprows=5, header=None)
    df = df.dropna(axis=1, how="all")
    df = df.iloc[:, :len(columns)]
    df.columns = columns[:len(df.columns)]
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["Time"]).reset_index(drop=True)
    return df, rate


def rename_opencap_markers(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Rename OpenCap marker columns to MoCap naming convention."""
    if df is None:
        return None
    mapping = {}
    for opencap, mocap in MARKER_MAPPING.items():
        for axis in "XYZ":
            mapping[f"{opencap}_{axis}"] = f"{mocap}_{axis}"
    return df.rename(columns=mapping)


# ---------------------------------------------------------------------------
# Signal processing
# ---------------------------------------------------------------------------

def resample(df: pd.DataFrame, fs: float = 60.0) -> pd.DataFrame:
    """Resample a time-series DataFrame to a uniform sampling rate."""
    time = df["time"].to_numpy(dtype=float)
    rel_time = time - time[0]
    dur = rel_time[-1]
    n = max(2, int(round(dur * fs)) + 1)
    target = np.linspace(0, dur, n)
    out = {"time": target}
    for col in df.columns:
        if col == "time":
            continue
        values = pd.to_numeric(df[col], errors="coerce").interpolate().bfill().ffill()
        out[col] = np.interp(target, rel_time, values.to_numpy(dtype=float))
    return pd.DataFrame(out)


def lowpass(values: np.ndarray, fs: float = 60.0, cutoff: float = 6.0) -> np.ndarray:
    """Fourth-order Butterworth low-pass filter."""
    values = np.asarray(values, dtype=float)
    if len(values) < 20 or np.nanstd(values) < 1e-9:
        return values
    b, a = signal.butter(4, min(cutoff / (0.5 * fs), 0.99), btype="low")
    if len(values) < 3 * max(len(a), len(b)):
        return values
    return signal.filtfilt(b, a, values)


def best_lag(ref: np.ndarray, test: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Cross-correlation lag detection between two signals."""
    ref = (ref - np.mean(ref)) / (np.std(ref) + 1e-12)
    test = (test - np.mean(test)) / (np.std(test) + 1e-12)
    corr = signal.correlate(ref, test, mode="full")
    lags = signal.correlation_lags(len(ref), len(test), mode="full")
    valid = np.abs(lags) <= max_lag
    corr, lags = corr[valid], lags[valid]
    idx = int(np.argmax(corr))
    return int(lags[idx]), float(corr[idx] / min(len(ref), len(test)))


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------

def align_pair(
    mocap: pd.DataFrame, opencap: pd.DataFrame,
    scenario_type: str, fs: float = 60.0,
) -> tuple[pd.DataFrame, pd.DataFrame, int, float, str]:
    """Temporally align a MoCap/OpenCap pair via cross-correlation."""
    m = resample(mocap, fs)
    o = resample(opencap, fs)

    if scenario_type == "static":
        n = min(len(m), len(o))
        m, o = m.iloc[:n].reset_index(drop=True), o.iloc[:n].reset_index(drop=True)
        m["time"], o["time"] = np.arange(n) / fs, np.arange(n) / fs
        return m, o, 0, math.nan, "static_trim"

    candidates = [
        "knee_angle_r", "knee_angle_l", "hip_flexion_r",
        "hip_flexion_l", "ankle_angle_r", "ankle_angle_l",
    ]
    valid = [j for j in candidates if j in m.columns and j in o.columns]
    if not valid:
        valid = [c for c in COMPARABLE_JOINTS if c in m.columns and c in o.columns]
    if not valid:
        return m.iloc[:0], o.iloc[:0], 0, math.nan, "no_common_joint"

    lags, corrs = [], []
    for joint in valid:
        ref = lowpass(m[joint].to_numpy(dtype=float), fs)
        test = lowpass(o[joint].to_numpy(dtype=float), fs)
        lag, corr = best_lag(ref, test, min(len(ref), len(test)) // 2)
        lags.append(lag)
        corrs.append(corr)

    lag = int(np.median(lags))
    corr = float(np.nanmean(corrs))

    if lag > 0:
        m = m.iloc[lag:].reset_index(drop=True)
    elif lag < 0:
        o = o.iloc[-lag:].reset_index(drop=True)

    n = min(len(m), len(o))
    m, o = m.iloc[:n].reset_index(drop=True), o.iloc[:n].reset_index(drop=True)
    m["time"], o["time"] = np.arange(n) / fs, np.arange(n) / fs

    for joint in set(COMPARABLE_JOINTS) & set(m.columns) & set(o.columns):
        m.loc[:, joint] = lowpass(m[joint].to_numpy(dtype=float), fs)
        o.loc[:, joint] = lowpass(o[joint].to_numpy(dtype=float), fs)

    return m, o, lag, corr, ",".join(valid)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(ref: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Compute per-joint agreement metrics between reference and test kinematics."""
    rows = []
    for joint in COMPARABLE_JOINTS:
        if joint not in ref.columns or joint not in test.columns:
            continue
        n = min(len(ref), len(test))
        r = ref[joint].to_numpy(dtype=float)[:n]
        t = test[joint].to_numpy(dtype=float)[:n]
        diff = t - r
        rmse = float(np.sqrt(np.mean(diff**2)))
        mae = float(np.mean(np.abs(diff)))
        centered_rmse = float(np.sqrt(np.mean(((t - t.mean()) - (r - r.mean()))**2)))
        if np.std(r) > 0.1 and np.std(t) > 0.1:
            pearson = float(stats.pearsonr(r, t).statistic)
        else:
            pearson = math.nan
        grand = np.mean(np.concatenate([r, t]))
        ss_total = np.sum((r - grand)**2) + np.sum((t - grand)**2)
        mean_curve = (r + t) / 2.0
        ss_within = np.sum((r - mean_curve)**2) + np.sum((t - mean_curve)**2)
        cmc = float(np.sqrt(max(0.0, 1.0 - ss_within / ss_total))) if ss_total > 1e-12 else 1.0
        rows.append({
            "Joint": joint,
            "RMSE_deg": rmse, "Centered_RMSE_deg": centered_rmse,
            "MAE_deg": mae, "Pearson_r": pearson, "CMC": cmc,
            "Mean_Diff_deg": float(np.mean(diff)),
            "ROM_MoCap_deg": float(np.ptp(r)),
            "ROM_OpenCap_deg": float(np.ptp(t)),
            "ROM_Diff_deg": float(np.ptp(t) - np.ptp(r)),
        })
    return pd.DataFrame(rows)


def metric_summary(metrics: pd.DataFrame, joints: list[str]) -> dict[str, float]:
    """Aggregate metrics over a subset of joints."""
    subset = metrics[metrics["Joint"].isin(joints)]
    if subset.empty:
        return {k: math.nan for k in ("rmse", "centered_rmse", "mae", "r", "cmc")}
    return {
        "rmse": float(subset["RMSE_deg"].mean()),
        "centered_rmse": float(subset["Centered_RMSE_deg"].mean()),
        "mae": float(subset["MAE_deg"].mean()),
        "r": float(subset["Pearson_r"].mean(skipna=True)),
        "cmc": float(subset["CMC"].mean()),
    }


# ---------------------------------------------------------------------------
# Trial scoring
# ---------------------------------------------------------------------------

def score_pair(
    scenario_type: str, rmse: float, centered_rmse: float,
    pearson: float, cmc: float, lag_s: float, mocap_marker_err: float,
) -> float:
    if scenario_type == "static":
        return -rmse
    marker_penalty = 0.0 if math.isnan(mocap_marker_err) else mocap_marker_err
    pearson = 0.0 if math.isnan(pearson) else pearson
    cmc = 0.0 if math.isnan(cmc) else cmc
    return (0.55 * pearson + 0.35 * cmc - 0.020 * centered_rmse
            - 0.003 * rmse - 0.015 * abs(lag_s) - 0.020 * marker_penalty)


def score_candidate(
    scenario_type: str,
    front_summary: dict, side_summary: dict,
    front_lag: int, side_lag: int, mocap_marker_err: float,
) -> float:
    if scenario_type == "static":
        return -0.5 * (front_summary["rmse"] + side_summary["rmse"])
    r = np.nanmean([front_summary["r"], side_summary["r"]])
    cmc = np.nanmean([front_summary["cmc"], side_summary["cmc"]])
    centered = np.nanmean([front_summary["centered_rmse"], side_summary["centered_rmse"]])
    raw = np.nanmean([front_summary["rmse"], side_summary["rmse"]])
    lag_penalty = (abs(front_lag) + abs(side_lag)) / 60.0
    marker_penalty = 0.0 if math.isnan(mocap_marker_err) else mocap_marker_err
    return (0.50 * r + 0.35 * cmc - 0.018 * centered
            - 0.003 * raw - 0.015 * lag_penalty - 0.02 * marker_penalty)


# ---------------------------------------------------------------------------
# Marker skeleton helpers
# ---------------------------------------------------------------------------

def marker_frame(df: pd.DataFrame, frame_idx: int) -> dict[str, np.ndarray]:
    """Extract 3-D marker positions from a single frame."""
    frame_idx = int(np.clip(frame_idx, 0, len(df) - 1))
    row = df.iloc[frame_idx]
    out: dict[str, np.ndarray] = {}
    for col in df.columns:
        if not col.endswith("_X"):
            continue
        name = col[:-2]
        triplet = [f"{name}_X", f"{name}_Y", f"{name}_Z"]
        if all(c in df.columns for c in triplet):
            values = row[triplet].to_numpy(dtype=float)
            if np.all(np.isfinite(values)):
                out[name] = values
    return out


def similarity_align(
    source: dict[str, np.ndarray], target: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], float, int]:
    """Rigid + scale Procrustes alignment of source markers onto target."""
    names = sorted(set(source) & set(target))
    if len(names) < 4:
        return source, math.nan, len(names)

    x = np.vstack([source[n] for n in names])
    y = np.vstack([target[n] for n in names])
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    x0, y0 = x - x_mean, y - y_mean

    scale = np.linalg.norm(y0) / (np.linalg.norm(x0) + 1e-12)
    h = (scale * x0).T @ y0
    u, _, vt = np.linalg.svd(h)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1
        rot = u @ vt

    aligned = {n: (scale * (v - x_mean)) @ rot + y_mean for n, v in source.items()}
    err = [np.linalg.norm(aligned[n] - target[n]) for n in names]
    return aligned, float(np.sqrt(np.mean(np.square(err)))), len(names)


def duration(df: pd.DataFrame) -> float:
    return float(df["time"].iloc[-1] - df["time"].iloc[0])


def marker_error(mocap_ik_path: str, mocap_ik_dir: Path) -> float:
    """Read MoCap IK marker errors CSV and return mean error."""
    csv_path = mocap_ik_dir / mocap_ik_path.replace("_ik.mot", "_marker_errors.csv")
    if not csv_path.exists():
        return math.nan
    df = pd.read_csv(csv_path, index_col=0)
    numeric = df.apply(pd.to_numeric, errors="coerce")
    return float(numeric.iloc[0].mean())


def scenario_slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "").replace("/", "_")
