# OpenCap Monocular vs. Motion Capture Benchmark

Quantitative comparison of [OpenCap](https://www.opencap.ai/) smartphone-based markerless pose estimation against optical motion capture (processed via [AddBiomechanics](https://addbiomechanics.org/) with the Rajagopal 2016 model). Five movement scenarios — static T-pose, slow walking, fast walking, jogging, and squat — captured simultaneously with MoCap and two OpenCap camera positions (front and side).

## Movement Recordings

<p align="center">
  <img src="results/gifs/slow_walking.gif" width="280" alt="Slow Walking">
  <img src="results/gifs/fast_walking.gif" width="280" alt="Fast Walking">
  <img src="results/gifs/jogging.gif" width="280" alt="Jogging">
</p>
<p align="center">
  <img src="results/gifs/squat.gif" width="280" alt="Squat">
  <img src="results/gifs/static_tpose.gif" width="280" alt="Static T-Pose">
</p>

## Results

### Sagittal Kinematics Agreement

| Scenario | Camera | RMSE (°) | Centered RMSE (°) | Pearson r | CMC |
|---|---|---|---|---|---|
| Static T-Pose | Front | 4.27 | 0.80 | 0.23 | 0.33 |
| Static T-Pose | Side | 3.99 | 0.78 | −0.11 | 0.29 |
| Slow Walking | Front | 14.45 | 12.63 | 0.39 | 0.79 |
| Slow Walking | Side | 18.50 | 16.06 | 0.35 | 0.76 |
| Fast Walking | Front | 19.37 | 17.45 | 0.22 | 0.74 |
| **Fast Walking** | **Side** | **6.07** | **4.63** | **0.92** | **0.96** |
| Jogging | Front | 20.39 | 16.67 | 0.18 | 0.69 |
| Jogging | Side | 12.46 | 11.41 | 0.76 | 0.92 |
| **Squat** | **Side** | **8.38** | **6.37** | **0.97** | **0.99** |
| Squat | Front | 17.73 | 14.98 | 0.93 | 0.96 |

Side camera consistently outperforms front camera for sagittal-plane movements. Best agreement on squat (side) and fast walking (side) with CMC > 0.95.

### RMSE by Scenario

<p align="center">
  <img src="results/figures/14_mean_rmse_by_scenario.png" width="600" alt="Mean RMSE by Scenario">
</p>

### Pearson Correlation

<p align="center">
  <img src="results/figures/15_pearson_correlation_by_scenario.png" width="600" alt="Pearson Correlation by Scenario">
</p>

### Kinematic Waveforms

Sagittal-plane joint angles (hip, knee, ankle) — MoCap reference vs. OpenCap front and side:

<p align="center">
  <img src="results/figures/fast_walking_sagittal_kinematics.png" width="800" alt="Fast Walking Kinematics">
</p>

<p align="center">
  <img src="results/figures/squat_sagittal_kinematics.png" width="800" alt="Squat Kinematics">
</p>

### Marker Skeleton Overlays

3-D marker positions from MoCap and OpenCap aligned via Procrustes transformation:

<p align="center">
  <img src="results/figures/squat_side_marker_skeleton_overlay.png" width="800" alt="Squat Side Marker Overlay">
</p>

<p align="center">
  <img src="results/figures/jogging_side_marker_skeleton_overlay.png" width="800" alt="Jogging Side Marker Overlay">
</p>

## Quick Start

```bash
git clone https://github.com/dipesh-m/opencap-mocap-benchmark.git
cd opencap-mocap-benchmark
pip install -r requirements.txt
python run_analysis.py
```

Regenerates all metrics and figures into `results/`.

## Project Structure

```
├── data/                   # Selected best-trial data only
│   ├── mocap/              # MoCap IK (.mot) and marker (.trc) files
│   ├── opencap_front/      # Front-camera kinematics and markers
│   └── opencap_side/       # Side-camera kinematics and markers
├── src/
│   ├── analysis.py         # Alignment, metrics, trial selection
│   ├── visualization.py    # Plotting and skeleton overlay
│   └── data_pipeline.py    # TRC file I/O utilities
├── results/
│   ├── metrics/            # CSV summary tables
│   ├── figures/            # Generated plots
│   └── gifs/               # Movement recordings
├── .github/
│   ├── METHODOLOGY.md      # Data collection and processing details
│   └── CONTRIBUTING.md     # Reproduction instructions
├── run_analysis.py         # Single entry point
├── requirements.txt
└── LICENSE
```

## License

MIT
