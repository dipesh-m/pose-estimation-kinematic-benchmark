# OpenCap Monocular vs. Motion Capture Benchmark

A quantitative benchmarking study comparing **OpenCap Monocular** (smartphone-based 3D pose estimation) against **Optical Motion Capture** (reference ground truth processed via AddBiomechanics / Rajagopal 2016 model). Evaluates joint kinematics across five movement scenarios: *Static T-Pose, Slow Walking (0.8 m/s), Fast Walking (1.3 m/s), Jogging (2.0 m/s), and Squat*.

---

## Movement Demonstrations

<p align="center">
  <img src="results/gifs/fast_walking.gif" width="260" alt="Fast Walking Demo" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="results/gifs/squat.gif" width="260" alt="Squat Demo" />
</p>

---

## Key Results Summary

### Kinematic Agreement Across Scenarios

| Movement Scenario | Camera View | RMSE (°) | Centered RMSE (°) | Pearson *r* | CMC |
|---|:---:|:---:|:---:|:---:|:---:|
| **Static T-Pose** | Front | 4.27 | 0.80 | 0.23 | 0.33 |
| | Side | 3.99 | 0.78 | -0.11 | 0.29 |
| **Slow Walking** (0.8 m/s) | Front | 14.39 | 12.60 | 0.39 | 0.79 |
| | Side | 18.50 | 16.06 | 0.35 | 0.76 |
| **Fast Walking** (1.3 m/s) | Front | 21.96 | 19.11 | 0.14 | 0.69 |
| | **Side** | **6.07** | **4.63** | **0.92** | **0.96** |
| **Jogging** (2.0 m/s) | Front | 27.99 | 20.80 | 0.16 | 0.63 |
| | **Side** | **12.46** | **11.41** | **0.76** | **0.92** |
| **Squat** | Front | 37.13 | 23.42 | 0.70 | 0.83 |
| | **Side** | **8.38** | **6.37** | **0.97** | **0.99** |

---

## Benchmark Visualizations

### Performance Overview
<p align="center">
  <img src="results/figures/03_comparison_table.png" width="700" alt="Comparison Table Overview" />
</p>

<p align="center">
  <img src="results/figures/14_mean_rmse_by_scenario.png" width="420" alt="Mean RMSE by Scenario" />
  &nbsp;
  <img src="results/figures/15_pearson_correlation_by_scenario.png" width="420" alt="Pearson Correlation by Scenario" />
</p>

### Kinematic Waveforms (MoCap vs. OpenCap Front & Side)
<p align="center">
  <img src="results/figures/18_fast_walking_waveforms_paired_rl.png" width="750" alt="Fast Walking Kinematics Waveforms" />
</p>

<p align="center">
  <img src="results/figures/20_squat_waveforms_paired_rl.png" width="750" alt="Squat Kinematics Waveforms" />
</p>

### Marker Skeleton Overlay
<p align="center">
  <img src="results/figures/11_fast_marker_overlay.png" width="750" alt="Fast Walking Marker Overlay" />
</p>

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/dipesh-m/pose-estimation-kinematic-benchmark.git
cd pose-estimation-kinematic-benchmark

# Install dependencies
pip install -r requirements.txt

# Run full benchmarking pipeline
python run_analysis.py
```

---

## Repository Organization

```
├── data/                   # Benchmark input datasets
│   ├── mocap/              # Reference optical MoCap IK (.mot) & marker (.trc) files
│   ├── opencap_front/      # OpenCap front camera kinematics & markers
│   └── opencap_side/       # OpenCap side camera kinematics & markers
├── src/                    # Benchmark codebase
│   ├── analysis.py         # Temporal cross-correlation & metric evaluation
│   ├── visualization.py    # Waveforms, error charts, & skeleton overlays
│   └── data_pipeline.py    # TRC parsing & cubic spline resampling
├── results/                # Benchmarking outputs
│   ├── metrics/            # Calculated metric CSV tables
│   ├── figures/            # Presentation-ready figures
│   └── gifs/               # Sample movement recordings
├── .github/
│   ├── METHODOLOGY.md      # Experimental & preprocessing methodology
│   └── CONTRIBUTING.md     # Reproduction guidelines
├── run_analysis.py         # Entry point script
├── requirements.txt        # Dependencies
└── LICENSE                 # MIT License
```

---

## License

[MIT License](LICENSE)
