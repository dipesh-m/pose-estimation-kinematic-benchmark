# OpenCap Monocular vs. Motion Capture Benchmark

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

A quantitative benchmarking framework comparing **OpenCap Monocular** (single-smartphone 3D pose estimation) against optical **Motion Capture** (ground-truth reference processed via AddBiomechanics & Rajagopal 2016 model).

*Conducted at the Machine Learning and Data Analytics Lab (MaD Lab), Department of Artificial Intelligence in Biomedical Engineering (AIBE), Friedrich-Alexander-Universität Erlangen-Nürnberg (FAU).*

---

<p align="center">
  <img src="results/gifs/fast_walking.gif" width="220" height="352" alt="Fast Walking Demo" />
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="results/gifs/squat.gif" width="220" height="352" alt="Squat Demo" />
</p>

<p align="center">
  <em>Simultaneous monocular smartphone recordings vs. 39-marker optical motion capture across dynamic tasks.</em>
</p>

---

## Benchmark Highlights

- **Squat Kinematics (Side View)**: $r = 0.97$, $\text{RMSE} = 8.38^\circ$ (Strong agreement on high range-of-motion depth tasks)
- **Fast Walking (Side View)**: $r = 0.92$, $\text{RMSE} = 6.07^\circ$ (Accurate sagittal plane stride extension tracking)
- **Camera View Effect**: Lateral phone placement significantly outperforms fronto-parallel capture for sagittal limb kinematics.

---

## Kinematic Waveform Benchmarks

<p align="center">
  <img src="results/figures/18_fast_walking_waveforms_paired_rl.png" width="800" alt="Fast Walking Kinematics Waveforms" />
</p>

---

## Marker Skeleton Alignment

<p align="center">
  <img src="results/figures/11_fast_marker_overlay.png" width="800" alt="Fast Walking Marker Overlay" />
</p>

---

## Quick Start

```bash
git clone https://github.com/dipesh-m/pose-estimation-kinematic-benchmark.git
cd pose-estimation-kinematic-benchmark

pip install -r requirements.txt
python run_analysis.py
```

---

## Repository Structure

```
├── data/                   # Benchmark input datasets (.mot & .trc)
├── src/                    # Benchmark engine
│   ├── analysis.py         # Cross-correlation alignment & evaluation metrics
│   ├── visualization.py    # Waveform plots & Procrustes skeleton overlays
│   └── data_pipeline.py    # OpenSim TRC parsing & cubic spline resampling
├── results/                # Output metrics, figures, & movement recordings
└── run_analysis.py         # Main entry point
```

---

## License

[MIT](LICENSE)
