# Contributing

## Reproducing Results

```bash
git clone https://github.com/dipesh-m/opencap-mocap-benchmark.git
cd opencap-mocap-benchmark
pip install -r requirements.txt
python run_analysis.py
```

All metric CSVs and figures are regenerated into `results/`.

## Project Structure

```
├── data/                   # Input data (selected best trials only)
│   ├── mocap/              # MoCap IK and marker files
│   ├── opencap_front/      # OpenCap front-camera captures
│   └── opencap_side/       # OpenCap side-camera captures
├── src/                    # Source code
│   ├── analysis.py         # Core analysis logic
│   ├── visualization.py    # Plotting functions
│   └── data_pipeline.py    # TRC file utilities
├── results/                # Output
│   ├── metrics/            # CSV tables
│   ├── figures/            # Generated plots
│   └── gifs/               # Movement recordings
└── run_analysis.py         # Entry point
```

## Adding New Data

Place MoCap IK `.mot` files in `data/mocap/kinematics/`, marker `.trc` files in `data/mocap/markers/`, and corresponding OpenCap files in the appropriate `opencap_front/` or `opencap_side/` subdirectories. Update the trial candidate definitions in `src/analysis.py` → `build_candidates()`.
