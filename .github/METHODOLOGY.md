# Methodology

## Data Collection

A single participant performed five movement scenarios on an instrumented treadmill inside a motion-capture laboratory:

| Scenario | Speed | Description |
|---|---|---|
| Static T-Pose | 0 m/s | Standing still, arms outstretched |
| Slow Walking | 0.8 m/s | Treadmill walking at comfortable pace |
| Fast Walking | 1.3 m/s | Treadmill walking at brisk pace |
| Jogging | 2.0 m/s | Treadmill jogging |
| Squat | 0 m/s | Deep bodyweight squats |

Each scenario was repeated 3–4 times to allow rejection of failed captures.

### Reference system (MoCap)

Optical motion capture with reflective markers, processed through [AddBiomechanics](https://addbiomechanics.org/) using the Rajagopal 2016 musculoskeletal model. Provides inverse-kinematics `.mot` files and `.trc` marker trajectories at ~100 Hz.

### Test system (OpenCap)

[OpenCap](https://www.opencap.ai/) monocular smartphone-based markerless pose estimation. Captures were made simultaneously from two phone positions:
- **Front**: camera facing the participant
- **Side**: camera at 90° lateral view

OpenCap outputs `.mot` kinematics and `.trc` virtual marker files at 60 Hz.

## Processing Pipeline

1. **Trial enumeration**: All valid MoCap × OpenCap trial combinations are built per scenario. Multiple repetitions and duplicate OpenCap captures (e.g., `Squat2` / `Squat2_1`) are evaluated as alternatives.

2. **Resampling**: Both MoCap and OpenCap signals are resampled to a uniform 60 Hz using linear interpolation.

3. **Temporal alignment**: For dynamic trials, OpenCap is aligned to MoCap using cross-correlation over the sagittal hip, knee, and ankle angles. The median lag across all reference joints is applied. Static T-pose trials are duration-trimmed without cross-correlation.

4. **Filtering**: A 6 Hz fourth-order Butterworth low-pass filter is applied to all comparable joint-angle signals after alignment.

5. **Trial selection**: Each trial combination is scored using a weighted composite of Pearson correlation, CMC, centered RMSE, raw RMSE, alignment lag, and MoCap marker-fitting error. The best-scoring front and side pairings are selected independently per scenario.

## Metrics

| Metric | Definition |
|---|---|
| RMSE | Root mean square error (degrees) |
| Centered RMSE | RMSE after removing mean offset from both signals |
| MAE | Mean absolute error (degrees) |
| Pearson r | Pearson correlation coefficient |
| CMC | Coefficient of multiple correlation |
| ROM diff | Range-of-motion difference (degrees) |

## Marker Skeleton Overlay

For qualitative validation, 3-D marker positions from a representative frame are extracted from both MoCap `.trc` and OpenCap `.trc` files. OpenCap markers are renamed to the MoCap convention and aligned using rigid + scale Procrustes transformation. The resulting skeleton overlays show whether the markerless system produces anatomically plausible body geometry.

## Reproducibility

```bash
pip install -r requirements.txt
python run_analysis.py
```

All figures and metric CSVs are regenerated into `results/`.
