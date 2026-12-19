# G9 E7 initialization pilot

The pilot estimates initial attitude and velocity from stereo images and IMU data and measures time to the first supported position. After initialization, all four variants use the full E6 baseline A visual update, zero-velocity correction and reset rules.

| Mode | Initialization |
| --- | --- |
| A | Estimate gravity and gyroscope bias from the first 200 IMU samples, as in E6. |
| fixed_g | Use the same initial rotation and biases as A. Set the propagation gravity magnitude to the calibrated value of 9.81 m/s². |
| wait_rest | Require about one continuous second of stationary stereo and IMU evidence and at least 200 IMU samples before publishing. |
| stereo_imu | Check for rest first. During motion, use matched stereo geometry and integrated IMU data to estimate velocity, gravity direction and sensor biases. Publish only after the geometry and observability checks pass. |

## Local replay

Prepare the pinned MSCKF checkout, V2 inputs and cached MH prefix. From this directory the pilot runs all four modes on the first 241 frames of both flights, checks the results and calculates scores. Each run gets a new subdirectory under `results`.

```powershell
py -3.11 pilot.py
```

To run selected modes on a full flight, use the commands below. The runner writes trajectories, initialization, rest and reset records without reading the reference. Scoring is a separate step.

```powershell
py -3.11 run_startup.py --cache ..\cache\V2_01_easy.npz --modes A stereo_imu --out results\V2_01_full_01
py -3.11 score_startup.py --cache ..\cache\V2_01_easy.npz --run results\V2_01_full_01 --json results\V2_01_full_01\scores.json
```

Use `--upstream` to specify the pinned source checkout and `--v2` to locate the V2 pilot input. Python 3.11 or later, NumPy, SciPy, PyYAML and psutil are required. The runner uses saved features and single-threaded numerical libraries. It needs neither a GPU nor OpenCV.

## Estimation and checks

- The inputs are undistorted stereo coordinates and track IDs. Every 0.25 seconds the estimator triangulates points, selects deterministic samples and fits relative camera motion with robust stereo reprojection errors. Calibrated extrinsics map camera poses into body coordinates.
- The most recent seven to nine keyframes constrain gyroscope bias through integrated IMU and visual rotations. Metric displacements constrain initial velocity, gravity direction at fixed magnitude and accelerometer bias. The estimator propagates these to the current time. It defers initialization when IMU samples, shared features or rotation are insufficient or gravity and accelerometer bias cannot be separated.
- The 3 px reprojection tolerance, 12 shared inliers, 0.001 minimum singular-value ratio, bias regularization and covariance floors are engineering assumptions. They have no calibrated field confidence or divergence probability. Slow motion with distant features can appear stationary.
- `test_startup.py` covers stereo-to-body transforms, accelerated and rotating synthetic trajectories, constant-speed degeneracy, IMU gaps and delayed publication. `verify_run.py` compares states, position and velocity covariance, timestamps and resets with E6. It also truncates future inputs to check that initialization and published states remain identical on the same machine.

## Metrics

- `first_published_s` measures time from the first camera timestamp to the first position. `camera_no_output_s` counts time with continuous input and no output.
- `first_sustained_1s_relative_quality_s` is the first time a full second meets both one-second body-frame relative error limits, 1 m translation and 15° rotation. This retrospective development metric differs from the E6 cumulative quality-loss time.
- At prespecified 3, 5 and 10 second camera times, align once when both an estimate and reference exist and score the remaining poses. Missing output at that time makes the comparison unavailable. Interpret one-second RMSE alongside publication delay and the number of valid intervals.
- The pilot reuses previously examined 12-second windows of V2_01 and MH_01. V2 uses time-corrected raw Vicon body poses. MH uses a fused reference that includes IMU measurements. Its first 241 frames form a contiguous prefix with a source record and SHA-256. The pilot does not assess full-flight accuracy, unseen flights, map recovery, loop closure or real-time performance.

## Sources

`baseline/origins.json` records the E5 and E6 baseline sources and hashes. One legacy memory query was adapted for Windows. The loader checks five Git blobs before reading the pinned MSCKF source. Use the original reproduction package to regenerate features from raw images.

[EuRoC sensors and ground truth](https://projects.asl.ethz.ch/datasets/euroc-mav/) · [Pinned MSCKF source](https://github.com/uoip/stereo_msckf/tree/f8412830b09994ca7c681eb36a0039154a387901) · [OpenVINS initialization](https://docs.openvins.com/classov__init_1_1InertialInitializer.html)
