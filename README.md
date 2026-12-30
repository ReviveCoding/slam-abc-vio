# SLAM-ABC VIO

SLAM-ABC VIO evaluates how soon a stereo-inertial estimator can publish a reliable body pose after startup or an in-flight restart. It pairs EuRoC MAV camera and IMU observations on the original camera clock. The primary comparison holds the MSCKF backend fixed and changes only the initializer.

On seven paired EuRoC flights, the default initializer started first in every tested window. Adding fixed PnP recovery left initialization states and trajectories unchanged. In a separate nine-flight survey, recovery supplied an accepted initial pose in four of the 20 windows. [Startup and recovery results](TECHNICAL_REPORT.md)

The default initializer, E7, can start from a stationary interval or estimate motion from stereo correspondences and inertial integration. The recovery policy gets an opportunity when E7 has not initialized and the stereo link lacks shared depths or fails its geometric consensus check. It fits a pose from past stereo depths and current left-camera bearings with perspective-n-point (PnP), then requires fresh visual support before releasing an initial state. Offline reference poses are reserved for scoring.

## Results

| Development comparison | Observed outcome |
| --- | --- |
| E7 and fixed PnP recovery, seven flights | All 14 runs completed and scored. E7 initialized first on every paired 20–60 s window. The initialization states and emitted trajectories matched. Mean differences in B and B+U were both 0.00 s. |
| Recovery opportunity, nine flights | A survey of 20 complete 40 s windows found five with eligible failures before initialization. The fixed recovery policy supplied the accepted initialization in four windows. |
| Correspondence expansion and geometry-weighted pose refinement | Across 1,900 matched frame pairs, the combination retained all 1,665 existing successful links and added 18. Six new links occurred before initialization, one entered a proposed fit, and none supported an accepted initialization. E7 remains the default. |

B counts seconds of missing or poor output on observed camera intervals. U counts published seconds without a quality score. We also report camera gaps and relative position and orientation errors on shared valid pairs at 1, 5, 10, and 20 s. The published tables retain unsuccessful and deferred cases. [Results, denominators, and failure analysis](evidence/README.md)

## E8 covariance weights

The E8 measurement-noise comparison used these coefficients and scales fitted on V1_01_easy.

[scales.json](https://github.com/ReviveCoding/slam-abc-vio/releases/download/weights-covariance-e8/scales.json) · [models.json](https://github.com/ReviveCoding/slam-abc-vio/releases/download/weights-covariance-e8/models.json) · [Inference and evaluation](WEIGHTS.md) · [Release notes and checksums](https://github.com/ReviveCoding/slam-abc-vio/releases/tag/weights-covariance-e8)

## Reproduce the checks

To audit the published numbers first, run `python3 evidence/verify.py` from the source directory. It verifies nine CSV checksums, the registered comparison windows, and the frozen source identities using the Python standard library.

For the numerical tests and flight runner, use a Git checkout on a Linux or WSL filesystem with Python 3.11. The runner records the Git commit and publishes results using hard links and symbolic links. Install the dependencies from the root of the checkout.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/uoip/stereo_msckf.git stereo_msckf
git -C stereo_msckf checkout --detach f8412830b09994ca7c681eb36a0039154a387901
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B -m development.preflight
python -B -m development.verify_integrated static
python -B -m development.verify_integrated plan
python -B -m development.verify_integrated synthetic
python -B -m unittest discover -s G9_VIO_E7 -p test_startup.py
python -B evidence/verify.py
```

The plan check compares 14 requests with the registered plan. The numerical suite uses temporary generated sensor and reference inputs. The evidence check reads the published tables and verifies the frozen source manifest. These checks use CPU and do not require EuRoC downloads.

## Replay the seven paired flights

The nine development and two historical confirmation sequences are listed with their archive, feature-cache and metadata SHA-256 values. Place each matching feature cache beside its tracked JSON sidecar at the location given by `local_cache_candidate`. Some studies also require the original images or a registered reference file. The source archive and release evidence contain code, sensor metadata and derived tables. The original recordings, large binary caches and optional OpenVINS build are supplied separately. [Input inventory](development/inventory.json) · [External sources](THIRD_PARTY.md)

```sh
python -B -m development.verify_inputs
mkdir -p runs
python -B -m development.integrated --mode run --study B --backend frozen --output runs/restart-seven-flights
```

The input check verifies the seven registered sidecars and cache files by SHA-256 before replay. To audit all eleven inventory flights and their original ZIPs after moving the data, run `python -B -m development.verify_inputs --all --archive-dir /path/to/EuRoC`. The nine development and two historical confirmation roles are recorded in the inventory.

Use a fresh output path for each batch. The runner writes the request ledger before dispatch and keeps incomplete, deferred and failed cases in the denominator. [Runner and scoring](development/README.md) · [Experiment design](development/INTEGRATED_V1.md) · [OpenVINS adapter](development/openvins_adapter/README.md)

## Technical report

[PDF, 6 pages](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)
