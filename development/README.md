# Development runner and scoring

The development launcher records each requested run, verifies its inputs, and keeps failed or deferred cases in the denominator.
E7 is the scientific baseline. A request defaults to the frozen numerical path.
Set `"filter_variant": "audit"` on an individual case to exercise the revised filter.

Run commands from the repository root. Use Python 3.11 and the packages listed in [the setup instructions](../README.md#reproduce-the-checks).

```sh
python3 -B -m development.verify_integrated synthetic
python3 -B -m development.preflight
```

## Development execution

Write a request JSON outside frozen evidence, using absolute input paths.

```json
{
  "cases": [
    {
      "id": "MH_01_easy_E7",
      "role": "development",
      "cache": "/absolute/cache/MH_01_easy.npz",
      "upstream": "/absolute/stereo_msckf",
      "arm": "E7",
      "start": 0,
      "duration": 12,
      "timeout_s": 60
    }
  ]
}
```

```sh
python3 -B -m development.launch run /absolute/request.json /absolute/new-batch
python3 -B -m development.launch summary /absolute/new-batch
python3 -B -m development.launch score /absolute/new-batch
```

The output parent must exist. Use a new development destination outside frozen
or sealed evidence, data, model, release and third-party stores. Every existing
batch destination, including an empty directory or dangling symlink, is rejected.
Each case runs independently and publishes its own trajectory.
A request lists each flight/arm explicitly; optional `schedule_from` is an absolute
path to a frozen schedule log for a fixed-schedule arm. Optional `packets` captures
packets, or `probe` captures candidate frozen updates, as in E8; they are mutually
exclusive. Input paths are absolute; start/duration retain the frozen runner's
seconds semantics. `timeout_s` is optional and does not change the requested horizon.

The parent exclusively reserves the batch directory and publishes `requested.json`
before starting any worker. This is the write-once requested-case ledger. Each case
runs in a fresh process with the requested filter variant, seed and camera interval.
The worker verifies the E8 freeze, cache checksum and the five upstream blob pins;
it rejects foreign cached module origins instead of replacing modules. The adapter
can also be called with E7's `replay.PIN`, but does not patch the frozen E7 launcher.
The worker verifies the sequence against `decision.json` and both the sidecar
and cache hashes against `inventory.json`. Fixed schedules require a completed
source run and its sibling `trajectory.npz` on the same cache and camera grid.

Each worker writes into its own retained `.staging` directory. The parent exposes
all artifacts through one atomic, exclusive directory symlink at `cases/<id>`
after trajectory and log publication finish. A terminal status is written once
using hard-link creation. Directory symlinks and hard links must be supported by
the output filesystem; unsupported platforms fail closed. Symlink backing stores
must remain in place. This protects cooperating launches from collisions, not
against another program deliberately editing the reserved directory. Atomic
visibility is provided, not a power-loss durability guarantee.

All artifacts (including packet ZIPs, probe records, stdout/stderr and metadata)
are inside the reserved batch. No alias or score file can replace an old result.
Failure and partial artifacts are retained in staging. A hard replay failure keeps
the frozen full-horizon trajectory and structured failure log and produces exit 1.
A legitimate no-initialization/no-publication result is `deferred`, also retained
in the denominator, and does not alone fail the process. Worker errors and timeouts
are failures; interruption before a terminal record leaves the case `incomplete`.
An input rejected by the worker is recorded as `rejected`. A worker terminated by
a signal is recorded as `aborted`. Unstarted cases remain in the ledger.
`summary` checks the completion marker and declared artifacts. `score` reads
the same ledger and prints camera-clock service times, fixed anchors and RPE
from the frozen per-case scoring function. An unscored case retains its run status,
and a complete case with invalid evidence gets `score_status=invalid`. Both commands
return nonzero on a hard failure, timeout, rejection, abort or incomplete case.
The scoring command also returns nonzero on invalid evidence. It does not make
the paired whole-flight adoption decision.

The audit filter copies observability reference positions and velocities before
measurement correction. A camera between IMU samples uses the last real sample
up to the camera timestamp. The maximum supported gap is 20.1 ms. A gap defers
initialization or records a post-initialization failure. Held endpoint values
are excluded from the stationary detector's sample count. The initializer uses
complete stereo observations for triangulation and preserves valid left bearings
for PnP. A singular depth denominator or invalid final point rejects that track.

Both variants validate the native observation variance and record the gate
quantile, threshold, supplied degrees of freedom, projected dimension and counts
per lost/prune phase. In `trajectory.npz`, `cov_pv_at_publish` corresponds to the
published pose. The historical `cov_pv` field is sampled after the callback,
including its reset. These are position and velocity marginal blocks.

`requested.json` records code HEAD/branch, development source hashes, the frozen
manifest/model hashes, environment availability, output path and each requested
input. `input.json` records verified cache identity, arm parameters, seed and
slicing. Hardware metadata includes OS/architecture; CPU model/RAM remain explicitly
unmeasured and must be recorded before a benchmark. No GPU is used. The launcher
is single-threaded; the origin adapter is not intended for concurrent imports.

## Inventory and validation record

[inventory.json](inventory.json) indexes nine development and two historical
confirmation sidecars, preserving the roles in `G9_VIO_E8/decision.json`. It also
links the E7 fixture manifest, upstream pin, covariance model/scales and historical
platform checks. V1_01_easy was used for model fitting. Twenty-second restarts are
within-flight development diagnostics, not independent confirmation flights.
Metadata SHA-256 values were checked against local JSON bytes. Cache/archive hashes
are copied from those sidecars; the corresponding binary bytes were not verified.

## Conditional PnP restart pilot

From the repository root, use the numerical environment described in
[the setup instructions](../README.md#reproduce-the-checks) and a new output directory with an existing parent:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m development.restart_pilot runs/my-pilot
```

The request contains five conditions on two 40-second development restarts
(V2_03 and V1_03, starting at 20 seconds) and the first 40 seconds of V2_01.
All use the frozen numerical backend and native gate and weights.
For experimental conditions, E7 always gets the first opportunity to release.
Only an explicitly requested restart activates the parallel initialization logic.
It requires IMU coverage and more than two pixels of median displacement across
at least eight matched finite left bearings before trying PnP.
The `depth` condition allows insufficient shared stereo depths.
`depth_consensus` also allows stereo reprojection consensus failures.
`depth_consensus_gyro` additionally rejects relative rotation more than four
degrees from zero-bias body-frame gyro integration. A metric chain that actually
uses PnP must pass the existing disjoint validation before releasing a seed.

`scores.json` reports all requested cases, single-case metrics, camera gaps,
and paired RPE on continuous common reference and camera intervals.
Within one invocation, exact same-frame seed inputs on the same cache, slice
and backend can share a trajectory. Each condition still performs its own causal
startup and records its events and the trajectory owner. Process timing is
excluded from shared trajectories. This pilot does not use the historical
confirmation flights.

For separate fixed-schedule development experiments, the default source arm is
`measured_auto`. Declare `schedule_arm` on the case when deliberately testing
an alternative provider.

## Integrated design v1.0

By default, `python -B -m development.integrated` plans the metadata for 14 development requests. See the [integrated experiment guide](INTEGRATED_V1.md) for stage settings, synthetic checks and research commands.
