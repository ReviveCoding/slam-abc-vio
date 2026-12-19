# Comparing OpenVINS and G9 on EuRoC

The adapter feeds raw stereo images and IMU samples to OpenVINS. In `trajectory` mode it records published states. In `seed` mode it passes the first published IMU orientation, position, velocity, biases, gravity and 21-dimensional covariance to the shared G9 back end. Both modes require the published state to match the last requested camera timestamp. A timestamp without a stereo pair available by the cutoff contributes only IMU samples.

The [pinned OpenVINS revision](https://github.com/rpng/open_vins/tree/69488123ed9362dd44b6f28e7f4680abbff1442b) uses dynamic initialization and fixed camera calibration with the official EuRoC configuration. The upstream initializer can also use the static path when it detects movement after rest. The build checks camera intrinsics, extrinsics, IMU noise and sampling frequency against the nine development flight sidecars.

## Build and check

Follow the [OpenVINS installation guide](https://docs.openvins.com/gs-installing.html) to build the shared library without ROS. Run the following commands from the G9 root with a new `OUTPUT` directory. The receipt records compiler arguments, runtime libraries and source and executable fingerprints.

```sh
G9_PY=python
EXT="$PWD/runs/integrated-remaining-v1/external"
OUTPUT="$EXT/reproduction-build"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$G9_PY" -B -m development.openvins_adapter.build --open-vins "$EXT/open_vins" \
    --library "$EXT/build/libov_msckf_lib.so" --prefix "$EXT/sysroot/usr" --output "$OUTPUT"
"$G9_PY" -B -m development.openvins_adapter.check "$OUTPUT" "$OUTPUT/technical-receipt.json"
```

The synthetic check projects the same 3D points through both camera calibrations. Two frames should yield no published state. With 86 frames and motion, both modes must agree on timestamp, orientation, position, velocity and initial covariance. The file-based timing includes process startup, input and output, and replay of accumulated measurements at each timestamp. Streaming latency needs a separate measurement.
