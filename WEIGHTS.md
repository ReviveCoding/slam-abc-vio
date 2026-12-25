# E8 stereo measurement uncertainty parameters

The E8 measurement-noise comparison used these coefficients and scales fitted on V1_01_easy. The parameters control the estimated uncertainty of a stereo observation. E7 remains the default initializer.

[scales.json](https://github.com/ReviveCoding/slam-abc-vio/releases/download/weights-covariance-e8/scales.json) · [models.json](https://github.com/ReviveCoding/slam-abc-vio/releases/download/weights-covariance-e8/models.json) · [SHA256SUMS](https://github.com/ReviveCoding/slam-abc-vio/releases/download/weights-covariance-e8/SHA256SUMS)

From the download directory, run `sha256sum --ignore-missing -c SHA256SUMS` on Linux to check the files you downloaded.

## Score stereo observations

Use Python 3.11 and an LF checkout on Linux or WSL. Download both JSON files into a directory named `weights`. The original files also ship under `G9_VIO_E8/`. The script checks both against the [frozen manifest](G9_VIO_E8/freeze.json).

```bash
python -m pip install -r requirements.txt
python infer_covariance.py --weights weights
printf '20,20,4\n4,40,8\n' > quality.csv
python infer_covariance.py --weights weights --csv quality.csv
python evidence/verify.py
```

Each row contains left texture, right texture and positive track age, in the order used by [the design matrix](covariance.py). Omit the header. Output contains four standard deviations in normalized image coordinates, ordered by left u and v, then right u and v. Square the values to obtain diagonal variances. For the first row each standard deviation is approximately 0.02897866.

## Verify the comparison

The no-input command checks [the original E8 scoring function](G9_VIO_E8/weights.py) against a scalar calculation on three synthetic rows. It uses the stored slope and intercept and bounds the standard deviations to [0.0175, 0.07]. The fit used 1,800 tracks. The scale calculation used 242,363 observations from the training flight.

The evidence checker verifies the frozen source identities and nine published result tables. The [flight replay](README.md#reproduce-the-checks) also requires the original sensor streams, track caches and scoring references. The E8 covariance control is a secondary comparison. It cannot reproduce the startup or recovery results by itself.
