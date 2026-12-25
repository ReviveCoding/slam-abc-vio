# When additional stereo links change inertial initialization

Technical report · slam-abc-vio

A pose estimate can improve locally and still arrive too late to affect startup. The EuRoC MAV study follows stereo correspondences from recovery through acceptance of a visual-inertial state, with the MSCKF backend held fixed.

## Opportunity and timing

E7 can initialize from stationarity or from stereo motion and inertial integration. A failed metric link before initialization can trigger a perspective-n-point estimate from past stereo depths and current left-camera bearings. Fresh visual support is required before accepting that estimate. Reference poses enter offline scoring only.

Measure time on the camera clock. Let $B$ include periods without output and periods with output below the quality threshold. Let $U$ count published time with insufficient reference support to judge quality. Reporting both $B$ and $B+U$ makes missing scoring support visible.

## Where the effect disappears

Seven paired 20–60 second flight windows yielded identical initialization states and trajectories. E7 initialized before the recovery path made a pre-initialization attempt. Each arm averaged 2.321 seconds of $B$ and 3.321 seconds of $B+U$. This comparison provided no opportunity for recovery to change the outcome.

A wider nine-flight survey found five eligible windows among 20 complete windows. The policy attempted 93 of 102 eligible failures, recovered 52 links and supplied the accepted initialization in four windows.

| Geometry comparison | Count |
| --- | ---: |
| Matched frame pairs | 1,900 |
| Original successful links preserved | 1,665 |
| Additional links | 18 |
| Additional links before initialization | 6 |
| Entered a proposed fit | 1 |
| Supported an accepted initialization | 0 |

## Reproduction

Run `python3 evidence/verify.py` to check the nine tables, source identities and windows. Keep reused runs out of independent sample counts. The opportunity survey and the geometry comparison answer different questions. The extra links did not establish earlier accepted initialization, so E7 remains the default.

## Source record

- [Project documentation at f34fbffd0](https://github.com/ReviveCoding/slam-abc-vio/blob/f34fbffd0870dfcedc27096a5633eb7c1b8a7d24/README.md)
- [evidence/README.md](https://github.com/ReviveCoding/slam-abc-vio/blob/f34fbffd0870dfcedc27096a5633eb7c1b8a7d24/evidence/README.md)
- [evidence/restart-seven-flights.csv](https://github.com/ReviveCoding/slam-abc-vio/blob/f34fbffd0870dfcedc27096a5633eb7c1b8a7d24/evidence/restart-seven-flights.csv)
- [evidence/survey-by-flight.csv](https://github.com/ReviveCoding/slam-abc-vio/blob/f34fbffd0870dfcedc27096a5633eb7c1b8a7d24/evidence/survey-by-flight.csv)
- [evidence/expansion-isolation.csv](https://github.com/ReviveCoding/slam-abc-vio/blob/f34fbffd0870dfcedc27096a5633eb7c1b8a7d24/evidence/expansion-isolation.csv)
- [evidence/verify.py](https://github.com/ReviveCoding/slam-abc-vio/blob/f34fbffd0870dfcedc27096a5633eb7c1b8a7d24/evidence/verify.py)
