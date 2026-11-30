# Flight results

Each row is an existing measured comparison or an aggregate of measured links. The seven-flight table and eight geometry tables are byte copies of the archived CSV exports. Empty fields denote missing support. The checksums cover all nine tables. [SHA-256 checksums](SHA256SUMS)

The earlier restart pilot was also audited against its archived request, score and verification ledgers. It contained 15 requests on three flights, with five distinct trajectory owners. The receipt records their identifiers and the SHA-256 of each original ledger. [Historical pilot audit](pilot-summary.json)

## Restart service

Seven development flights were evaluated twice on the same 20–60 s camera-clock window. The fixed recovery policy gave E7 priority on every frame. It never attempted PnP before initialization in these windows. All 14 cases completed and scored, with identical initial states and trajectories within each pair. The flight-weighted means for each arm were B = 2.321 s, U = 1.000 s and B+U = 3.321 s. [Paired flight results and shared RPE](restart-seven-flights.csv)

B sums time without output and time with published output below the quality threshold. U counts published time with insufficient reference support to score quality. The study reports gaps on the camera clock separately. First sustained quality requires one second of qualifying relative motion estimates. Individual 1, 5, 10 and 20 s relative pose errors (RPE) use common valid pairs for both arms. Each pair count is part of its result.

## Geometry ablation

The broader survey registered 40 s windows starting at 20 + 40k s. Across nine flights it found 20 fully covered windows and recorded nine shorter tails separately. Five complete windows had an eligible stereo failure before initialization. Across those windows the fixed policy attempted PnP on 93 of 102 eligible failures, recovered 52 links, and supplied the accepted initialization in four windows. Later diagnostic links are tabulated separately from operational recovery. [Survey by flight](survey-by-flight.csv)

The factorial comparison used nine first windows plus three additional eligible windows. It compared correspondence expansion on or off with native or depth-weighted pose refinement. Its 72 scored window/condition rows include 14 reused results from the first comparison and 58 new cases. One new E7 case on V2_03 at 60 s deferred without an initialization and remains in the table. Expansion alone produced identical initial states, published states and covariance in all 24 comparisons holding refinement fixed. [Window outcomes](window-outcomes.csv) · [Expansion isolation](expansion-isolation.csv) · [Factor interactions](factor-interactions.csv)

Against both factors off, their combination retained all 1,665 baseline links and added 18 over 1,900 matched frame pairs. Six additions preceded initialization, one entered a proposed fit, and zero supported the accepted initialization. Sixteen new links had a reference. On V2_03 at 60 s, neither fixed recovery nor the combined candidate achieved sustained quality. Over 50 shared 10 s pairs, the position RMSE increased from 55.45 to 108.27 m and the rotation RMSE from 27.19° to 44.92°. The combined change was deferred. CPU measurements are single runs per condition and window. [Link counts](pair-comparisons.csv) · [Errors of added links](new-links.csv) · [Nanosecond frame pairs](focus-exact-ns.csv) · [Paired trajectory errors](paired-trajectory.csv)

Nine development flights supplied this research comparison. Multiple windows of the same flight share its identity. The two historical E8 confirmation sequences retain their original roles. No new independent confirmation is claimed for the geometry changes. [Research split and historical criteria](../G9_VIO_E8/decision.json)
