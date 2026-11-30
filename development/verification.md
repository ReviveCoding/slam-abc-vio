# Regression cases

The numerical suite builds sensor tracks, labels and reference poses in a temporary directory. It exercises request registration, the worker process, filter publication, trajectory scoring and the conditions for accepting a candidate.

| Case | Check |
| --- | --- |
| Camera gaps at the edges of a requested window | The clock stays fixed at the requested origin and end. The suite accounts separately for continuous observation, leading and trailing gaps, and recording shortfall. |
| Calibration with insufficient labels | The two model heads persist viable fits for a fresh process and return insufficient evidence for empty or single-class samples. |
| Candidate selection and confirmation | Development, cross-validation and confirmation use the thresholds registered with the selected policy. A missing or changed calibration defers the request before a confirmation marker is consumed. |
| Joint pass probability | Seeded simulations invoke the full decision rule, including B+U and accuracy evidence. Historical records with only a B difference cannot establish a joint pass probability. |
| Repeated stationary synthetic scene | The frozen backend issued 19 frames before a singularity at index 39. The audit backend issued 28 and finished on the same 48-frame input. The failed case stays in the original denominator. |

The frozen E8 implementation has its own SHA-256 [manifest](../G9_VIO_E8/freeze.json). The E7 [inventory](../G9_VIO_E7/manifest.json) includes hashes for three separately stored binary fixtures. The E7 publication README has an updated documentation hash. The original readme hash was `bc72c65d93734c8f33c3ee42ca9fab32344d27f0b0e0df11fe863f79488ef6bc`.

The original B experiment plan fingerprint was `a9ac95d8f62666f4f53e78d18f5419d4a10a206f53ba43e48cd39eb19964ea9b`. The published plan uses repository-relative paths for its cache and upstream fields. Its fingerprint is `6bce468d2458969493e56ea6b40564559a8e796f890a67352a374a8c21663521`. Input hashes, windows, seeds, policy settings, order and denominator are preserved.
