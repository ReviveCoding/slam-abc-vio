# External sources

| Resource | Use and version |
| --- | --- |
| EuRoC MAV dataset, ETH Zürich | Synchronized stereo and inertial recordings and reference trajectories. See the per-flight archive and feature-cache identities in the [input inventory](development/inventory.json). [Dataset and publication](https://projects.asl.ethz.ch/datasets/euroc-mav/) |
| Stereo MSCKF, uoip | The numerical backend is fetched separately at commit `f8412830b09994ca7c681eb36a0039154a387901`. The loader verifies the Git blobs it imports. [Pinned source](https://github.com/uoip/stereo_msckf/tree/f8412830b09994ca7c681eb36a0039154a387901) |
| OpenVINS, Robot Perception and Navigation Group | The optional adapter uses the external library at `69488123ed9362dd44b6f28e7f4680abbff1442b`. [Pinned source](https://github.com/rpng/open_vins/tree/69488123ed9362dd44b6f28e7f4680abbff1442b) |
| TUM VI benchmark, Technical University of Munich | Optional development input for the fisheye camera adapter. The EuRoC comparisons use their own flight splits. [Dataset and publication](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset) |

Third-party software, optional native builds and original flight archives are obtained from their providers. The Python dependencies and versions for the numerical checks are in [requirements.txt](requirements.txt). The optional HTTP archive downloader in `fetch_v2.py` also uses the Requests package.
