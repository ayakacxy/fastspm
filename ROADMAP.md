# Roadmap

This document summarizes the current capabilities of **FastSPM** (`fast-spm-fmri`) and planned extensions.

## Implemented Capabilities

| Area | Scope | Validation Summary |
| --- | --- | --- |
| **Six-stage spatial preprocessing** | Slice timing, optional `--drop-first` / `--drop-last` trimming, two-pass realignment & reslicing, NMI T1-to-EPI coregistration, 6-tissue Unified Segmentation (FMG/CG + tetrahedral inversion), MNI normalisation, Gaussian smoothing | UCLA `ds000030` (n = 10) vs. SPM 26.10.01: 9.88 s mean runtime (**18.1×**), GM/WM Dice 0.9993 / 0.9994, BOLD median `r = 0.9973` |
| **Bundled template & BIDS batch engine** | Lossless bundled `TPM.nii.gz`, multi-run shared T1 segmentation, BIDS discovery (`sub-*/[ses-*/]`), JSON inheritance, multiprocessing, resume, `--dry-run`, intermediate cleanup | Verified on BIDS datasets including `ds000030` and unit test fixtures |
| **Automated offline QC** | 6-parameter motion curves, Power FD, Friston-24, DVARS, voxelwise tSNR, EPI-to-T1 and BOLD-to-MNI contour overlays, cohort `bids_qc_summary.tsv` | Validated on a single resting-state run (`0.69 s` per run) |
| **Susceptibility distortion correction** | Dual-echo `phasediff`/`magnitude` 3D reliability phase unwrapping, automatic brain masking, weighted smoothing, VDM conversion, degree-4 B-spline unwarping with Jacobian modulation | OpenNeuro `ds000117` vs. SPM 26.10.01: **92.7×** speedup, unwarped EPI `r = 0.9941` |
| **Denoising & temporal filtering** | Friston-24 / 6P motion regression, WM/CSF aCompCor, optional global signal and FD scrubbing, SPM DCT high-pass, parallel FFT bandpass | Orthogonal signal-recovery and basis-accuracy unit tests |
| **Functional connectivity & resting-state metrics** | ROI-to-ROI connectome with offline heatmap, seed-to-voxel maps, nonlinear `iy_t1.nii` atlas warping, ALFF/fALFF, separable 27-neighbor ReHo, blocked-BLAS Degree Centrality | Pearson `r` error `3.47e-16`; Kendall's W error `1.03e-10`; ReHo `0.86 s` on 254k voxels |
| **First-level GLM** | Canonical HRF (+ time/dispersion derivatives), BIDS `events.tsv`, single- and multi-session block-diagonal design, AR(1) ReML pre-whitening, T/F contrasts | OpenNeuro `ds000102` Flanker vs. SPM 26.10.01: 0.80 s (**22.8×**), `spmT r = 0.9997`, median `\|ΔT\| = 0.016` |
| **Second-level group statistics** | One-sample, two-sample, and paired t-tests, `participants.tsv` covariates, BH-FDR, Bonferroni FWE, sign-flip permutation FWE, 3D cluster peak tables with atlas labels | Student-t SF accuracy `1.90e-13`; 10-subject DMN + 500 permutations in `1.22 s` |

## Planned Extensions

- [ ] **Native desktop GUI**: provide a lightweight, ready-to-use native desktop application (e.g., PySide6 / Qt as an optional extra, without a web/Electron frontend stack) covering BIDS/NIfTI drag-and-drop, workflow configuration, live progress and logs, interactive orthogonal slice & QC/statistics viewers, and reproducible CLI/JSON export.
- [ ] **Joint motion and distortion estimation (Realign & Unwarp)**: estimate motion-dependent susceptibility field derivatives alongside rigid realignment.
- [ ] **Multi-channel segmentation and multi-echo BOLD**: support `T1w + T2w / FLAIR` Unified Segmentation and optimal-combination multi-echo EPI weighting.
- [ ] **Task GLM extensions**: parametric modulation and psychophysiological interaction (PPI / gPPI).
- [ ] **Group and longitudinal registration**: DARTEL / Geodesic Shooting template estimation and longitudinal registration workflows.
- [ ] **Linux x86_64 native kernels**: optional AVX2 / OpenMP builds for HPC clusters alongside the portable NumPy/Numba backend.
- [ ] **Cross-platform performance baselines**: publish runtime benchmarks for the portable NumPy/Numba backend on Linux x86_64 and Windows alongside the Apple Silicon native results.
- [ ] **Resting-state cross-validation**: compare denoising, ALFF/fALFF, ReHo, Degree Centrality, and functional connectivity outputs against DPABI, CONN, and nilearn on public datasets.
- [ ] **Publicly reproducible benchmarks**: provide scripts that download the OpenNeuro inputs and regenerate the comparison tables, plus a compact set of SPM reference outputs.
- [ ] **Coregistration robustness**: add optional multi-start initialization for NMI coregistration on subjects with flat cost landscapes.
- [ ] **Stable kernel interface**: expose a small public API for `fast_spm_fmri.kernels` so high-level modules no longer depend on private kernel symbols.
- [ ] **Configurable threading backend**: make the Numba threading layer selection explicit and configurable instead of setting it at import time.
