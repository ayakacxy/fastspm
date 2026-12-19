# Changelog

All notable changes to **FastSPM** (`fast-spm-fmri`) are documented in this file.

## [0.1.0] - 2026-12-19

Initial open-source release.

### Added

- **Six-stage SPM 26.10.01 spatial preprocessing**: Slice timing (`rfft`/`irfft`), two-pass degree-2 B-spline realignment with degree-4 reslicing, NMI T1-to-EPI coregistration, 6-tissue Unified Segmentation (FMG/CG solver and tetrahedral deformation inversion), MNI normalisation, and Gaussian smoothing.
- **Leading/trailing frame trimming & GLM onset shifting**: `--drop-first` / `--drop-last` support across `preprocess`, `preprocess-runs`, `bids`, and `fieldmap` (trimmed prior to slice timing and recorded in JSON summaries), plus `--dropped-first` / `--onset-shift` in `glm` (`run_glm` / `run_glm_multisession`) to keep task event timelines aligned.
- **Bundled template**: Losslessly compressed SPM 26.10.01 6-tissue `TPM.nii.gz` shipped inside the package, enabling immediate execution without separate template downloads (`--tpm` and `FAST_SPM_TPM` supported for custom templates).
- **Multi-run and BIDS batch engine**: Shared T1 coregistration and segmentation across runs, BIDS discovery (`sub-*/[ses-*/]`), JSON metadata inheritance, multi-process concurrency, automatic resume, `--dry-run`, `--cleanup-intermediates`, and cohort `bids_qc_summary.tsv`.
- **Susceptibility distortion correction (FieldMap)**: Siemens dual-echo `phasediff`/`magnitude` phase unwrapping, variance-weighted fieldmap smoothing, VDM generation, and degree-4 B-spline unwarping with Jacobian intensity modulation.
- **Automated offline QC reports**: Standalone HTML/SVG reports with SPM-convention translation/rotation curves, Power FD, DVARS, voxelwise tSNR, and EPI-to-T1 / BOLD-to-MNI contour overlays.
- **Denoising and filtering**: Friston-24 / 6P motion regression, WM/CSF aCompCor, SPM DCT high-pass filtering, and parallel FFT bandpass filtering.
- **First-level GLM**: Canonical HRF with optional time and dispersion derivatives, BIDS `events.tsv` parsing, single- and multi-session block-diagonal design matrices, AR(1) ReML pre-whitening, and T/F contrasts.
- **Functional connectivity and resting-state metrics**: ROI-to-ROI connectomes, seed-to-voxel maps, nonlinear MNI-to-native atlas warping via `iy_t1.nii`, ALFF/fALFF, separable parallel 27-neighbor ReHo, and blocked-BLAS Degree Centrality.
- **Second-level group statistics**: One-sample, two-sample, and paired t-tests with covariate support (`participants.tsv`), Benjamini-Hochberg FDR, Bonferroni FWE, sign-flip permutation FWE, and 3D cluster peak tables with atlas region annotation.
- **CLI & Packaging**: Unified `fastspm` command (with `fast-spm-fmri` alias) covering 12 subcommands, `--version` flag, and a single `tools/build_native.py` builder for optional Apple Silicon C/NEON/OpenMP acceleration.
- **Modular architecture**: All Numba `@njit` compute kernels consolidated under `src/fast_spm_fmri/kernels/`, separated cleanly from high-level neuroimaging modules.

[0.1.0]: https://github.com/ayakacxy/fastspm/releases/tag/v0.1.0
