# FastSPM v0.1.0

Initial open-source release of **FastSPM** (`fast-spm-fmri`), a fast standalone Python implementation of **SPM 26.10.01** volumetric fMRI preprocessing, susceptibility distortion correction, automated offline quality control, resting-state analysis, and first-/second-level statistical modeling.

- **No MATLAB, Octave, or SciPy required** — runtime dependencies are strictly `numpy`, `numba`, and `nibabel`.
- **Batteries included** — SPM 26.10.01's 6-tissue `TPM.nii.gz` (29 MB, losslessly compressed) is bundled inside the package.
- **Strict IEEE-754 FP64** — no `fastmath` or `-ffast-math` enabled anywhere.
- **Modular architecture** — all Numba `@njit` kernels and optional native C bindings are isolated under `src/fast_spm_fmri/kernels/`.

## Highlights

- **Six-stage spatial preprocessing & Unified Segmentation**: Slice timing (`rfft`/`irfft`), two-pass degree-2 B-spline realignment with degree-4 reslicing, NMI T1-to-EPI coregistration, 6-tissue Unified Segmentation (FMG/CG solver & tetrahedral deformation inversion), MNI normalisation, and Gaussian smoothing.
- **Leading/trailing frame trimming**: `--drop-first` and `--drop-last` across `preprocess`, `preprocess-runs`, `bids`, and `fieldmap` (applied before slice timing, recorded in JSON summaries), paired with `--dropped-first` / `--onset-shift` in `glm` for task event alignment.
- **Multi-run & BIDS batch engine**: Shared T1 segmentation across runs, BIDS discovery (`sub-*/[ses-*/]`), JSON metadata inheritance, concurrency, resume, `--dry-run`, `--cleanup-intermediates`, and cohort `bids_qc_summary.tsv`.
- **FieldMap susceptibility distortion correction**: Siemens dual-echo `phasediff`/`magnitude` phase unwrapping, variance-weighted smoothing, VDM conversion, and degree-4 B-spline unwarping with Jacobian modulation.
- **Automated offline QC reports**: Self-contained HTML/SVG reports with SPM-convention motion curves, Power FD, DVARS, voxelwise tSNR, and EPI-to-T1 / BOLD-to-MNI contour overlays.
- **Denoising & filtering**: Friston-24 / 6P motion regression, WM/CSF aCompCor, SPM DCT high-pass filtering, and parallel FFT bandpass filtering.
- **First-level GLM**: Canonical HRF with optional derivatives, BIDS `events.tsv` parsing, single- and multi-session block-diagonal design matrices, AR(1) ReML pre-whitening, and T/F contrasts.
- **Functional connectivity & resting-state metrics**: ROI-to-ROI connectomes, seed-to-voxel maps, nonlinear MNI-to-native atlas warping via `iy_t1.nii`, ALFF/fALFF, separable parallel 27-neighbor ReHo, and blocked-BLAS Degree Centrality.
- **Second-level group statistics**: One-sample, two-sample, and paired t-tests with covariate support, BH-FDR, Bonferroni FWE, sign-flip permutation FWE, and 3D cluster peak tables with MNI atlas annotation.
- **Unified CLI (`fastspm`)**: 12 subcommands (`preprocess`, `preprocess-runs`, `bids`, `segment`, `normalise`, `fieldmap`, `qc`, `denoise`, `glm`, `fc`, `resting`, `stats`) plus compatibility alias `fast-spm-fmri` and `--version`.

## Performance & Numerical Agreement vs. SPM 26.10.01

Measured on Apple Silicon (10 threads, warmed JIT, strict IEEE-754 double precision, full NIfTI I/O included for end-to-end pipelines; peak RSS for 6-stage preprocessing: `1.84 GiB`).

| Workflow | Dataset & Scope | SPM 26.10.01 | FastSPM | Speedup | Agreement vs. Reference |
| --- | --- | ---: | ---: | ---: | --- |
| 6-Stage Spatial Pipeline | UCLA `ds000030` (n = 10 mean, 152 frames + 1 mm T1) | 178.51 s | **9.88 s** | **18.1×** | GM/WM Dice `0.9993 / 0.9994`, BOLD median `r = 0.9973`, rel. RMSE `0.27%` |
| First-Level GLM (AR(1) ReML) | OpenNeuro `ds000102` Flanker (146 frames, 225k voxels) | 18.18 s | **0.80 s** | **22.8×** | `spmT_0001 r = 0.9997`, median `\|ΔT\| = 0.016`, `ResMS r = 0.9994` |
| FieldMap SDC (Dual-Echo) | OpenNeuro `ds000117` (5-frame E2E / 208-frame apply) | 21.87 s | **0.24 s** / **0.27 s** | **92.7×** | Unwarped EPI `r = 0.9941` (SPM mask) / `0.9906` (auto); ΔB0 median `0.25 Hz` |

Full benchmark tables and methodology: [docs/benchmarks.md](https://github.com/ayakacxy/fastspm/blob/main/docs/benchmarks.md) · [docs/benchmarks.zh-CN.md](https://github.com/ayakacxy/fastspm/blob/main/docs/benchmarks.zh-CN.md).

## Installation

Requires Python 3.11 or newer.

### From GitHub Release wheel

```bash
python -m pip install fast_spm_fmri-0.1.0-py3-none-any.whl
fastspm --version
```

### From source

```bash
git clone https://github.com/ayakacxy/fastspm.git
cd fastspm
python -m pip install -e '.[test]'
python -m pytest -q
```

### Optional Native Acceleration (Apple Silicon)

On macOS `arm64` with Clang and OpenMP (`brew install libomp` or `conda install llvm-openmp`), optional C/NEON/Accelerate kernels can be built locally:

```bash
python tools/build_native.py
```

## Release Assets & Verification

- `fast_spm_fmri-0.1.0-py3-none-any.whl` — Pure Python wheel including bundled `TPM.nii.gz` and native kernel C sources
- `fast_spm_fmri-0.1.0.tar.gz` — Source distribution
- `SHA256SUMS.txt` — SHA-256 checksums

Verify downloaded artifacts:

```bash
shasum -a 256 -c SHA256SUMS.txt
```

## License

Licensed under **GPL-3.0-or-later**. See [LICENSE](https://github.com/ayakacxy/fastspm/blob/main/LICENSE) and [NOTICE.md](https://github.com/ayakacxy/fastspm/blob/main/NOTICE.md) for upstream SPM 26.10.01, template, and public dataset attributions.
