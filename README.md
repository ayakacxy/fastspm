<div align="center">

# FastSPM

A fast, standalone Python implementation of SPM 26.10.01 volumetric fMRI analysis.

[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Speedup: 18x–93x vs. SPM](https://img.shields.io/badge/Speedup-18%C3%97%E2%80%9393%C3%97%20vs.%20SPM-dc6236.svg)](docs/benchmarks.md)
[![Precision: IEEE-754 FP64](https://img.shields.io/badge/Precision-IEEE--754%20FP64-0099ad.svg)](docs/benchmarks.md)

[English](README.md) · [简体中文](README.zh-CN.md) · [Benchmarks](docs/benchmarks.md) · [Roadmap](ROADMAP.md) · [Notices](NOTICE.md)

</div>

**FastSPM** (`fast-spm-fmri`) brings the [SPM 26.10.01](https://github.com/spm/spm/releases/tag/26.10.01) volumetric fMRI workflow to Python with **no MATLAB, Octave, or SciPy required**. Runtime dependencies are limited to `numpy`, `numba`, and `nibabel`, and SPM's 6-tissue `TPM.nii.gz` template is bundled inside the package so you can start processing immediately after installation.

Whether you are preprocessing a single scan on a laptop or running a multi-session BIDS cohort, FastSPM matches SPM's numerical results closely while running **18× to 93× faster**.

```mermaid
flowchart LR
    Raw["Raw BIDS / NIfTI"] --> SDC["FieldMap SDC"]
    Raw --> Pre["6-Stage Preprocessing\nSlice Timing · Realign · Coreg\nSegment · Normalise · Smooth"]
    SDC --> Pre
    Pre --> QC["Offline QC Report\nMotion · FD · DVARS · tSNR\nRegistration Overlays"]
    Pre --> Den["Denoising\nFriston-24 · aCompCor\nDCT · Bandpass"]
    Pre --> GLM["First-Level GLM\nHRF · AR(1) ReML"]
    Den --> Rest["Resting-State & FC\nConnectome · Seed-to-Voxel\nALFF · fALFF · ReHo · DC"]
    GLM --> Stats["Group Statistics\nt-tests · FDR · Perm FWE\nCluster Peak Table"]
    Rest --> Stats
```

## Performance & Numerical Agreement

All comparisons below were measured directly against official **SPM 26.10.01** (`MATLAB Runtime R2026a`) on Apple Silicon (10 threads, warmed JIT, strict IEEE-754 double precision, full NIfTI I/O included for end-to-end pipelines). Peak memory usage for the 6-stage spatial pipeline is **1.84 GiB**.

![FastSPM performance and numerical agreement vs SPM 26.10.01](docs/assets/benchmark_overview.png)

| Workflow | Dataset & Scope | SPM 26.10.01 | FastSPM | Speedup | Agreement vs. Reference |
| --- | --- | ---: | ---: | ---: | --- |
| **6-Stage Spatial Pipeline** | UCLA `ds000030` (n = 10 mean, 152 frames + 1 mm T1) | 178.51 s | **9.88 s** | **18.1×** | GM/WM Dice `0.9993 / 0.9994`, BOLD median `r = 0.9973`, rel. RMSE `0.27%` |
| **First-Level GLM (AR(1) ReML)** | OpenNeuro `ds000102` Flanker (146 frames, 225k voxels) | 18.18 s | **0.80 s** | **22.8×** | `spmT_0001 r = 0.9997`, median `\|ΔT\| = 0.016`, `ResMS r = 0.9994` |
| **FieldMap SDC (Dual-Echo)** | OpenNeuro `ds000117` (5-frame E2E / 208-frame apply) | 21.87 s | **0.24 s** / **0.27 s** | **92.7×** | Unwarped EPI `r = 0.9941` (SPM mask) / `0.9906` (auto); ΔB0 median `0.25 Hz` |
| **Automated Offline QC** | UCLA `ds000030` single run (152 frames + EPI-T1 & MNI overlays) | — | **0.69 s** | — | Power FD & SPM `rp_*.txt` convention |
| **Denoising & Bandpass** | Native `rbold` / MNI `swrbold` (Friston-24 + aCompCor + DCT + FFT) | — | **0.53 s** / **2.71 s** | — | Orthogonal QR projection & `spm_dctmtx` |
| **Functional Connectivity** | AAL3 166×166 + PCC seed / `iy_t1.nii` atlas warp | — | **1.06 s** / **0.09 s** | — | Pearson `r` max diff `3.47e-16` vs. `np.corrcoef` |
| **Resting-State Local Metrics** | MNI `swrbold` (254k voxels, 27-neighbor ReHo) | — | **0.86 s** | — | Kendall's W diff `1.03e-10` vs. exact rank formula |
| **Second-Level Group Stats** | UCLA 10-subject DMN (255k voxels, FDR + 500 perm FWE) | — | **1.22 s** | — | Student-t SF `1.90e-13`, `t→Z` `7.36e-09` |

Full per-subject tables and methodology are available in the [benchmark report](docs/benchmarks.md).

## Feature Walkthrough

### 1. Six-Stage Spatial Preprocessing & Segmentation

Runs slice timing (`rfft`/`irfft`), two-pass rigid realignment with degree-4 reslicing, normalized mutual information T1-to-EPI coregistration, 6-tissue Unified Segmentation (FMG/CG solver and tetrahedral deformation inversion), MNI normalisation, and Gaussian smoothing. Multiple BOLD runs can share a single T1 coregistration and segmentation.

![Six-stage spatial preprocessing and segmentation](docs/assets/preprocessing_pipeline.png)

```bash
fastspm preprocess T1w.nii.gz bold.nii.gz out_sub01 --metadata bold.json --drop-first 5
```

### 2. Susceptibility Distortion Correction (FieldMap)

Supports Siemens dual-echo `phasediff` + `magnitude` pairs as well as precomputed VDM maps. Includes 3D reliability-guided phase unwrapping, automatic brain masking, magnitude-weighted smoothing, VDM conversion, and degree-4 B-spline unwarping with Jacobian intensity modulation.

![FieldMap susceptibility distortion correction](docs/assets/fieldmap_sdc.png)

```bash
fastspm fieldmap bold.nii.gz sdc_out \
  --phasediff phasediff.nii.gz --magnitude magnitude1.nii.gz \
  --delta-te 0.00246 --total-readout-time 0.03213 --pe-dir j-
```

### 3. Automated Offline QC Reports

Generates self-contained HTML/SVG reports with no external plotting dependencies: SPM-convention translation and rotation curves, Power FD, DVARS, voxelwise tSNR, and orthogonal contour overlays for EPI-to-T1 coregistration and BOLD-to-MNI normalisation.

![Automated offline QC report preview](docs/assets/qc_report_preview.png)

```bash
fastspm qc out_sub01
```

### 4. First-Level Task GLM (AR(1) ReML)

Builds SPM canonical HRF design matrices (with optional time and dispersion derivatives) from BIDS `events.tsv` files, applies DCT high-pass filtering and block-level AR(1) ReML pre-whitening, and computes single- or multi-session T and F contrasts.

![First-level AR(1) ReML GLM on ds000102 Flanker](docs/assets/first_level_glm.png)

```bash
fastspm glm out_sub01/swrbold.nii events.tsv glm_out --motion out_sub01/rp_bold.txt
```

### 5. Resting-State Metrics, Connectivity & Group Statistics

Provides Friston-24 / aCompCor denoising, ROI-to-ROI connectomes (with offline HTML heatmaps), seed-to-voxel maps, nonlinear MNI-to-native atlas warping via `iy_t1.nii`, ALFF/fALFF, parallel 27-neighbor ReHo, and blocked-BLAS Degree Centrality. Second-level group models support one-sample, two-sample, and paired t-tests with covariates, BH-FDR, Bonferroni FWE, sign-flip permutation FWE, and 3D cluster peak tables annotated from any MNI integer-label atlas.

![Resting-state connectivity, local metrics, and group DMN statistics](docs/assets/resting_connectivity_group.png)

```bash
fastspm fc out_sub01/dswrbold.nii fc_out --atlas AAL3v1.nii --seed 0 -52 26 --radius 6
fastspm resting out_sub01/dswrbold.nii resting_out --tr 2.0 --dc
fastspm stats group_dmn --design one-sample --maps sub*/fc/seed_fc_z.nii \
  --atlas AAL3v1.nii --permutations 500
```

## Installation

Requires Python 3.11 or newer:

```bash
git clone https://github.com/ayakacxy/fastspm.git
cd fastspm
python -m pip install -e '.[test]'
python -m pytest -q
```

- **Bundled template**: SPM 26.10.01's 6-tissue `TPM.nii.gz` (29 MB, losslessly compressed) is included inside the package and used automatically whenever `--tpm` is omitted. Set `--tpm /path/to/TPM.nii` or export `FAST_SPM_TPM` to override it.
- **Minimal dependencies**: Only `numpy`, `numba`, and `nibabel` are required at runtime. Optional MNI atlases (e.g., AAL3 or Neuromorphometrics) can be passed via `--atlas` for connectomics and cluster labeling.
- **Local verification**: All unit and regression tests use synthetic data and run locally via `python -m pytest -q` without external datasets or cloud services.

## CLI Reference

FastSPM installs the `fastspm` command (with `fast-spm-fmri` as a compatibility alias) providing **12 subcommands**:

| Subcommand | Purpose | Example |
| --- | --- | --- |
| `preprocess` | Single-run 6-stage spatial pipeline (supports `--drop-first` / `--drop-last`) | `fastspm preprocess T1w.nii.gz bold.nii.gz out_sub01 --metadata bold.json --drop-first 5` |
| `preprocess-runs` | Multi-run subject pipeline (shared T1 segmentation, `--drop-first` / `--drop-last`) | `fastspm preprocess-runs T1w.nii.gz out_sub01 --bold r1.nii.gz r2.nii.gz` |
| `bids` | BIDS batch engine with concurrency, resume, `--dry-run`, cleanup, frame trimming | `fastspm bids bids_root derivatives/fastspm --workers 2 --tasks rest --drop-first 5` |
| `segment` | Standalone 6-tissue Unified Segmentation | `fastspm segment T1w.nii.gz seg_out` |
| `normalise` | Apply `y_*.nii` forward deformation (and optional smoothing) | `fastspm normalise rbold.nii seg_out/y_t1.nii swrbold.nii --fwhm 8 8 8` |
| `fieldmap` | Dual-echo FieldMap or VDM susceptibility unwarping (`--drop-first` / `--drop-last`) | `fastspm fieldmap bold.nii.gz sdc_out --vdm vdm.nii` |
| `qc` | Motion metrics, DVARS, tSNR, and offline HTML/SVG report | `fastspm qc out_sub01` |
| `denoise` | Motion/aCompCor regression, DCT high-pass, FFT bandpass | `fastspm denoise out_sub01 --bandpass 0.01 0.08 --acompcor 5` |
| `glm` | Single- or multi-session AR(1) ReML first-level GLM (`--dropped-first` / `--onset-shift`) | `fastspm glm out_sub01/swrbold.nii events.tsv glm_out --motion out_sub01/rp_bold.txt` |
| `fc` | ROI-to-ROI connectome, seed-to-voxel, `iy_t1.nii` atlas warp | `fastspm fc dbold.nii fc_out --atlas AAL3.nii --seed 0 -52 26` |
| `resting` | ALFF, fALFF, 7/19/27-neighbor ReHo, and optional DC | `fastspm resting unbp.nii resting_out --tr 2.0 --dc` |
| `stats` | Second-level t-tests, FDR/FWE, permutation FWE, peak tables | `fastspm stats group_out --design one-sample --maps sub*/z.nii --permutations 500` |

Run `fastspm <subcommand> --help` for full options, or `fastspm --version` to check the installed version.

## Python API

```python
from fast_spm_fmri.bids import run_bids
from fast_spm_fmri.connectivity import run_fc
from fast_spm_fmri.denoise import denoise_run
from fast_spm_fmri.fieldmap import run_fieldmap
from fast_spm_fmri.glm import run_glm, run_glm_multisession
from fast_spm_fmri.pipeline import preprocess, preprocess_runs
from fast_spm_fmri.qc import run_qc
from fast_spm_fmri.resting import run_resting
from fast_spm_fmri.stats import run_group_stats
from fast_spm_fmri.templates import default_tpm_path
```

## Optional Native Acceleration (Apple Silicon)

FastSPM runs out of the box on Linux, Windows, and macOS using portable NumPy/Numba kernels. On Apple Silicon (`arm64`) with Clang and OpenMP (`brew install libomp` or `conda install llvm-openmp`), optional C/NEON/Accelerate libraries can be built with a single command:

```bash
python tools/build_native.py
```

The builder auto-detects `libomp` and compiles `_realign_fit.dylib`, `_segment.dylib`, and `_spatial.dylib` directly into `src/fast_spm_fmri/kernels/` (and `_segment_fmg.dylib` when a local SPM 26.10.01 checkout is present at `./spm`). Preview commands without compiling using `--dry-run`. Force the pure Numba path with `FAST_SPM_REALIGN_LIB=""`, `FAST_SPM_SEGMENT=off`, or `FAST_SPM_SPATIAL=0`.

## Architecture

Compute kernels are cleanly isolated from domain logic: all Numba `@njit` kernels and optional native C bindings reside under `src/fast_spm_fmri/kernels/`, while higher-level modules stay concise and readable.

| Path | Responsibility |
| --- | --- |
| `src/fast_spm_fmri/kernels/` | All Numba `@njit` kernels (`realign`, `coregister`, `spatial`, `resting`, `bspline`, `histogram`, `array_ops`, `segmentation/`) and optional native C sources |
| `src/fast_spm_fmri/templates/` | Bundled SPM 26.10.01 `TPM.nii.gz` and template path resolver |
| `src/fast_spm_fmri/io/` | NIfTI I/O, scaling/dtype preservation, and affine geometry |
| `src/fast_spm_fmri/preprocessing/` | Slice timing, realignment, coregistration, Unified Segmentation, normalisation, smoothing |
| `src/fast_spm_fmri/pipeline.py` & `bids.py` | Single-run, multi-run shared-T1, and BIDS batch orchestration |
| `src/fast_spm_fmri/fieldmap/` | Dual-echo FieldMap unwrapping, VDM generation, and B-spline unwarping |
| `src/fast_spm_fmri/qc/` | Motion parameters, Power FD, DVARS, tSNR, and offline HTML/SVG reports |
| `src/fast_spm_fmri/denoise/` | Confound extraction, SPM DCT high-pass, regression, and FFT bandpass |
| `src/fast_spm_fmri/glm/` | HRF basis, BIDS `events.tsv`, single-/multi-session AR(1) ReML GLM |
| `src/fast_spm_fmri/connectivity/` | ROI-to-ROI connectome, seed-to-voxel, and `iy_t1.nii` atlas warping |
| `src/fast_spm_fmri/resting/` | ALFF, fALFF, ReHo, and blocked-BLAS Degree Centrality |
| `src/fast_spm_fmri/stats/` | Group t-tests, FDR/FWE, permutation testing, and cluster peak tables |
| `tools/` | `build_native.py` and documentation figure generator (`tools/visualization/generate_docs_figures.py`) |
| `docs/` | Benchmarks, roadmap, and generated visualization assets |

## Citation & License

If you use FastSPM in published work, please cite this repository ([CITATION.cff](CITATION.cff)) and the upstream [SPM 26.10.01](https://github.com/spm/spm/tree/26.10.01) release:

```bibtex
@software{fastspm_2026,
  title   = {FastSPM: Fast Standalone Python Implementation of SPM 26.10.01 Volumetric fMRI Analysis},
  author  = {ayakacxy},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/ayakacxy/fastspm},
  license = {GPL-3.0-or-later}
}
```

Licensed under [GPL-3.0-or-later](LICENSE). Upstream algorithm, template, and public dataset attributions are listed in [NOTICE.md](NOTICE.md).
