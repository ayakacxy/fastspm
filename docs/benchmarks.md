# Benchmarks and Numerical Agreement

This report documents runtime performance and numerical agreement for **FastSPM** (`fast-spm-fmri`) against official **SPM 26.10.01** standalone (`MATLAB Runtime R2026a`). Per-subject preprocessing metrics are archived in [UCLA10_benchmark.csv](../reports/UCLA10_benchmark.csv).

## 1. Datasets and Protocol

- **Spatial preprocessing cohort**: 10 resting-state subjects from OpenNeuro `ds000030` (UCLA Consortium for Neuropsychiatric Phenomics, `S01` to `S10`). Each BOLD run has 152 frames at `64 × 64 × 34` (`3 × 3 × 4 mm`, `TR = 2 s`), slice-time corrected to the midpoint `1.0 s`. Structural T1w scans are 1 mm isotropic (`S10`: `1 × 0.6875 × 0.6875 mm`).
- **Parameters**: Both tools ran all six spatial stages independently from raw images using 6-tissue single-channel Unified Segmentation, 2-cycle/2-sweep FMG, cleanup level 1 (`clean_gwc`), 2 mm isotropic MNI output grid, and 8 mm FWHM Gaussian smoothing. Output images retain the input `int16` storage type and scaling.
- **Compute environment**: Apple Silicon, `NUMBA_NUM_THREADS=10`, single-threaded BLAS, optional native kernels enabled, IEEE-754 double precision (`-ffp-contract=off`, no `fastmath`). One warm-up run excluded JIT compilation. FastSPM timings cover `.nii.gz` decompression, full computation, and writing all 18 outputs. SPM timings sum the six algorithm stages in serial execution (excluding startup and decompression).

## 2. Preprocessing Runtime (UCLA `ds000030`, n = 10)

Total cohort runtime decreased from **1,785.08 s (29 min 45 s)** in SPM 26.10.01 to **98.84 s (1 min 39 s)** in FastSPM—an **18.1×** overall speedup (range **14.0× – 22.0×**, median **18.4×**). Peak resident memory (RSS) across the serial 10-subject run was **1,841.9 MiB**.

| Stage | SPM 26.10.01 Mean (s) | FastSPM Mean (s) | FastSPM Median (s) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Load & Slice Timing | 2.60 | **0.326** | 0.324 | **8.0×** |
| Realign & Reslice | 74.89 | **2.525** | 2.455 | **29.7×** |
| Coregister | 2.85 | **0.777** | 0.750 | **3.7×** |
| Segment | 81.54 | **5.495** | 5.589 | **14.8×** |
| Normalise & Smooth | 16.62 | **0.760** | 0.756 | **21.9×** |
| **Total** | **178.51** | **9.884** | **9.880** | **18.1×** |

### Per-Subject Runtime

| Subject | SPM Total (s) | FastSPM Total (s) | Speedup | Slice Timing (s) | Realign (s) | Coregister (s) | Segment (s) | Normalise+Smooth (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S01` | 128.57 | **9.20** | 13.98× | 0.329 | 2.383 | 0.706 | 5.036 | 0.743 |
| `S02` | 161.61 | **10.44** | 15.48× | 0.323 | 2.954 | 0.704 | 5.709 | 0.750 |
| `S03` | 177.96 | **10.51** | 16.93× | 0.313 | 2.639 | 0.756 | 6.044 | 0.760 |
| `S04` | 172.32 | **9.35** | 18.42× | 0.313 | 2.012 | 0.678 | 5.590 | 0.760 |
| `S05` | 183.83 | **9.70** | 18.96× | 0.324 | 2.089 | 0.797 | 5.716 | 0.772 |
| `S06` | 157.19 | **9.67** | 16.26× | 0.307 | 1.965 | 1.053 | 5.575 | 0.766 |
| `S07` | 182.48 | **9.89** | 18.45× | 0.328 | 2.461 | 0.762 | 5.587 | 0.752 |
| `S08` | 213.29 | **9.87** | 21.61× | 0.317 | 3.145 | 0.670 | 4.987 | 0.751 |
| `S09` | 186.76 | **10.16** | 18.39× | 0.332 | 2.449 | 0.901 | 5.662 | 0.812 |
| `S10` | 221.07 | **10.06** | 21.97× | 0.377 | 3.156 | 0.744 | 5.048 | 0.737 |

## 3. Numerical Agreement (UCLA `ds000030`, n = 10)

Spatial agreement is evaluated inside the template brain mask (TPM GM + WM + CSF > 0.5, 560,631 voxels) and the shared valid BOLD mask.

| Metric | Cohort Median (n = 10) | Notes |
| --- | ---: | --- |
| Max translation difference | 0.00225 mm | Cohort max: 0.00831 mm |
| Max rotation difference | 0.00341° | Cohort max: 0.01653° |
| Coregistration displacement P95 | 0.178 mm | High-signal mean EPI region |
| Forward deformation Euclidean P95 | 0.166 mm | 560,631 brain voxels |
| Non-positive Jacobian voxels | **0** | Zero for all 10 subjects |
| GM / WM / CSF Dice | 0.9993 / 0.9994 / 0.9986 | Probability threshold 0.5 |
| Smoothed BOLD relative RMSE | **0.269%** | Shared valid brain mask |
| Smoothed BOLD median time-series `r` | **0.99734** | Median across voxels, then subjects |
| NIfTI storage metadata mismatches | **0** | Across all 160 matched output files |

### Per-Subject Agreement

| Subject | Coreg P95 (mm) | Warp P95 (mm) | GM Dice | WM Dice | CSF Dice | BOLD Rel. RMSE | Median `r` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S01` | 0.186 | 0.135 | 0.9993 | 0.9992 | 0.9987 | 0.206% | 0.99815 |
| `S02` | 0.067 | 0.058 | 0.9992 | 0.9994 | 0.9989 | 0.166% | 0.99723 |
| `S03` | 0.048 | 0.458 | 0.9978 | 0.9985 | 0.9938 | 0.711% | 0.99604 |
| `S04` | 0.430 | 0.300 | 0.9995 | 0.9996 | 0.9985 | 0.461% | 0.99325 |
| `S05` | 0.064 | 0.052 | 0.9995 | 0.9995 | 0.9986 | 0.101% | 0.99759 |
| `S06` | 1.549 | 1.189 | 0.9992 | 0.9992 | 0.9987 | 1.865% | 0.98929 |
| `S07` | 0.255 | 0.172 | 0.9994 | 0.9994 | 0.9991 | 0.243% | 0.99628 |
| `S08` | 0.069 | 0.340 | 0.9982 | 0.9987 | 0.9950 | 0.434% | 0.99823 |
| `S09` | 0.169 | 0.127 | 0.9993 | 0.9995 | 0.9989 | 0.190% | 0.99744 |
| `S10` | 0.195 | 0.160 | 0.9976 | 0.9984 | 0.9869 | 0.295% | 0.99917 |

![UCLA 10-subject registration and deformation comparison](../reports/UCLA10_registration.png)

> Each subject shows mean EPI axial slices 13 and 19 with shared GM+WM contours (SPM in teal, FastSPM in orange) and the MNI `z = +10 mm` Euclidean deformation difference map (color scale capped at 1.5 mm). In `S06`, the difference arises from Powell line-search sensitivity on a flat NMI valley; starting from the same coregistered T1 yields a warp P95 of `0.017 mm`. In `S03` and `S08`, the difference reflects a single EM iteration boundary near the convergence threshold.

## 4. Downstream Module Benchmarks

| Module | Dataset & Scope | SPM 26.10.01 | FastSPM | Speedup | Agreement vs. Reference |
| --- | --- | ---: | ---: | ---: | --- |
| **First-Level GLM (AR(1) ReML)** | OpenNeuro `ds000102` Flanker (146 frames, 225,238 voxels) | 18.18 s | **0.80 s** | **22.8×** | `spmT_0001 r = 0.9997`, median `\|ΔT\| = 0.016`, `ResMS r = 0.9994` |
| **FieldMap SDC (Dual-Echo)** | OpenNeuro `ds000117` (5-frame E2E / 208-frame `apply_vdm`) | 21.87 s | **0.24 s** / **0.27 s** | **92.7×** | Unwarped EPI `r = 0.9941` (SPM mask) / `0.9906` (auto mask); B0 median diff `0.25 Hz` |
| **Automated QC + Overlays** | UCLA `S10` (152 frames, FD/DVARS/tSNR + overlays) | — | **0.69 s** | — | Exact Power FD & SPM `rp_*.txt` convention |
| **Denoising & Bandpass** | Native `rbold.nii` / MNI `swrbold.nii` (Friston-24 + aCompCor + DCT + FFT) | — | **0.53 s** / **2.71 s** | — | Exact orthogonal projection & `spm_dctmtx` |
| **Functional Connectivity** | MNI AAL3 166×166 + PCC seed / `iy_t1.nii` atlas warp | — | **1.06 s** / **0.09 s** | — | Max Pearson `r` diff `3.47e-16` vs. `np.corrcoef` |
| **Resting-State Metrics** | MNI `swrbold.nii` (254k voxels, 27-neighbor ReHo) | — | **0.86 s** | — | Kendall's W diff `1.03e-10` vs. exact rank formula |
| **Second-Level Group Stats** | UCLA 10-subject DMN (254,817 voxels, GLM + FDR + 500 perm FWE) | — | **1.22 s** | — | Student-t SF `1.90e-13`, `t→Z` `7.36e-09` |
