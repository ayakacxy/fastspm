# Source Notices and Attributions

**FastSPM** (`fast-spm-fmri`) is distributed under the GNU General Public License, version 3 or later ([LICENSE](LICENSE)).

## Upstream SPM 26.10.01

The algorithms, templates, and reference comparisons in this repository derive from [SPM 26.10.01](https://github.com/spm/spm/tree/26.10.01) by John Ashburner, Karl Friston, and contributors at the Wellcome Centre for Human Neuroimaging (GPL-2.0-or-later / GPL-3.0-or-later compatible):

- **Tissue probability map**: `src/fast_spm_fmri/templates/TPM.nii.gz` is a losslessly gzip-compressed copy of `tpm/TPM.nii` from SPM 26.10.01.
- **B-spline interpolation and joint histogram**: `bsplines.c`, `spm_bsplinc.c`, `spm_bsplins.c`, and `hist2.c`.
- **Realignment and coregistration**: `spm_realign.m`, `spm_reslice.m`, and `spm_coreg.m`.
- **Unified Segmentation and deformation inversion**: `spm_preproc8.m`, `shoot_invdef.c`, `shoot_optimN.c`, `spm_extrapolate_def.m`, and `spm_get_closest_affine.m`.
- **FieldMap distortion correction**: `pm_smooth_phasemap.m` and SPM VDM generation/application conventions.
- **First-level GLM**: `spm_hrf.m`, `spm_dctmtx.m`, `spm_filter.m`, and `spm_reml.m`.

## Public Validation Datasets

Documentation figures and benchmarks use publicly available neuroimaging datasets from OpenNeuro:

- **UCLA Consortium for Neuropsychiatric Phenomics (`ds000030`)**: 10-subject resting-state preprocessing, resting-state metrics, and group DMN analysis.
- **OpenNeuro `ds000102` (Flanker task)**: first-level AR(1) ReML GLM benchmark.
- **OpenNeuro `ds000117` (face recognition)**: dual-echo FieldMap susceptibility distortion correction benchmark.

Atlas region annotations in documentation examples use the AAL3 parcellation (Rolls et al., 2020, *NeuroImage*).
