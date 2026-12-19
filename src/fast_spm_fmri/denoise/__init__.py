"""Pure-NumPy confound extraction, SPM DCT high-pass filtering, regression, and bandpass filtering."""

from .confounds import (
    build_confounds,
    denoise_run,
    erode_mask_3d,
    extract_tissue_signals,
    write_confounds_tsv,
)
from .temporal import (
    bandpass_filter,
    regress_confounds,
    spm_dctmtx,
    spm_highpass_basis,
    spm_highpass_filter,
)

__all__ = [
    "bandpass_filter",
    "build_confounds",
    "denoise_run",
    "erode_mask_3d",
    "extract_tissue_signals",
    "regress_confounds",
    "spm_dctmtx",
    "spm_highpass_basis",
    "spm_highpass_filter",
    "write_confounds_tsv",
]
