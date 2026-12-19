"""SPM 26.10.01-aligned first-level fMRI GLM (HRF, DCT high-pass, AR(1) ReML, T/F contrasts)."""

from .design import (
    build_design_matrix,
    load_bids_events,
    shift_events,
    spm_gamma_pdf,
    spm_hrf,
    spm_hrf_basis,
)
from .model import (
    ContrastResult,
    GLMFit,
    compute_contrast,
    fit_first_level_glm,
    run_glm,
    run_glm_multisession,
    spm_ar_covariance,
    spm_reml,
)

__all__ = [
    "ContrastResult",
    "GLMFit",
    "build_design_matrix",
    "compute_contrast",
    "fit_first_level_glm",
    "load_bids_events",
    "run_glm",
    "run_glm_multisession",
    "shift_events",
    "spm_ar_covariance",
    "spm_gamma_pdf",
    "spm_hrf",
    "spm_hrf_basis",
    "spm_reml",
]
