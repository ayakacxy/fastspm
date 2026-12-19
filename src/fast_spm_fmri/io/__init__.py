"""NIfTI I/O and SPM coordinate conversions."""

from .geometry import nibabel_affine_to_spm, pull_affine, spm_affine_to_nibabel
from .nifti import (
    NiftiMetadata,
    NiftiVolume,
    load_deformation,
    load_nifti,
    quantise_like,
    resolve_frame_window,
    save_nifti,
)

__all__ = [
    "NiftiMetadata",
    "NiftiVolume",
    "load_deformation",
    "load_nifti",
    "nibabel_affine_to_spm",
    "pull_affine",
    "quantise_like",
    "resolve_frame_window",
    "save_nifti",
    "spm_affine_to_nibabel",
]
