"""Pure-NumPy functional connectivity analysis (ROI-to-ROI and seed-to-voxel)."""

from .fc import (
    brain_mask_from_tpm,
    extract_roi_timeseries,
    fisher_z,
    pearson_correlation_matrix,
    render_fc_html,
    resample_atlas_nearest,
    roi_connectivity,
    run_fc,
    seed_to_voxel,
    sphere_mask,
    warp_atlas_with_deformation,
)

__all__ = [
    "brain_mask_from_tpm",
    "extract_roi_timeseries",
    "fisher_z",
    "pearson_correlation_matrix",
    "render_fc_html",
    "resample_atlas_nearest",
    "roi_connectivity",
    "run_fc",
    "seed_to_voxel",
    "sphere_mask",
    "warp_atlas_with_deformation",
]
