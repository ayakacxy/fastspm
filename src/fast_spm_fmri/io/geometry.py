"""Affine conversions between zero-based NIfTI and one-based SPM voxels."""

import numpy as np


def validate_affine(affine):
    """Return a finite, invertible voxel-to-world matrix."""
    matrix = np.asarray(affine, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("An affine must be a finite 4 x 4 matrix.")
    if not np.allclose(matrix[3], (0, 0, 0, 1), rtol=0, atol=1e-12):
        raise ValueError("The bottom row of an affine must be (0, 0, 0, 1).")
    if np.linalg.slogdet(matrix[:3, :3])[0] == 0:
        raise ValueError("The spatial part of an affine must be invertible.")
    return matrix


def nibabel_affine_to_spm(affine):
    """Return the same world mapping for one-based voxel indices."""
    matrix = validate_affine(affine).copy()
    matrix[:3, 3] -= matrix[:3, :3].sum(axis=1)
    return matrix


def spm_affine_to_nibabel(affine):
    """Return the same world mapping for zero-based voxel indices."""
    matrix = validate_affine(affine).copy()
    matrix[:3, 3] += matrix[:3, :3].sum(axis=1)
    return matrix


def pull_affine(source_affine, target_affine):
    """Map target voxel coordinates to source voxel coordinates in world space."""
    return np.linalg.solve(validate_affine(source_affine), validate_affine(target_affine))
