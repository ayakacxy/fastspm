"""Apply an SPM absolute-coordinate deformation field to a volume."""

from dataclasses import dataclass

import numpy as np

from fast_spm_fmri.kernels.bspline import bspline4_coefficients, sample_bspline4
from fast_spm_fmri.kernels.spatial import _mirror, _resample


@dataclass(frozen=True)
class NormalisationGrid:
    """Source sampling coordinates and support mask shared across image frames."""

    source_shape: tuple[int, int, int]
    coordinates: tuple[np.ndarray, np.ndarray, np.ndarray]
    mask: np.ndarray


def spm_output_grid(bounding_box, voxel_size):
    """Compute the zero-based canonical output grid used by SPM's spm_get_matdim."""
    bounding_box = np.asarray(bounding_box, dtype=np.float64)
    voxel_size = np.asarray(voxel_size, dtype=np.float64)
    if bounding_box.shape != (2, 3) or not np.all(np.isfinite(bounding_box)):
        raise ValueError("The bounding box must have shape (2, 3) with finite values.")
    if np.any(bounding_box[0] > bounding_box[1]):
        raise ValueError("Each minimum must be less than or equal to the maximum.")
    if voxel_size.shape != (3,) or not np.all(np.isfinite(voxel_size)) or np.any(voxel_size <= 0):
        raise ValueError("Voxel sizes must be three finite positive values in millimetres.")
    spacing = voxel_size * [-1, 1, 1]
    bounds_voxels = bounding_box / spacing
    origin = spacing * np.min(bounds_voxels, axis=0)
    maximum = np.max(bounds_voxels, axis=0)
    # MATLAB round uses ties away from zero.
    rounded = np.sign(maximum) * np.floor(np.abs(maximum) + 0.5)
    last = spacing * rounded
    dimension_float = (last - origin) / spacing + 1
    dimensions = np.floor(dimension_float + 0.5).astype(int)
    if np.any(dimensions < 1):
        raise ValueError("The bounding box yields an empty output grid.")
    affine = np.eye(4)
    affine[:3, :3] = np.diag(spacing)
    affine[:3, 3] = origin
    return tuple(dimensions), affine


def resample_deformation(field, field_affine, shape, affine):
    """Resample XYZ3 world coordinates onto an output grid using trilinear interpolation."""
    field = np.asarray(field, dtype=np.float64)
    field_affine = np.asarray(field_affine, dtype=np.float64)
    affine = np.asarray(affine, dtype=np.float64)
    shape = tuple(shape)
    if field.ndim != 4 or field.shape[3] != 3 or not all(field.shape[:3]):
        raise ValueError("The deformation must have shape (X, Y, Z, 3).")
    if field_affine.shape != (4, 4) or affine.shape != (4, 4):
        raise ValueError("The affines must have shape (4, 4).")
    if len(shape) != 3 or any(int(n) != n or n < 1 for n in shape):
        raise ValueError("Output shape must contain three positive integers.")
    transform = np.linalg.solve(field_affine, affine)
    return _resample(field, transform, tuple(int(n) for n in shape))


def prepare_normalisation(source_shape, source_affine, field, field_affine,
                          output_shape=None, output_affine=None):
    """Prepare SPM's one-based source sampling grid for a fixed input geometry."""
    source_shape = tuple(source_shape)
    if len(source_shape) != 3 or any(size < 1 for size in source_shape):
        raise ValueError("Input volume must have shape (X, Y, Z).")
    source_affine = np.asarray(source_affine, dtype=np.float64)
    if source_affine.shape != (4, 4):
        raise ValueError("The source affine must have shape (4, 4).")
    if (output_shape is None) != (output_affine is None):
        raise ValueError("Specify both the output shape and affine, or neither.")
    if output_shape is not None:
        field = resample_deformation(field, field_affine, output_shape, output_affine)
    field = np.asarray(field, dtype=np.float32)
    if field.ndim != 4 or field.shape[3] != 3:
        raise ValueError("The deformation must have shape (X, Y, Z, 3).")

    matrix = np.linalg.inv(source_affine)
    matrix[:3, 3] += 1.0
    mask = np.ones(field.shape[:3], dtype=bool)
    coordinates = []
    for axis, size in enumerate(source_shape):
        row = matrix[axis]
        coordinate = np.asarray(row[0] * field[..., 0] + row[1] * field[..., 1]
                                + row[2] * field[..., 2] + row[3], dtype=np.float32)
        mask &= np.isfinite(coordinate) & (coordinate >= 1) & (coordinate <= size)
        coordinates.append(np.ascontiguousarray(coordinate.T, dtype=np.float64).ravel())
    return NormalisationGrid(source_shape, tuple(coordinates), mask)


def apply_normalisation(volume, grid):
    """Pull a frame using a prepared source sampling grid."""
    volume = np.asarray(volume, dtype=np.float64)
    if volume.shape != grid.source_shape:
        raise ValueError(f"Expected a frame with shape {grid.source_shape}, got {volume.shape}.")
    input_zyx = np.ascontiguousarray(np.where(np.isfinite(volume), volume, 0).transpose(2, 1, 0))
    coefficients = np.empty_like(input_zyx)
    bspline4_coefficients(input_zyx, coefficients)
    warped = sample_bspline4(coefficients, *grid.coordinates)
    warped = warped.reshape(grid.mask.shape[::-1]).T
    warped[~grid.mask] = np.nan
    return warped


def normalise_volume(volume, source_affine, field, field_affine, output_shape=None, output_affine=None):
    """Pull a 3D XYZ image through SPM's target-to-source world-mm deformation."""
    volume = np.asarray(volume, dtype=np.float64)
    grid = prepare_normalisation(volume.shape, source_affine, field, field_affine,
                                 output_shape, output_affine)
    return apply_normalisation(volume, grid)
