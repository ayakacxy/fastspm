"""SPM two-pass piecewise affine inversion and free-boundary extrapolation.

Based on shoot_invdef.c, shoot_optimN.c and spm_extrapolate_def.m (SPM 26.10.01).
All Python voxel coordinates are zero-based. Field values on disk are in mm.
"""
import math

import numpy as np
from ...kernels.segmentation.inverse import (
    _det,
    _locate,
    _to_voxels,
    _rasterize,
    _membrane_plane,
    _membrane_sweep_serial,
    _membrane_sweep_parallel,
    _affine_sums,
)

from .multigrid import _Transfer

# Corner index = x + 2*y + 4*z. Each tiling uses a central tetrahedron
# and four corner tetrahedra. The second pass switches every diagonal.
_CORNERS = np.array([(i & 1, (i >> 1) & 1, i >> 2) for i in range(8)])
_TETS = np.array([
    [[0,5,1,3], [0,5,6,4], [0,2,6,3], [0,5,3,6], [7,3,6,5]],
    [[1,4,0,2], [1,4,7,5], [1,7,3,2], [1,4,2,7], [6,2,7,4]],
])




def _membrane_sweep(field, mask, rhs, weights, ridge, residual):
    """Scalar spm_field, one 27-colour relaxation or a residual evaluation."""
    diagonal = (ridge + 2 * weights.sum()) * 1.000001
    for a in range(3):
        if field.shape[a] == 1:
            diagonal -= 2 * weights[a]
    if field.size >= 45000:
        _membrane_sweep_parallel(field, mask, rhs, weights, ridge, diagonal, residual)
    else:
        _membrane_sweep_serial(field, mask, rhs, weights, ridge, diagonal, residual)


def _membrane_fmg(mask, rhs, spacing):
    """One FMG cycle for independent scalar displacements (no vector rescaling)."""
    shape = mask.shape
    base = 1e-5 / np.square(np.asarray(spacing, dtype=float))
    ridge = 2e-8 * base.sum()
    levels = []
    scales = np.ones(rhs.shape[-1])
    h = np.ascontiguousarray(mask[..., None], dtype=np.float32)
    b = np.ascontiguousarray(rhs, dtype=np.float32)
    while True:
        size = h.shape[:3]
        weights = base * np.square(np.asarray(size)/shape)
        if max(size) == 1:
            solution = np.zeros_like(b)
            _membrane_sweep(solution, h, b, weights, ridge, False)
            break
        transfer = _Transfer(size, tuple((n+1)//2 for n in size))
        levels.append((transfer, h, b, weights))
        h = transfer.restrict(h, np.ones(1))
        b = transfer.restrict(b, scales)

    for start in reversed(range(len(levels))):
        transfer, _, b, _ = levels[start]
        solution = transfer._resize(solution, False, scales)
        stack = []
        for transfer, mask_level, _, w in levels[start:]:
            _membrane_sweep(solution, mask_level, b, w, ridge, False)
            stack.append((transfer, mask_level, b, w, solution))
            res = b.copy()
            _membrane_sweep(solution, mask_level, res, w, ridge, True)
            b = transfer.restrict(res, scales)
            solution = np.zeros_like(b)
        _membrane_sweep(solution, h, b, weights, ridge, False)
        for transfer, mask_level, b, w, fine in reversed(stack):
            fine += transfer._resize(solution, False, scales)
            _membrane_sweep(fine, mask_level, b, w, ridge, False)
            solution = fine
    return solution




def _extrapolate(field, spacing):
    """Remove the best affine fit and extrapolate residuals at uncovered voxels only."""
    valid = np.isfinite(field[..., 0])
    if valid.all():
        return field
    xx, xy = _affine_sums(field, valid)
    if np.linalg.matrix_rank(xx) < 4:
        raise ValueError("Insufficient overlap for deformation extrapolation.")
    fit = np.linalg.solve(xx, xy).astype(np.float32)
    x, y, z = np.ogrid[tuple(slice(n) for n in valid.shape)]
    affine = (x[..., None].astype('f')*fit[0] + y[..., None].astype('f')*fit[1]
              + z[..., None].astype('f')*fit[2] + fit[3])
    rhs = field - affine
    rhs[~valid] = 0
    correction = _membrane_fmg(valid, rhs, spacing)
    field[~valid] = affine[~valid] + correction[~valid]
    return field


def invert_field(native_to_template_mm, native_affine, template_shape, template_affine):
    """Return native mm coordinates at each template voxel, following spm_preproc_write8."""
    if (native_to_template_mm.ndim != 4 or native_to_template_mm.shape[-1] != 3
            or min(native_to_template_mm.shape[:3]) < 2 or len(template_shape) != 3
            or min(template_shape) < 1 or native_affine.shape != (4, 4)
            or template_affine.shape != (4, 4)):
        raise ValueError("Expected a 3D coordinate field with three components and two 4x4 affines.")
    grid = _to_voxels(native_to_template_mm, np.linalg.inv(template_affine))
    if not np.isfinite(grid).all():
        raise ValueError("Nonfinite coordinates in native deformation.")
    field = _rasterize(grid, template_shape, native_affine)
    return _extrapolate(field, np.linalg.norm(template_affine[:3, :3], axis=0))
