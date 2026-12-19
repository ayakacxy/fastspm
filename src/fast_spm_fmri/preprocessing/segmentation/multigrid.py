"""Full multigrid for SPM's coupled three-component displacement system."""

from dataclasses import dataclass
from functools import lru_cache

import platform

import numpy as np
from numba import get_num_threads, set_num_threads
from ...kernels.segmentation.multigrid import (
    _transfer_axis,
    _scale_components,
    _transfer_last,
    _at,
    _momentum,
    _local_inverse,
    _tensor_times_vector,
    _residual_line,
    _residual,
    _relax_line,
    _relax_parallel,
    _relax_serial,
)


# On Apple silicon, each sweep has 27 barriers. A small team reduces
# waiting on mixed performance/efficiency cores for typical T1 grids.
_APPLE_ARM = platform.system() == "Darwin" and platform.machine() == "arm64"
_LIMIT = 1.000001
_PAIRS = ((0, 1), (0, 2), (1, 2))


def _reflect(indices, size):
    folded = indices % (2 * size)
    return np.minimum(folded, 2 * size - 1 - folded)


@lru_cache(maxsize=128)
def _grid_weights(size, target, restrict):
    position = (np.arange(target) + .5) * (size / target) - .5
    if restrict:
        index = np.floor(position).astype(np.int64)[:, None] + np.arange(-1, 3)
        weights = np.maximum(1 - np.abs(index - position[:, None]) / 2, 0) / 2
    else:
        index = np.floor(position + .5).astype(np.int64)[:, None] + np.arange(-1, 2)
        distance = np.abs(index - position[:, None])
        weights = np.where(distance < .5, .75 - distance**2, .5 * (1.5 - distance)**2)
    return _reflect(index, size), weights




class _Transfer:
    def __init__(self, fine, coarse):
        # SPM filters each y line first, then x, then z, retaining FP32 between axes.
        self.axes = tuple((axis, _grid_weights(fine[axis], coarse[axis], True),
                           _grid_weights(coarse[axis], fine[axis], False))
                          for axis in (1, 0, 2) if fine[axis] > 1)
        ratio = np.asarray(fine) / coarse
        self.vector_scale = ratio
        self.hessian_scale = np.r_[ratio**2, [ratio[i] * ratio[j] for i, j in _PAIRS]]

    def _resize(self, array, restrict, scale):
        for axis, reduction, expansion in self.axes:
            indices, weights = reduction if restrict else expansion
            if axis == 2 and array.size >= 45000:
                return _transfer_last(array, indices, weights, scale)
            shape = list(array.shape)
            shape[axis] = len(indices)
            array = _transfer_axis(array, indices, weights, axis).reshape(shape)
        return _scale_components(array, scale)

    def restrict(self, array, scale):
        return self._resize(array, True, scale)

    def prolong(self, array):
        return self._resize(array, False, self.vector_scale)


class ElasticRegularizer:
    """SPM finite differences in lattice voxel units, with reflected boundaries."""

    def __init__(self, shape, spacing, weights):
        absolute, membrane, bending, shear, divergence = weights
        metric = 1 / np.square(spacing)
        laplace_sum = metric.sum()
        stretch = 2 * shear + divergence
        first = -(4 * bending * laplace_sum + membrane + shear) * metric / metric[:, None]
        first[np.diag_indices(3)] -= shear + divergence
        second = bending * metric**2 / metric[:, None]
        mixed = np.stack([2 * bending * metric[i] * metric[j] / metric for i, j in _PAIRS], axis=1)

        # Retain separate pointwise and cross-component coefficients. In a thin
        # grid, the pure second-neighbour terms collapse onto the centre in SPM.
        second[:, np.asarray(shape) <= 2] = 0
        self.absolute = absolute / metric
        self.diagonal = (self.absolute - 2 * (first + second).sum(axis=1) - 4 * mixed.sum(axis=1))
        for axis, size in enumerate(shape):
            if size == 1:
                self.diagonal += 2 * first[:, axis]
        for k, (i, j) in enumerate(_PAIRS):
            if shape[i] == shape[j] == 1:
                self.diagonal += 4 * mixed[:, k]

        # Pair opposite neighbours with equal weights, including all four
        # corners for each mixed derivative.
        self.coefficients = np.ascontiguousarray(np.hstack((first, second, mixed)).T)
        self.cross = (shear + divergence) / 4
        self.neighbours = tuple(_reflect(np.arange(size)[:, None] + np.arange(-2, 3), size)
                                for size in shape)
        centre = bending * (6 * (metric @ metric) + 8 * sum(metric[i] * metric[j] for i, j in _PAIRS))
        centre += 2 * membrane * laplace_sum
        self.stabilizer = np.sum((centre + 2 * shear * laplace_sum) / metric + 2 * stretch)

    def apply(self, field):
        return _momentum(field, self.neighbours, self.coefficients,
                         self.absolute, self.cross)




@dataclass
class _Level:
    hessian: np.ndarray
    rhs: np.ndarray
    regularizer: ElasticRegularizer
    to_coarse: _Transfer | None = None

    def __post_init__(self):
        self.field = np.zeros_like(self.rhs)

    def relax(self, rhs, sweeps):
        op = self.regularizer
        # Coarse grids have too little work per colour to pay for a thread barrier.
        args = (self.field, rhs, self.hessian, op.diagonal, sweeps, op.neighbours,
                op.coefficients, op.absolute, op.cross)
        if self.field.size < 45000:
            _relax_serial(*args)
            return
        workers = get_num_threads()
        if _APPLE_ARM and workers > 4 and self.field.size <= 3 * 500_000:
            set_num_threads(4)
            try:
                _relax_parallel(*args)
            finally:
                set_num_threads(workers)
        else:
            _relax_parallel(*args)

    def residual(self, rhs):
        op = self.regularizer
        return _residual(rhs, self.hessian, self.field, op.neighbours, op.coefficients, op.absolute, op.cross)


def solve_fmg(hessian, rhs, spacing, weights, *, cycles=2, sweeps=2):
    """Solve (H + L) u = rhs with SPM's coarse-to-fine schedule.

    Arrays are FP32, with vector components last and Hessian packed as
    (xx, yy, zz, xy, xz, yz). Spacing is in mm and weights follow SPM order.
    """
    rhs = np.ascontiguousarray(rhs, dtype=np.float32)
    hessian = np.ascontiguousarray(hessian, dtype=np.float32)
    spacing = np.asarray(spacing, dtype=np.float64)
    weights = np.array(weights, dtype=np.float64, copy=True)
    if (rhs.ndim != 4 or rhs.shape[-1] != 3 or min(rhs.shape[:3]) < 1
            or hessian.shape != (*rhs.shape[:3], 6)
            or spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0))
            or weights.shape != (5,) or not np.all(np.isfinite(weights) & (weights >= 0))
            or cycles < 1 or sweeps < 1):
        raise ValueError("Supply a matching 3D vector field, packed Hessian, and valid FMG parameters.")

    fine_shape = np.array(rhs.shape[:3])
    operator = ElasticRegularizer(fine_shape, spacing, weights)
    weights[0] += operator.stabilizer * np.finfo(np.float64).eps * .0001
    shape = fine_shape
    levels = []
    while True:
        operator = ElasticRegularizer(shape, spacing * fine_shape / shape, weights)
        level = _Level(hessian, rhs, operator)
        levels.append(level)
        if not np.any(shape > 1):
            break
        coarse = (shape + 1) // 2
        transfer = _Transfer(shape, coarse)
        level.to_coarse = transfer
        rhs = transfer.restrict(rhs, transfer.vector_scale)
        hessian = transfer.restrict(hessian, transfer.hessian_scale)
        shape = coarse

    def v_cycle(index, force):
        level = levels[index]
        level.relax(force, sweeps)
        if level.to_coarse is not None:
            transfer = level.to_coarse
            coarse_rhs = transfer.restrict(level.residual(force), transfer.vector_scale)
            coarse = levels[index + 1]
            coarse.field.fill(0)
            v_cycle(index + 1, coarse_rhs)
            level.field += transfer.prolong(coarse.field)
            level.relax(force, sweeps)

    levels[-1].relax(levels[-1].rhs, sweeps)
    for index in range(len(levels) - 2, -1, -1):
        level = levels[index]
        level.field = level.to_coarse.prolong(levels[index + 1].field)
        for _ in range(cycles):
            v_cycle(index, level.rhs)
    return levels[0].field
