"""Spatial resampling, separable smoothing, and optional native normalisation/smooth kernels."""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path

from numba import get_num_threads, njit, prange
import numpy as np

from .bspline import bspline4_coefficients


@njit(inline="always")
def _mirror(i, size):
    if size == 1:
        return 0
    period = 2 * (size - 1)
    i = abs(i) % period
    return i if i < size else period - i


@njit(cache=True, parallel=True)
def _resample(field, transform, shape):
    # Stream the 8 corners in the same order as the array implementation.
    # Avoid allocating whole-volume coordinate, tap and weight arrays.
    nx, ny, nz = shape
    result = np.empty((nz, ny, nx, 3))
    for zz in prange(nz):
        z = np.int64(zz)
        for y in range(ny):
            for x in range(nx):
                u = transform[0, 0] * x + transform[0, 1] * y + transform[0, 2] * z + transform[0, 3]
                v = transform[1, 0] * x + transform[1, 1] * y + transform[1, 2] * z + transform[1, 3]
                w = transform[2, 0] * x + transform[2, 1] * y + transform[2, 2] * z + transform[2, 3]
                if not (-0.05 <= u <= field.shape[0] - 1 + 0.05
                        and -0.05 <= v <= field.shape[1] - 1 + 0.05
                        and -0.05 <= w <= field.shape[2] - 1 + 0.05):
                    for c in range(3):
                        result[z, y, x, c] = np.nan
                    continue
                i, j, k = int(np.floor(u)), int(np.floor(v)), int(np.floor(w))
                a, b, d = u - i, v - j, w - k
                rx = ry = rz = 0.0
                for ix in range(2):
                    ii = _mirror(i + ix, field.shape[0])
                    for iy in range(2):
                        jj = _mirror(j + iy, field.shape[1])
                        weight = (a if ix else 1 - a) * (b if iy else 1 - b)
                        for iz in range(2):
                            kk = _mirror(k + iz, field.shape[2])
                            f = weight * (d if iz else 1 - d)
                            rx += field[ii, jj, kk, 0] * f
                            ry += field[ii, jj, kk, 1] * f
                            rz += field[ii, jj, kk, 2] * f
                result[z, y, x, 0] = rx
                result[z, y, x, 1] = ry
                result[z, y, x, 2] = rz
    return result.transpose(2, 1, 0, 3)


@njit(parallel=True, fastmath=False, cache=True)
def _convolve_lines(source, output, kernel, normalize):
    dim0, dim1, length = source.shape
    radius = kernel.size // 2
    # Kernel order is unchanged. Each pass streams a contiguous span of
    # the innermost dimension, including when smoothing across planes.
    if normalize:
        weights = np.zeros(length)
        for k in range(kernel.size):
            shift = radius - k
            for p in range(max(0, -shift), min(length, length - shift)):
                weights[p] += kernel[k]
        for line in prange(dim0 * dim1):
            i, j = line // dim1, line % dim1
            for p in range(length):
                output[i, j, p] = 0.0
            for k in range(kernel.size):
                shift = radius - k
                for p in range(max(0, -shift), min(length, length - shift)):
                    output[i, j, p] += source[i, j, p + shift] * kernel[k]
            for p in range(length):
                if weights[p] > 0:
                    output[i, j, p] /= weights[p]
    else:
        for line in prange(dim0 * length):
            i, p = line // length, line % length
            for j in range(dim1):
                output[i, j, p] = 0.0
            for k in range(max(0, p + radius - length + 1), min(kernel.size, p + radius + 1)):
                for j in range(dim1):
                    output[i, j, p] += source[i, j, p + radius - k] * kernel[k]


@lru_cache(maxsize=1)
def _kernel():
    path = Path(__file__).with_name("_spatial.dylib")
    if not path.exists():
        return None
    fn = ct.CDLL(str(path)).spatial4
    d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    h = np.ctypeslib.ndpointer(np.int16, flags=("F_CONTIGUOUS", "WRITEABLE"))
    fn.argtypes = [ct.c_int] * 10 + [d] * 9 + [h, h]
    fn.restype = None
    return fn


def run_groups(source, grid, kernels, intermediate, output, slope, offset):
    if (os.getenv("FAST_SPM_SPATIAL", "1") != "1" or intermediate is None
            or kernels is None or output.ndim != 4 or output.dtype != np.int16
            or (slope, offset) != (1.0, 0.0) or output.shape[3] < 4 or not _kernel()):
        return 0
    shape = grid.source_shape
    target = grid.mask.shape
    size = grid.mask.size
    if (output.shape[:3] != target or intermediate.shape != output.shape or size >= 2**28
            or np.prod(shape) >= 2**28 or any(x.shape != (size,) for x in grid.coordinates)
            or len(kernels) != 3 or any(w.ndim != 1 or not len(w) % 2 for w in kernels)):
        return 0
    coeff = np.empty((*shape[::-1], 4), dtype=np.float64)
    tmp = np.empty(shape[::-1], dtype=np.float64)
    a = np.empty(4 * size)
    b = np.empty_like(a)
    count = output.shape[3] // 4 * 4
    for first in range(0, count, 4):
        for j in range(4):
            vol = np.asarray(source.frame(first + j).T, dtype=np.float64, order="C")
            if not np.isfinite(vol).all():
                vol = np.where(np.isfinite(vol), vol, 0.0)
            bspline4_coefficients(vol, tmp)
            coeff[..., j] = tmp
        _kernel()(
            *shape,
            *target,
            get_num_threads(),
            *map(len, kernels),
            coeff,
            *grid.coordinates,
            *kernels,
            a,
            b,
            intermediate[..., first:first + 4],
            output[..., first:first + 4],
        )
    return count
