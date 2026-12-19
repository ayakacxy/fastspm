"""Parallel array layout and integer storage conversion kernels."""

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def _copy_to_fortran_3d(src, dst):
    nx, ny, nz = src.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                dst[i, j, k] = src[i, j, k]


@njit(cache=True, parallel=True)
def _copy_to_fortran_4d(src, dst):
    nx, ny, nz, nt = src.shape
    for t in prange(nt):
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    dst[i, j, k, t] = src[i, j, k, t]


@njit(cache=True, parallel=True)
def _store_int16(values, slope, intercept):
    """Fuse nonfinite replacement, scaling, clipping and MATLAB rounding."""
    out = np.empty(values.size, np.int16)
    for i in prange(values.size):
        value = np.float64(values[i])
        scaled = ((value if np.isfinite(value) else 0.) - intercept) / slope
        bounded = min(32767., max(-32768., scaled))
        out[i] = np.copysign(np.floor(abs(bounded) + .5), bounded)
    return out
