"""Optional native Realign fit loader. Only load a locally built library."""
import ctypes as ct
from functools import lru_cache

import numpy as np
from numba import get_num_threads


@lru_cache(maxsize=1)
def load_fit(path):
    fn = ct.CDLL(str(path)).fit_series_padded
    fn.argtypes = [ct.c_int]*8 + [np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')]*9 + [
        np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')]
    fn.restype = ct.c_int

    def native(coeff, affine, start, ref, points, values, design, normal, active, order, second, fallback, padded=None):
        if order != 2 or not np.array_equal(active, np.arange(6)):
            return fallback(coeff, affine, start, ref, points, values, design, normal, active, order, second)
        frames, nz, ny, nx = coeff.shape
        n = len(points)
        if (affine.shape != (frames, 4, 4) or ref.shape != (4, 4)
                or points.shape != (n, 3) or values.shape != (n,)
                or design.shape != (n, 6) or normal.shape != (6, 6)
                or not 0 <= start < frames or not min(nx, ny, nz, n)
                or max((nx+2)*(ny+2)*(nz+2), frames*16, n*6) >= 2**31):
            raise ValueError("Invalid native Realign buffers")
        if padded is None:
            padded = np.pad(coeff, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="reflect")
        if padded.shape != (frames, nz+2, ny+2, nx+2):
            raise ValueError("Invalid native Realign halo")
        scales = np.ones(frames)
        sampled = np.zeros((frames, 3, 4))
        status = np.zeros(frames, np.int32)
        args = [np.ascontiguousarray(x, dtype=np.float64)
                for x in (padded, affine, ref, points, values, design, normal)]
        if fn(frames, nx, ny, nz, n, start, second, min(frames-start, get_num_threads()),
              *args, scales, sampled, status):
            raise MemoryError
        if -3 in status:
            raise np.linalg.LinAlgError('Singular Realign normal matrix')
        affine[...] = args[1]
        return scales, status, sampled
    return native


@lru_cache(maxsize=1)
def load_accumulate_mean(path):
    lib = ct.CDLL(str(path))
    if not hasattr(lib, "accumulate_mean_padded"):
        return None
    fn = lib.accumulate_mean_padded
    d = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    fn.argtypes = [ct.c_int] * 6 + [d] * 8
    fn.restype = ct.c_int

    def native_mean(padded, sampled, scales, points, values, gradient, workers):
        frames, pz, py, px = padded.shape
        nx, ny, nz = px - 2, py - 2, pz - 2
        n = len(points)
        if (sampled.shape != (frames, 3, 4) or scales.shape != (frames,)
                or points.shape != (n, 3) or values.shape != (n,)
                or gradient.shape != (n, 3) or nx < 1 or ny < 1 or nz < 1
                or max(px * py * pz, frames * 12, n * 3) >= 2**31):
            return None
        mean_values = np.empty(n, dtype=np.float64)
        mean_gradient = np.empty((n, 3), dtype=np.float64)
        args = [np.ascontiguousarray(x, dtype=np.float64)
                for x in (padded, sampled, scales, points, values, gradient)]
        fn(frames, nx, ny, nz, n, workers, *args, mean_values, mean_gradient)
        return mean_values, mean_gradient

    return native_mean
