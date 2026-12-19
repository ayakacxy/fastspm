"""Optional locally built Apple Silicon kernels. The Python implementation stays portable."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
from threading import Lock

import numpy as np
from numba import get_num_threads

ROOT = Path(__file__).resolve().parents[2] / "kernels"
_fmg_lock = Lock()  # SPM maintains process-global boundary state.
_f = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
_F = np.ctypeslib.ndpointer(np.float32, flags="F_CONTIGUOUS")


def enabled(part):
    return os.environ.get("FAST_SPM_SEGMENT", "all") in ("all", part)


@lru_cache(maxsize=1)
def library():
    path = ROOT / "_segment.dylib"
    if not path.is_file():
        return None
    lib = ct.CDLL(str(path))
    lib.sample_six.argtypes = [ct.c_int]*5 + [_f, _d, _f, _f, _f, ct.c_void_p]
    lib.sample_six.restype = None
    lib.em_blocks.argtypes = [ct.c_int]*2 + [_d, _f] + [_d]*7
    lib.em_blocks.restype = None
    if hasattr(lib, "bias_blocks"):
        lib.bias_blocks.argtypes = [ct.c_int]*2 + [_d, _f] + [_d]*6
        lib.bias_blocks.restype = None
    if hasattr(lib, "likelihood_blocks"):
        lib.likelihood_blocks.argtypes = [ct.c_int]*2 + [_d, _f] + [_d]*5
        lib.likelihood_blocks.restype = None
    lib.native_maps.argtypes = [ct.c_int]*8 + [_f, _d, _f, _f] + [_d]*5 + [_f]
    lib.native_maps.restype = None
    return lib


def compatible(vol, points, low, high):
    return (vol.ndim == 4 and vol.shape[3] == 6 and min(vol.shape[:3]) >= 2
            and max(vol.shape[:3]) < 2**30 and points.shape == (len(points), 3)
            and len(points) < 2**26 and points.dtype == np.float64 and points.flags.c_contiguous
            and low.shape == high.shape == (6,)
            and all(a.dtype == np.float32 and a.flags.c_contiguous for a in (vol, low, high)))


def sample_six(vol, points, low, high, derivative=False):
    out = np.empty((len(points), 6), np.float32)
    grad = np.empty((len(points) if derivative else 0, 6, 3), np.float32)
    library().sample_six(*vol.shape[:3], len(points), get_num_threads(), vol, points, low, high,
                         out, grad.ctypes.data if derivative else None)
    return out, grad


@lru_cache(maxsize=1)
def fmg_library():
    path = ROOT / "_segment_fmg.dylib"
    if not path.is_file():
        return None
    lib = ct.CDLL(str(path))
    fn = lib.spm_fmg_orig
    fn.argtypes = [_F, _F, ct.c_int, ct.c_int, ct.c_int, _d, _d, ct.c_int, ct.c_int, _F]
    fn.restype = ct.c_int
    if hasattr(lib, "spm_fmg_cached"):
        lib.workspace_size.argtypes = [ct.c_int]*3
        lib.workspace_size.restype = ct.c_size_t
        lib.spm_fmg_cached.argtypes = fn.argtypes + [_f, ct.c_size_t]
        lib.spm_fmg_cached.restype = ct.c_int
        return lib
    return fn


@lru_cache(maxsize=1)
def _scratch(shape):
    # This function is called only under _fmg_lock.
    return np.empty(fmg_library().workspace_size(*shape), dtype=np.float32)


def fmg(hessian, rhs, spacing, weights, cycles, sweeps):
    spacing = np.ascontiguousarray(spacing, dtype=np.float64)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    if (rhs.ndim != 4 or rhs.shape[3] != 3 or min(rhs.shape[:3]) < 2 or rhs.size >= 2**29
            or hessian.shape != (*rhs.shape[:3], 6) or spacing.shape != (3,) or weights.shape != (5,)
            or cycles not in (1, 2) or sweeps not in (1, 2)):
        raise ValueError("Invalid buffers or cycle counts for native FMG")
    result = np.zeros_like(rhs, order="F")
    with _fmg_lock:
        lib = fmg_library()
        args = (hessian, rhs, *rhs.shape[:3], spacing, weights, cycles, sweeps, result)
        if isinstance(lib, ct.CDLL):
            scratch = _scratch(rhs.shape[:3])
            scratch.fill(0)
            code = lib.spm_fmg_cached(*args, scratch, scratch.size)
        else:
            code = lib(*args)
    if code:
        raise MemoryError("SPM FMG workspace allocation failed")
    return result


_GROUP = np.repeat(np.arange(6), [1, 1, 2, 3, 4, 2])


def standard(data, tissue, means, precision, intercept, weights):
    return (data.ndim == 1 and len(data) < 2**26 and weights.shape == (6,)
            and means.shape == precision.shape == intercept.shape == (13,)
            and all(a.dtype == np.float64 and a.flags.c_contiguous
                    for a in (data, means, precision, intercept, weights))
            and np.array_equal(tissue, _GROUP))


def moments(data, prior, means, precision, intercept, weights):
    count = (len(data)+2047)//2048
    stats = np.empty((count, 3, 13))
    expected = np.empty((count, 6))
    scores = np.empty(count)
    library().em_blocks(len(data), get_num_threads(), data, prior, means, precision,
                        intercept, weights, stats, expected, scores)
    return scores, stats, expected


def bias_derivatives(data, prior, means, precision, intercept, weights):
    lib = library()
    if not hasattr(lib, "bias_blocks"):
        return None
    count = (len(data)+2047)//2048
    derivatives = np.empty((len(data), 2))
    scores = np.empty(count)
    lib.bias_blocks(len(data), get_num_threads(), data, prior, means, precision,
                    intercept, weights, derivatives, scores)
    return derivatives, scores


def likelihood(data, prior, means, precision, intercept, weights):
    lib = library()
    if not hasattr(lib, "likelihood_blocks"):
        return None
    count = (len(data)+2047)//2048
    scores = np.empty(count)
    lib.likelihood_blocks(len(data), get_num_threads(), data, prior, means, precision,
                          intercept, weights, scores)
    return scores


def write_maps(atlas, coords, adjusted, mixture, out, first, stop):
    if not enabled("maps") or not library():
        return False
    args = (atlas.log_priors, coords, atlas.lower_background, atlas.upper_background)
    params = mixture.parameters()
    if not (compatible(*args) and standard(adjusted, *params)
            and len(coords) == len(adjusted) == out.shape[0]*out.shape[1]*(stop-first)
            and out.ndim == 4 and out.shape[-1] == 6 and 0 <= first < stop <= out.shape[2]
            and out.dtype == np.float32 and out.flags.c_contiguous and out.flags.writeable):
        return False
    library().native_maps(*atlas.shape, len(coords), get_num_threads(), out.shape[2],
                          first, stop-first, *args, adjusted, *params[1:], out)
    return True
