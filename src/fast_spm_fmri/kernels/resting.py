"""Parallel Numba kernels for resting-state Regional Homogeneity (Kendall's W)."""

from numba import njit, prange
import numpy as np


@njit(cache=True, parallel=True)
def _compute_ranks_and_scatter(bold_4d, brain_mask):
    """Identify non-constant masked voxels and compute 1..T ranks directly into (X+2, Y+2, Z+2, T)."""
    nx, ny, nz, t = bold_4d.shape
    padded = np.zeros((nx + 2, ny + 2, nz + 2, t), dtype=np.float32)
    valid = np.zeros((nx + 2, ny + 2, nz + 2), dtype=np.int16)
    for x in prange(nx):
        row = np.empty(t, dtype=np.float64)
        for y in range(ny):
            for z in range(nz):
                if not brain_mask[x, y, z]:
                    continue
                vmin = bold_4d[x, y, z, 0]
                vmax = vmin
                for ti in range(t):
                    val = bold_4d[x, y, z, ti]
                    row[ti] = val
                    if val < vmin:
                        vmin = val
                    if val > vmax:
                        vmax = val
                if vmax - vmin <= 1e-12:
                    continue
                valid[x + 1, y + 1, z + 1] = 1
                order = np.argsort(row)
                for rank_idx in range(t):
                    padded[x + 1, y + 1, z + 1, order[rank_idx]] = np.float32(rank_idx + 1)
    return padded, valid


@njit(cache=True, parallel=True)
def _reho_separable27_parallel(padded, valid):
    """Parallel separable 3x3x3 box sum + Kendall's W (contiguous memory access, 6 adds vs 27)."""
    nx = valid.shape[0] - 2
    ny = valid.shape[1] - 2
    nz = valid.shape[2] - 2
    t = padded.shape[3]
    t3_minus_t = float(t) * float(t) * float(t) - float(t)

    # Pass 1: sum along X (parallel over x)
    sx = np.empty((nx, ny + 2, nz + 2, t), dtype=np.float32)
    kx = np.empty((nx, ny + 2, nz + 2), dtype=np.int16)
    for x in prange(nx):
        for y in range(ny + 2):
            for z in range(nz + 2):
                c = valid[x, y, z] + valid[x + 1, y, z] + valid[x + 2, y, z]
                kx[x, y, z] = c
                if c > 0:
                    for ti in range(t):
                        sx[x, y, z, ti] = padded[x, y, z, ti] + padded[x + 1, y, z, ti] + padded[x + 2, y, z, ti]
                else:
                    for ti in range(t):
                        sx[x, y, z, ti] = 0.0

    # Pass 2: sum along Y and Z fused per x-slab, then compute Kendall's W
    reho_3d = np.zeros((nx, ny, nz), dtype=np.float32)
    for x in prange(nx):
        sy = np.empty((ny, nz + 2, t), dtype=np.float32)
        ky = np.empty((ny, nz + 2), dtype=np.int16)
        for y in range(ny):
            for z in range(nz + 2):
                c = kx[x, y, z] + kx[x, y + 1, z] + kx[x, y + 2, z]
                ky[y, z] = c
                if c > 0:
                    for ti in range(t):
                        sy[y, z, ti] = sx[x, y, z, ti] + sx[x, y + 1, z, ti] + sx[x, y + 2, z, ti]
                else:
                    for ti in range(t):
                        sy[y, z, ti] = 0.0
        for y in range(ny):
            for z in range(nz):
                if valid[x + 1, y + 1, z + 1] == 0:
                    continue
                k = ky[y, z] + ky[y, z + 1] + ky[y, z + 2]
                if k >= 2:
                    mean_r = float(k) * (t + 1.0) * 0.5
                    s_val = 0.0
                    for ti in range(t):
                        r_t = float(sy[y, z, ti]) + float(sy[y, z + 1, ti]) + float(sy[y, z + 2, ti])
                        d = r_t - mean_r
                        s_val += d * d
                    w = 12.0 * s_val / (float(k) * float(k) * t3_minus_t)
                    if w < 0.0:
                        w = 0.0
                    elif w > 1.0:
                        w = 1.0
                    reho_3d[x, y, z] = np.float32(w)
    return reho_3d


@njit(cache=True, parallel=True)
def _reho_general_parallel(padded, valid, offsets):
    """Parallel Kendall's W for 7- or 19-neighbor stencils."""
    nx = valid.shape[0] - 2
    ny = valid.shape[1] - 2
    nz = valid.shape[2] - 2
    t = padded.shape[3]
    n_off = offsets.shape[0]
    t3_minus_t = float(t) * float(t) * float(t) - float(t)
    reho_3d = np.zeros((nx, ny, nz), dtype=np.float32)
    for x in prange(nx):
        r_sum = np.empty(t, dtype=np.float64)
        for y in range(ny):
            for z in range(nz):
                if valid[x + 1, y + 1, z + 1] == 0:
                    continue
                for ti in range(t):
                    r_sum[ti] = 0.0
                k = 0
                for oi in range(n_off):
                    xx = x + 1 + offsets[oi, 0]
                    yy = y + 1 + offsets[oi, 1]
                    zz = z + 1 + offsets[oi, 2]
                    if valid[xx, yy, zz] != 0:
                        k += 1
                        for ti in range(t):
                            r_sum[ti] += padded[xx, yy, zz, ti]
                if k >= 2:
                    mean_r = float(k) * (t + 1.0) * 0.5
                    s_val = 0.0
                    for ti in range(t):
                        d = r_sum[ti] - mean_r
                        s_val += d * d
                    w = 12.0 * s_val / (float(k) * float(k) * t3_minus_t)
                    if w < 0.0:
                        w = 0.0
                    elif w > 1.0:
                        w = 1.0
                    reho_3d[x, y, z] = np.float32(w)
    return reho_3d
