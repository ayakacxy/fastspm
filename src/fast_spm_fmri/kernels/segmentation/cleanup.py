"""Numba kernels for MRF tissue smoothing and morphological brain cleanup."""

from numba import njit, prange
import numpy as np


@njit(cache=True, parallel=True)
def _sweep(p, q, weight, parity, dirty, first):
    nx, ny, nz = p.shape[:3]
    changed = 0
    for x in prange(nx):
        i = np.int64(x)
        e = np.empty(6, np.float32)
        for j in range(ny):
            for k in range((i+j+parity) % 2, nz, 2):
                # Each sweep reads only opposite-colour neighbours. When
                # none changed since this voxel was last visited, its
                # deterministic, quantized posterior is already current.
                if not first and not (
                    (k and dirty[i,j,k-1]) or (k+1 < nz and dirty[i,j,k+1])
                    or (j and dirty[i,j-1,k]) or (j+1 < ny and dirty[i,j+1,k])
                    or (i and dirty[i-1,j,k]) or (i+1 < nx and dirty[i+1,j,k])
                ):
                    dirty[i,j,k] = False
                    continue
                peak = 0.
                for c in range(6):
                    a = np.float32(0)
                    if k:
                        a += q[i,j,k-1,c]*weight[2]
                    if k+1 < nz:
                        a += q[i,j,k+1,c]*weight[2]
                    if j:
                        a += q[i,j-1,k,c]*weight[1]
                    if j+1 < ny:
                        a += q[i,j+1,k,c]*weight[1]
                    if i:
                        a += q[i-1,j,k,c]*weight[0]
                    if i+1 < nx:
                        a += q[i+1,j,k,c]*weight[0]
                    e[c] = a / 1530.
                    peak = max(peak, e[c])
                total = 0.
                for c in range(6):
                    e[c] = np.exp(e[c]-peak)*p[i,j,k,c]
                    total += e[c]
                different = False
                scale = 255./total if total else 0.
                for c in range(6):
                    v = int(e[c]*scale+.5)
                    different |= q[i,j,k,c] != v
                    q[i,j,k,c] = v
                dirty[i,j,k] = different
                changed += int(different)
    return changed



@njit(cache=True, parallel=True)
def _grow(b, tissue, tmp, buf, level):
    # Integer separable [3,4,3]/10. Only z is renormalised at the edges.
    nx, ny, nz = b.shape
    for x in prange(nx):
        i = np.int64(x)
        for j in range(ny):
            for k in range(nz):
                buf[i, j, k] = tissue[i, j, k] if b[i, j, k] > level else 0
    changed = 0
    # Fuse X, Y, and Z passes per x-slice so intermediate 2D planes stay in L2 cache.
    for x in prange(nx):
        i = np.int64(x)
        plane_x = np.empty((ny, nz), np.int16)
        plane_y = np.empty((ny, nz), np.int16)
        has_prev = i > 0
        has_next = i + 1 < nx
        for j in range(ny):
            for k in range(nz):
                v = 4 * buf[i, j, k]
                if has_prev:
                    v += 3 * buf[i - 1, j, k]
                if has_next:
                    v += 3 * buf[i + 1, j, k]
                plane_x[j, k] = v
        for j in range(ny):
            has_jm = j > 0
            has_jp = j + 1 < ny
            for k in range(nz):
                v = 4 * plane_x[j, k]
                if has_jm:
                    v += 3 * plane_x[j - 1, k]
                if has_jp:
                    v += 3 * plane_x[j + 1, k]
                plane_y[j, k] = v
        local_changed = 0
        for j in range(ny):
            for k in range(nz):
                v = 4 * plane_y[j, k]
                d = 400
                if k:
                    v += 3 * plane_y[j, k - 1]
                    d += 300
                if k + 1 < nz:
                    v += 3 * plane_y[j, k + 1]
                    d += 300
                new = (v + d // 2) // d
                local_changed += int((new > level) != (b[i, j, k] > level))
                b[i, j, k] = new
        changed += local_changed
    return changed



@njit(cache=True, parallel=True)
def _finish(q, brain, csf):
    for i in prange(q.shape[0]):
        for j in range(q.shape[1]):
            for k in range(q.shape[2]):
                v = q[i,j,k]
                if brain[i,j,k] < 13 or v[0]+v[1] < 13:
                    v[0] = v[1] = 0
                if csf[i,j,k] < 13 or v[0]+v[1]+v[2] < 13:
                    v[2] = 0
                total = v.sum()
                if total:
                    for c in range(6):
                        v[c] = int(v[c]*255./total+.5)

