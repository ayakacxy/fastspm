"""Numba kernels for two-pass tetrahedral deformation inversion and extrapolation."""

import math

from numba import njit, prange
import numpy as np

# Corner index = x + 2*y + 4*z. Each tiling uses a central tetrahedron
# and four corner tetrahedra. The second pass switches every diagonal.
_CORNERS = np.array([(i & 1, (i >> 1) & 1, i >> 2) for i in range(8)])
_TETS = np.array([
    [[0, 5, 1, 3], [0, 5, 6, 4], [0, 2, 6, 3], [0, 5, 3, 6], [7, 3, 6, 5]],
    [[1, 4, 0, 2], [1, 4, 7, 5], [1, 7, 3, 2], [1, 4, 2, 7], [6, 2, 7, 4]],
])


@njit(cache=True, inline="always")
def _det(a, b, c, d, e, f, g, h, i):
    return a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g)



@njit(cache=True)
def _locate(vertices, pattern, x, y, z, out, world, i, j, k, second):
    """Map a target lattice point back through a deformed tetrahedron."""
    point = np.empty(3)
    for t in range(5):
        a, b, c, d = _TETS[pattern, t]
        px, py, pz = vertices[a]
        bx, by, bz = vertices[b, 0]-px, vertices[b, 1]-py, vertices[b, 2]-pz
        cx, cy, cz = vertices[c, 0]-px, vertices[c, 1]-py, vertices[c, 2]-pz
        dx, dy, dz = vertices[d, 0]-px, vertices[d, 1]-py, vertices[d, 2]-pz
        det = _det(bx, by, bz, cx, cy, cz, dx, dy, dz)
        if abs(det) < 1e-15:
            continue
        rx, ry, rz = x-px, y-py, z-pz
        u = _det(rx, ry, rz, cx, cy, cz, dx, dy, dz) / det
        if u < -1e-9 or u > 1.000000001:
            continue
        v = _det(bx, by, bz, rx, ry, rz, dx, dy, dz) / det
        if v < -1e-9 or u+v > 1.000000001:
            continue
        w = _det(bx, by, bz, cx, cy, cz, rx, ry, rz) / det
        if w < -1e-9 or u+v+w > 1.000000001:
            continue
        for axis in range(3):
            point[axis] = ((1-u-v-w)*_CORNERS[a, axis] + u*_CORNERS[b, axis]
                         + v*_CORNERS[c, axis] + w*_CORNERS[d, axis])
        for a in range(3):
            value = (world[a, 0]*(i+point[0]) + world[a, 1]*(j+point[1])
                     + world[a, 2]*(k+point[2]) + world[a, 3])
            if second:
                value = .5*(value + out[x, y, z, a])
            out[x, y, z, a] = value



@njit(cache=True, parallel=True)
def _to_voxels(field, matrix):
    nx, ny, nz = field.shape[:3]
    grid = np.empty((nz, ny, nx, 3), dtype=np.float32)
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x, y, z = field[i, j, k]
                for a in range(3):
                    grid[k, j, i, a] = matrix[a, 0]*x + matrix[a, 1]*y + matrix[a, 2]*z + matrix[a, 3]
    return grid



@njit(cache=True, parallel=True)
def _rasterize(grid, shape, world):
    """Assign disjoint template slabs to workers, preserving source order within each."""
    nz, ny, nx = grid.shape[:3]
    tx, ty, tz = shape
    out = np.full((tx, ty, tz, 3), np.nan, dtype=np.float32)
    # Prefer an axis nearly constant along the innermost source scanline.
    # This choice affects work distribution only. Exact bounds below also
    # cover folds and the extra vertices shared between adjacent rows.
    delta = np.abs(grid[nz//2, ny//2, -1] - grid[nz//2, ny//2, 0])
    axis = np.argmin(delta)
    length = shape[axis]
    low = np.empty((nz, ny))
    high = np.empty((nz, ny))
    for row in prange(nz*ny):
        k, j = row // ny, row % ny
        lo, hi = math.inf, -math.inf
        for i in range(nx):
            val = grid[k,j,i,axis]
            lo = min(lo, val)
            hi = max(hi, val)
        low[k,j], high[k,j] = lo, hi

    slabs = min(length, 10)
    for part in prange(slabs):
        start = np.int64(part) * length // slabs
        stop = (np.int64(part)+1) * length // slabs - 1
        xlo, xhi = (start, stop) if axis == 0 else (0, tx-1)
        ylo, yhi = (start, stop) if axis == 1 else (0, ty-1)
        zlo, zhi = (start, stop) if axis == 2 else (0, tz-1)
        vertices = np.empty((8, 3))
        for p in range(2):
            for k in range(nz-1):
                for j in range(ny-1):
                    if min(low[k,j], low[k+1,j], low[k,j+1], low[k+1,j+1]) > stop:
                        continue
                    if max(high[k,j], high[k+1,j], high[k,j+1], high[k+1,j+1]) < start:
                        continue
                    for i in range(nx-1):
                        xmin = ymin = zmin = math.inf
                        xmax = ymax = zmax = -math.inf
                        for n in range(8):
                            x, y, z = grid[k+(n>>2), j+((n>>1)&1), i+(n&1)]
                            vertices[n, 0], vertices[n, 1], vertices[n, 2] = x, y, z
                            xmin, xmax = min(xmin, x), max(xmax, x)
                            ymin, ymax = min(ymin, y), max(ymax, y)
                            zmin, zmax = min(zmin, z), max(zmax, z)
                        x0, x1 = max(xlo, math.ceil(xmin)), min(xhi, math.floor(xmax))
                        y0, y1 = max(ylo, math.ceil(ymin)), min(yhi, math.floor(ymax))
                        z0, z1 = max(zlo, math.ceil(zmin)), min(zhi, math.floor(zmax))
                        if x0 > x1 or y0 > y1 or z0 > z1:
                            continue
                        parity = 1 - ((i+j+k) & 1)
                        for xx in range(x0, x1+1):
                            for yy in range(y0, y1+1):
                                for zz in range(z0, z1+1):
                                    _locate(vertices, parity ^ p, xx, yy, zz, out, world, i, j, k, p)
    return out



@njit(cache=True, inline="always")
def _membrane_plane(field, mask, rhs, weights, ridge, diagonal, residual, i, nx, ny, nz, nc, j_start, k_start, step):
    l, r = max(i - 1, 0), min(i + 1, nx - 1)
    for j in range(j_start, ny, step):
        b, f = max(j - 1, 0), min(j + 1, ny - 1)
        for k in range(k_start, nz, step):
            lo, hi = max(k - 1, 0), min(k + 1, nz - 1)
            h = mask[i, j, k, 0]
            for c in range(nc):
                u = np.float64(field[i, j, k, c])
                reg = (ridge * u
                       - weights[0] * ((field[l, j, k, c] - u) + (field[r, j, k, c] - u))
                       - weights[1] * ((field[i, b, k, c] - u) + (field[i, f, k, c] - u))
                       - weights[2] * ((field[i, j, lo, c] - u) + (field[i, j, hi, c] - u)))
                if residual:
                    rhs[i, j, k, c] -= np.float32(reg) + h * field[i, j, k, c]
                else:
                    data = h * 1.000001
                    field[i, j, k, c] = u + (rhs[i, j, k, c] - reg - data * u) / (diagonal + data)



@njit(cache=True)
def _membrane_sweep_serial(field, mask, rhs, weights, ridge, diagonal, residual):
    nx, ny, nz, nc = field.shape
    for colour in range(1 if residual else 27):
        step = 1 if residual else 3
        i_start, j_start, k_start = (0, 0, 0) if residual else (colour % 3, (colour // 3) % 3, colour // 9)
        for i in range(i_start, nx, step):
            _membrane_plane(field, mask, rhs, weights, ridge, diagonal, residual,
                            i, nx, ny, nz, nc, j_start, k_start, step)



@njit(cache=True, parallel=True)
def _membrane_sweep_parallel(field, mask, rhs, weights, ridge, diagonal, residual):
    nx, ny, nz, nc = field.shape
    if residual:
        for i in prange(nx):
            _membrane_plane(field, mask, rhs, weights, ridge, diagonal, True,
                            i, nx, ny, nz, nc, 0, 0, 1)
    else:
        for colour in range(27):
            i_start, j_start, k_start = colour % 3, (colour // 3) % 3, colour // 9
            count_i = (nx - i_start + 2) // 3
            for idx in prange(count_i):
                i = i_start + 3 * idx
                _membrane_plane(field, mask, rhs, weights, ridge, diagonal, False,
                                i, nx, ny, nz, nc, j_start, k_start, 3)



@njit(cache=True)
def _affine_sums(field, valid):
    xx = np.zeros((4, 4))
    xy = np.zeros((4, 3))
    for i in range(field.shape[0]):
        for j in range(field.shape[1]):
            for k in range(field.shape[2]):
                if valid[i, j, k]:
                    point = (i, j, k, 1)
                    for a in range(4):
                        for b in range(4):
                            xx[a,b] += point[a]*point[b]
                        for b in range(3):
                            xy[a,b] += point[a]*field[i,j,k,b]
    return xx, xy

