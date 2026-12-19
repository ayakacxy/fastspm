"""Numba kernels for SPM-aligned rigid-body motion estimation and reslicing."""

import math

from numba import njit, prange
import numpy as np

from .bspline import (
    _cc_mirror_1d_known,
    _spline4_filter_parameters,
    mirror_idx,
    sample_point_d4,
)

_TINY = 5e-2


@njit(cache=True, parallel=True, fastmath=False)
def _quadratic_prefilter_axis(volume):
    """Filter the last contiguous or strided axis with a mirrored quadratic pole."""
    dim0, dim1, length = volume.shape
    pole = np.sqrt(8.0) - 3.0
    gain = (1.0 - pole) * (1.0 - 1.0 / pole)
    factor = pole / (pole * pole - 1.0)
    start = int(math.ceil(-30.0 / math.log(abs(pole))))
    for index in prange(dim0 * dim1):
        line = volume[index // dim1, index % dim1]
        for i in range(length):
            line[i] *= gain
        line[0] = _cc_mirror_1d_known(line, length, pole, start)
        for i in range(1, length):
            line[i] += pole * line[i - 1]
        line[length - 1] = factor * (pole * line[length - 2] + line[length - 1])
        for i in range(length - 2, -1, -1):
            line[i] = pole * (line[i + 1] - line[i])



@njit(inline="always", fastmath=False)
def _prefilter_d2_line(line, length, pole, gain, factor, start):
    for i in range(length):
        line[i] *= gain
    line[0] = _cc_mirror_1d_known(line, length, pole, start)
    for i in range(1, length):
        line[i] += pole * line[i - 1]
    line[length - 1] = factor * (pole * line[length - 2] + line[length - 1])
    for i in range(length - 2, -1, -1):
        line[i] = pole * (line[i + 1] - line[i])



@njit(inline="always", fastmath=False)
def _convolve_1d_no_norm(src, dst, length, kernel):
    ksize = kernel.size
    if ksize == 1:
        k0 = kernel[0]
        if k0 == 1.0:
            for p in range(length):
                dst[p] = src[p]
        else:
            for p in range(length):
                dst[p] = src[p] * k0
        return
    radius = ksize // 2
    for p in range(length):
        total = 0.0
        start = max(0, p + radius - length + 1)
        stop = min(ksize, p + radius + 1)
        for k in range(start, stop):
            total += src[p + radius - k] * kernel[k]
        dst[p] = total



@njit(inline="always", fastmath=False)
def _convolve_1d_norm(src, dst, length, kernel):
    ksize = kernel.size
    if ksize == 1:
        for p in range(length):
            dst[p] = src[p]
        return
    radius = ksize // 2
    for p in range(length):
        total = 0.0
        weights = 0.0
        start = max(0, p + radius - length + 1)
        stop = min(ksize, p + radius + 1)
        for k in range(start, stop):
            w = kernel[k]
            total += src[p + radius - k] * w
            weights += w
        dst[p] = total / weights if weights > 0.0 else total



@njit(inline="always")
def _frame_range(worker, workers, start, stop):
    """Contiguous static partitions keep reductions stable and kernels cacheable."""
    width, extra = divmod(stop - start, workers)
    lo = start + worker * width + min(worker, extra)
    return lo, lo + width + int(worker < extra)



@njit(cache=True, parallel=True, fastmath=False)
def _estimate_coefficients_stack_d2(volumes_xyz, coeff_stack_zyx, kx, ky, kz, n_threads):
    """Precompute quadratic B-spline coefficients + separable smoothing across frames in parallel."""
    n_frames, nx, ny, nz = volumes_xyz.shape
    pole = math.sqrt(8.0) - 3.0
    gain = (1.0 - pole) * (1.0 - 1.0 / pole)
    factor = pole / (pole * pole - 1.0)
    start = int(math.ceil(-30.0 / math.log(abs(pole))))
    max_dim = max(nx, max(ny, nz))
    buf_tls = np.empty((n_threads, nx, ny, nz), dtype=np.float64)
    src_tls = np.empty((n_threads, max_dim), dtype=np.float64)
    dst_tls = np.empty((n_threads, max_dim), dtype=np.float64)

    for worker in prange(n_threads):
        tid = np.int64(worker)
        lo, hi = _frame_range(tid, n_threads, 0, n_frames)
        for t in range(lo, hi):
            work = buf_tls[tid]
            sline = src_tls[tid]
            dline = dst_tls[tid]
            out = coeff_stack_zyx[t]

            for x in range(nx):
                for y in range(ny):
                    for z in range(nz):
                        v = volumes_xyz[t, x, y, z]
                        work[x, y, z] = v if math.isfinite(v) else 0.0

            # Prefilter X, Y, Z
            if nx > 1:
                for y in range(ny):
                    for z in range(nz):
                        for x in range(nx):
                            sline[x] = work[x, y, z]
                        _prefilter_d2_line(sline[:nx], nx, pole, gain, factor, start)
                        for x in range(nx):
                            work[x, y, z] = sline[x]
            if ny > 1:
                for x in range(nx):
                    for z in range(nz):
                        for y in range(ny):
                            sline[y] = work[x, y, z]
                        _prefilter_d2_line(sline[:ny], ny, pole, gain, factor, start)
                        for y in range(ny):
                            work[x, y, z] = sline[y]
            if nz > 1:
                for x in range(nx):
                    for y in range(ny):
                        _prefilter_d2_line(work[x, y, :], nz, pole, gain, factor, start)

            # Smooth X
            if kx.size > 1 or kx[0] != 1.0:
                for y in range(ny):
                    for z in range(nz):
                        for x in range(nx):
                            sline[x] = work[x, y, z]
                        _convolve_1d_no_norm(sline[:nx], dline[:nx], nx, kx)
                        for x in range(nx):
                            work[x, y, z] = dline[x]
            # Smooth Y
            if ky.size > 1 or ky[0] != 1.0:
                for x in range(nx):
                    for z in range(nz):
                        for y in range(ny):
                            sline[y] = work[x, y, z]
                        _convolve_1d_no_norm(sline[:ny], dline[:ny], ny, ky)
                        for y in range(ny):
                            work[x, y, z] = dline[y]
            # Smooth Z (normalized) and transpose to (nz, ny, nx)
            if kz.size > 1:
                for x in range(nx):
                    for y in range(ny):
                        _convolve_1d_norm(work[x, y, :], dline[:nz], nz, kz)
                        for z in range(nz):
                            out[z, y, x] = dline[z]
            else:
                for x in range(nx):
                    for y in range(ny):
                        for z in range(nz):
                            out[z, y, x] = work[x, y, z]



@njit(inline="always")
def _quadratic_weights(coordinate):
    center = int(math.floor(coordinate + 0.5))
    offset = coordinate - center
    left, right = 0.5 - offset, 0.5 + offset
    return (
        center - 1,
        0.5 * left * left, 0.75 - offset * offset, 0.5 * right * right,
        -left, -2.0 * offset, right,
    )



@njit(inline="always")
def _sample_padded_d2(c, x, y, z):
    # A one-voxel reflected halo maps the left tap to the unshifted center.
    ix, a, b, d, _, _, _ = _quadratic_weights(x)
    iy, e, f, g, _, _, _ = _quadratic_weights(y)
    iz, h, m, n, _, _, _ = _quadratic_weights(z)
    start = ((iz + 1) * c.shape[1] + iy + 1) * c.shape[2] + ix + 1
    result = 0.
    for k in range(3):
        base = start + k * c.shape[1] * c.shape[2]
        plane = 0.
        for j in range(3):
            pos = base + j * c.shape[2]
            row = c.flat[pos]*a + c.flat[pos+1]*b + c.flat[pos+2]*d
            plane += row * (e if j == 0 else f if j == 1 else g)
        result += plane * (h if k == 0 else m if k == 1 else n)
    return result



@njit(inline="always", fastmath=False)
def _sample_point_d2(coefficients, nx, ny, nz, rx, ry, rz):
    ix, wx0, wx1, wx2, _, _, _ = _quadratic_weights(rx)
    iy, wy0, wy1, wy2, _, _, _ = _quadratic_weights(ry)
    iz, wz0, wz1, wz2, _, _, _ = _quadratic_weights(rz)
    # Valid coordinates are at most _TINY outside the image. The three
    # taps can therefore cross an edge by at most one voxel.
    x0, x1, x2 = _quadratic_indices(ix, nx)
    y0, y1, y2 = _quadratic_indices(iy, ny)
    z0, z1, z2 = _quadratic_indices(iz, nz)
    value = 0.0
    for z in range(3):
        mz = z0 if z == 0 else (z1 if z == 1 else z2)
        wz = wz0 if z == 0 else (wz1 if z == 1 else wz2)
        plane = 0.0
        for y in range(3):
            my = y0 if y == 0 else (y1 if y == 1 else y2)
            wy = wy0 if y == 0 else (wy1 if y == 1 else wy2)
            row = (coefficients[mz, my, x0] * wx0 + coefficients[mz, my, x1] * wx1
                   + coefficients[mz, my, x2] * wx2)
            plane += row * wy
        value += plane * wz
    return value



@njit(inline="always")
def _quadratic_indices(start, size):
    if size == 1:
        return 0, 0, 0
    return abs(start), start + 1, size - 1 - abs(size - 3 - start)



@njit(cache=True, parallel=True, fastmath=False)
def _sample_quadratic(coefficients, points, gradient):
    nz, ny, nx = coefficients.shape
    values = np.empty(points.shape[0], dtype=np.float64)
    gradients = np.empty((points.shape[0], 3), dtype=np.float64)
    for i in prange(points.shape[0]):
        ix, wx0, wx1, wx2, dx0, dx1, dx2 = _quadratic_weights(points[i, 0] - 1.0)
        iy, wy0, wy1, wy2, dy0, dy1, dy2 = _quadratic_weights(points[i, 1] - 1.0)
        iz, wz0, wz1, wz2, dz0, dz1, dz2 = _quadratic_weights(points[i, 2] - 1.0)
        ix0 = mirror_idx(ix, nx)
        ix1 = mirror_idx(ix + 1, nx)
        ix2 = mirror_idx(ix + 2, nx)
        value = gx = gy = gz = 0.0
        for z in range(3):
            mz = mirror_idx(iz + z, nz)
            wz = wz0 if z == 0 else (wz1 if z == 1 else wz2)
            dz = dz0 if z == 0 else (dz1 if z == 1 else dz2)
            plane = plane_dx = plane_dy = 0.0
            for y in range(3):
                my = mirror_idx(iy + y, ny)
                wy = wy0 if y == 0 else (wy1 if y == 1 else wy2)
                dy = dy0 if y == 0 else (dy1 if y == 1 else dy2)
                s0 = coefficients[mz, my, ix0]
                s1 = coefficients[mz, my, ix1]
                s2 = coefficients[mz, my, ix2]
                row = s0 * wx0 + s1 * wx1 + s2 * wx2
                plane += row * wy
                if gradient:
                    row_dx = s0 * dx0 + s1 * dx1 + s2 * dx2
                    plane_dx += row_dx * wy
                    plane_dy += row * dy
            value += plane * wz
            if gradient:
                gx += plane_dx * wz
                gy += plane_dy * wz
                gz += plane * dz
        values[i] = value
        if gradient:
            gradients[i, 0] = gx
            gradients[i, 1] = gy
            gradients[i, 2] = gz
    return values, gradients



@njit(inline="always", fastmath=False)
def _solve_linear_inplace(A, b, M_buf, rhs_buf, x_out):
    """Small dense linear system solve (k <= 6) with zero heap allocations."""
    k = b.size
    for r in range(k):
        rhs_buf[r] = b[r]
        for c in range(k):
            M_buf[r, c] = A[r, c]
    for col in range(k):
        piv = col
        best = abs(M_buf[col, col])
        for r in range(col + 1, k):
            v = abs(M_buf[r, col])
            if v > best:
                best = v
                piv = r
        if piv != col:
            for c in range(col, k):
                tmp = M_buf[col, c]
                M_buf[col, c] = M_buf[piv, c]
                M_buf[piv, c] = tmp
            tmp = rhs_buf[col]
            rhs_buf[col] = rhs_buf[piv]
            rhs_buf[piv] = tmp
        inv_diag = 1.0 / M_buf[col, col]
        for r in range(col + 1, k):
            fac = M_buf[r, col] * inv_diag
            for c in range(col, k):
                M_buf[r, c] -= fac * M_buf[col, c]
            rhs_buf[r] -= fac * rhs_buf[col]
    for r in range(k - 1, -1, -1):
        s = rhs_buf[r]
        for c in range(r + 1, k):
            s -= M_buf[r, c] * x_out[c]
        x_out[r] = s / M_buf[r, r]



@njit(inline="always", fastmath=False)
def _inv_4x4_mul(cur_affine, ref_affine, out_T):
    """Compute out_T = inv(cur_affine) @ ref_affine without heap allocations."""
    a00, a01, a02 = cur_affine[0, 0], cur_affine[0, 1], cur_affine[0, 2]
    a10, a11, a12 = cur_affine[1, 0], cur_affine[1, 1], cur_affine[1, 2]
    a20, a21, a22 = cur_affine[2, 0], cur_affine[2, 1], cur_affine[2, 2]

    c00 = a11 * a22 - a12 * a21
    c01 = a12 * a20 - a10 * a22
    c02 = a10 * a21 - a11 * a20
    c10 = a02 * a21 - a01 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a01 * a20 - a00 * a21
    c20 = a01 * a12 - a02 * a11
    c21 = a02 * a10 - a00 * a12
    c22 = a00 * a11 - a01 * a10

    inv_det = 1.0 / (a00 * c00 + a01 * c01 + a02 * c02)
    i00, i01, i02 = c00 * inv_det, c10 * inv_det, c20 * inv_det
    i10, i11, i12 = c01 * inv_det, c11 * inv_det, c21 * inv_det
    i20, i21, i22 = c02 * inv_det, c12 * inv_det, c22 * inv_det
    t0, t1, t2 = cur_affine[0, 3], cur_affine[1, 3], cur_affine[2, 3]
    i03 = -(i00 * t0 + i01 * t1 + i02 * t2)
    i13 = -(i10 * t0 + i11 * t1 + i12 * t2)
    i23 = -(i20 * t0 + i21 * t1 + i22 * t2)

    for c in range(4):
        r0, r1, r2 = ref_affine[0, c], ref_affine[1, c], ref_affine[2, c]
        out_T[0, c] = i00 * r0 + i01 * r1 + i02 * r2 + (i03 if c == 3 else 0.0)
        out_T[1, c] = i10 * r0 + i11 * r1 + i12 * r2 + (i13 if c == 3 else 0.0)
        out_T[2, c] = i20 * r0 + i21 * r1 + i22 * r2 + (i23 if c == 3 else 0.0)



@njit(inline="always", fastmath=False)
def _left_mul_inv_rigid_inplace(params, cur_affine, tmp_affine):
    """Update cur_affine = inv(rigid(params)) @ cur_affine in-place."""
    p0, p1, p2, p3, p4, p5 = params[0], params[1], params[2], params[3], params[4], params[5]
    ca = math.cos(p3); sa = math.sin(p3)
    cb = math.cos(p4); sb = math.sin(p4)
    cc = math.cos(p5); sc = math.sin(p5)
    r00 = cb * cc
    r01 = cb * sc
    r02 = sb
    r10 = -sa * sb * cc - ca * sc
    r11 = -sa * sb * sc + ca * cc
    r12 = sa * cb
    r20 = -ca * sb * cc + sa * sc
    r21 = -ca * sb * sc - sa * cc
    r22 = ca * cb

    i03 = -(r00 * p0 + r10 * p1 + r20 * p2)
    i13 = -(r01 * p0 + r11 * p1 + r21 * p2)
    i23 = -(r02 * p0 + r12 * p1 + r22 * p2)

    for c in range(4):
        c0, c1, c2 = cur_affine[0, c], cur_affine[1, c], cur_affine[2, c]
        tmp_affine[0, c] = r00 * c0 + r10 * c1 + r20 * c2 + (i03 if c == 3 else 0.0)
        tmp_affine[1, c] = r01 * c0 + r11 * c1 + r21 * c2 + (i13 if c == 3 else 0.0)
        tmp_affine[2, c] = r02 * c0 + r12 * c1 + r22 * c2 + (i23 if c == 3 else 0.0)
    for r in range(3):
        for c in range(4):
            cur_affine[r, c] = tmp_affine[r, c]



@njit(cache=True, nogil=True, fastmath=False)
def _fit_one_frame(coefficients, cur_affine, reference_affine, points, values,
                       design, normal, active, interpolation, second_pass,
                       obs_buf, idx_buf, T_buf, M_buf, rhs_buf, delta_buf, grad_rhs, params_buf, tmp_aff):
    nz, ny, nx = coefficients.shape
    n_pts = points.shape[0]
    k = active.size
    previous_error = np.inf
    first_error = 1.0
    scale = 1.0

    padded = np.empty((0, 0, 0))
    if interpolation == 2:
        padded = np.empty((nz+2, ny+2, nx+2))
        for z in range(nz+2):
            for y in range(ny+2):
                line = coefficients[mirror_idx(z-1, nz), mirror_idx(y-1, ny)]
                padded[z, y, 1:nx+1] = line
                padded[z, y, 0] = line[min(1, nx-1)]
                padded[z, y, nx+1] = line[max(nx-2, 0)]

    for iteration in range(128):
        _inv_4x4_mul(cur_affine, reference_affine, T_buf)
        T00, T01, T02, T03 = T_buf[0, 0], T_buf[0, 1], T_buf[0, 2], T_buf[0, 3]
        T10, T11, T12, T13 = T_buf[1, 0], T_buf[1, 1], T_buf[1, 2], T_buf[1, 3]
        T20, T21, T22, T23 = T_buf[2, 0], T_buf[2, 1], T_buf[2, 2], T_buf[2, 3]

        n_valid = 0
        s_bo = 0.0
        s_bb = 0.0
        if interpolation == 2:
            for i in range(n_pts):
                px, py, pz = points[i, 0], points[i, 1], points[i, 2]
                mx = T00 * px + T01 * py + T02 * pz + T03
                my = T10 * px + T11 * py + T12 * pz + T13
                mz = T20 * px + T21 * py + T22 * pz + T23
                idx_buf[i] = 0
                if 1.0 <= mx <= nx and 1.0 <= my <= ny and 1.0 <= mz <= nz:
                    obs = _sample_padded_d2(padded, mx - 1.0, my - 1.0, mz - 1.0)
                    obs_buf[i] = obs
                    idx_buf[i] = 1
                    n_valid += 1
                    b_val = values[i]
                    s_bo += b_val * obs
                    s_bb += b_val * b_val
        else:
            for i in range(n_pts):
                px, py, pz = points[i, 0], points[i, 1], points[i, 2]
                mx = T00 * px + T01 * py + T02 * pz + T03
                my = T10 * px + T11 * py + T12 * pz + T13
                mz = T20 * px + T21 * py + T22 * pz + T23
                idx_buf[i] = 0
                if 1.0 <= mx <= nx and 1.0 <= my <= ny and 1.0 <= mz <= nz:
                    obs = sample_point_d4(coefficients, nx, ny, nz, mx - 1.0, my - 1.0, mz - 1.0)
                    obs_buf[i] = obs
                    idx_buf[i] = 1
                    n_valid += 1
                    b_val = values[i]
                    s_bo += b_val * obs
                    s_bb += b_val * b_val

        if n_valid < 32:
            return scale, -1
        if s_bb == 0.0:
            return scale, -2

        scale = s_bo / s_bb
        for p in range(k):
            grad_rhs[p] = 0.0
        err_sum = 0.0
        if k == 6:
            # Keep the six rigid components in registers, in sample order.
            g0 = g1 = g2 = g3 = g4 = g5 = 0.
            for i in range(n_pts):
                if not idx_buf[i]:
                    continue
                res = values[i] - obs_buf[i] * scale
                err_sum += res * res
                g0 += design[i, 0] * res
                g1 += design[i, 1] * res
                g2 += design[i, 2] * res
                g3 += design[i, 3] * res
                g4 += design[i, 4] * res
                g5 += design[i, 5] * res
            grad_rhs[0], grad_rhs[1], grad_rhs[2] = g0, g1, g2
            grad_rhs[3], grad_rhs[4], grad_rhs[5] = g3, g4, g5
        else:
            for i in range(n_pts):
                if not idx_buf[i]:
                    continue
                res = values[i] - obs_buf[i] * scale
                err_sum += res * res
                for p in range(k):
                    grad_rhs[p] += design[i, p] * res

        _solve_linear_inplace(normal, grad_rhs, M_buf, rhs_buf, delta_buf)
        for p in range(6):
            params_buf[p] = 0.0
        for p in range(k):
            params_buf[active[p]] = delta_buf[p]
        _left_mul_inv_rigid_inplace(params_buf, cur_affine, tmp_aff)

        error = err_sum / n_valid
        if error == 0.0:
            break
        if iteration == 0:
            first_error = error
        else:
            improvement = previous_error - error
            if not second_pass:
                improvement = abs(improvement)
            if improvement / first_error < 1e-7:
                break
        previous_error = error

    return scale, 0



@njit(cache=True, parallel=True, fastmath=False)
def _accumulate_mean_d2(coeff_stack, sampled, scales, points, values, gradient, n_threads, padded=False):
    """Accumulate aligned values and gradients frame-by-frame in parallel (L2 cache friendly)."""
    n_frames = sampled.shape[0]
    nz, ny, nx = coeff_stack.shape[1], coeff_stack.shape[2], coeff_stack.shape[3]
    if padded:
        nx, ny, nz = nx-2, ny-2, nz-2
    n_pts = points.shape[0]
    tiny = _TINY
    mean_values = np.empty(n_pts, dtype=np.float64)
    mean_gradient = np.empty((n_pts, 3), dtype=np.float64)
    # Each worker owns a tile. Preserve the former frame partitions and the
    # exact order of their partial sums, independent of tile scheduling.
    tile = 4096
    for block in prange((n_pts + tile - 1) // tile):
        start = np.int64(block) * tile
        size = min(tile, n_pts - start)
        counts = np.ones(size, dtype=np.int64)
        c_loc = np.empty(size, dtype=np.int64)
        v_loc = np.empty(size, dtype=np.float64)
        g_loc = np.empty((size, 3), dtype=np.float64)
        for j in range(size):
            i = start + j
            mean_values[i] = values[i]
            for k in range(3):
                mean_gradient[i, k] = gradient[i, k]
        for tid in range(n_threads):
            c_loc.fill(0)
            v_loc.fill(0.)
            g_loc.fill(0.)
            lo, hi = _frame_range(tid, n_threads, 1, n_frames)
            for idx in range(lo, hi):
                T_buf = sampled[idx]
                T00, T01, T02, T03 = T_buf[0, 0], T_buf[0, 1], T_buf[0, 2], T_buf[0, 3]
                T10, T11, T12, T13 = T_buf[1, 0], T_buf[1, 1], T_buf[1, 2], T_buf[1, 3]
                T20, T21, T22, T23 = T_buf[2, 0], T_buf[2, 1], T_buf[2, 2], T_buf[2, 3]
                sc = scales[idx]
                c_vol = coeff_stack[idx]
                for j in range(size):
                    i = start + j
                    px, py, pz = points[i, 0], points[i, 1], points[i, 2]
                    mx = T00 * px + T01 * py + T02 * pz + T03
                    my = T10 * px + T11 * py + T12 * pz + T13
                    mz = T20 * px + T21 * py + T22 * pz + T23
                    if (1.0 - tiny <= mx <= nx + tiny and
                        1.0 - tiny <= my <= ny + tiny and
                        1.0 - tiny <= mz <= nz + tiny):
                        ix, wx0, wx1, wx2, dx0, dx1, dx2 = _quadratic_weights(mx - 1.0)
                        iy, wy0, wy1, wy2, dy0, dy1, dy2 = _quadratic_weights(my - 1.0)
                        iz, wz0, wz1, wz2, dz0, dz1, dz2 = _quadratic_weights(mz - 1.0)
                        if padded:
                            ix0, ix1, ix2 = ix+1, ix+2, ix+3
                        else:
                            ix0 = mirror_idx(ix, nx)
                            ix1 = mirror_idx(ix + 1, nx)
                            ix2 = mirror_idx(ix + 2, nx)
                        val = gx = gy = gz = 0.0
                        for z in range(3):
                            mzz = iz+z+1 if padded else mirror_idx(iz + z, nz)
                            wz = wz0 if z == 0 else (wz1 if z == 1 else wz2)
                            dz = dz0 if z == 0 else (dz1 if z == 1 else dz2)
                            plane = plane_dx = plane_dy = 0.0
                            for y in range(3):
                                myy = iy+y+1 if padded else mirror_idx(iy + y, ny)
                                wy = wy0 if y == 0 else (wy1 if y == 1 else wy2)
                                dy = dy0 if y == 0 else (dy1 if y == 1 else dy2)
                                s0 = c_vol[mzz, myy, ix0]
                                s1 = c_vol[mzz, myy, ix1]
                                s2 = c_vol[mzz, myy, ix2]
                                row = s0 * wx0 + s1 * wx1 + s2 * wx2
                                row_dx = s0 * dx0 + s1 * dx1 + s2 * dx2
                                plane += row * wy
                                plane_dx += row_dx * wy
                                plane_dy += row * dy
                            val += plane * wz
                            gx += plane_dx * wz
                            gy += plane_dy * wz
                            gz += plane * dz
                        c_loc[j] += 1
                        v_loc[j] += val * sc
                        g_loc[j, 0] += gx * sc
                        g_loc[j, 1] += gy * sc
                        g_loc[j, 2] += gz * sc

            for j in range(size):
                i = start + j
                counts[j] += c_loc[j]
                mean_values[i] += v_loc[j]
                for k in range(3):
                    mean_gradient[i, k] += g_loc[j, k]
        for j in range(size):
            i = start + j
            inv_c = 1.0 / counts[j]
            mean_values[i] *= inv_c
            for k in range(3):
                mean_gradient[i, k] *= inv_c
    return mean_values, mean_gradient



@njit(cache=True, parallel=True, fastmath=False)
def _deletion_influence_indexed(augmented, active, inv_normal):
    """Compute leverage row^T @ inv(normal) @ row in parallel without copying subset."""
    n = active.size
    k = augmented.shape[1]
    out = np.empty(n, dtype=np.float64)
    for idx in prange(n):
        i = active[idx]
        acc = 0.0
        for r in range(k):
            s = 0.0
            for c in range(k):
                s += inv_normal[r, c] * augmented[i, c]
            acc += augmented[i, r] * s
        out[idx] = acc
    return out



@njit(cache=True, parallel=True, fastmath=False)
def _gram_subset(augmented, indices):
    """Compute augmented[indices].T @ augmented[indices] in parallel without copying."""
    n = indices.size
    k = augmented.shape[1]
    blocks = min(64, (n + 4095) // 4096)
    partial = np.zeros((blocks, k, k), dtype=np.float64)
    for b in prange(blocks):
        lo = b * n // blocks
        hi = (b + 1) * n // blocks
        for idx in range(lo, hi):
            i = indices[idx]
            for r in range(k):
                vr = augmented[i, r]
                for c in range(r, k):
                    partial[b, r, c] += vr * augmented[i, c]
    out = np.zeros((k, k), dtype=np.float64)
    for r in range(k):
        for c in range(r, k):
            s = 0.0
            for b in range(blocks):
                s += partial[b, r, c]
            out[r, c] = s
            out[c, r] = s
    return out



@njit(inline="always", fastmath=False)
def _prefilter_d4_line(line, length, p0, p1, lam, m_init0, m_init1, fac0, fac1):
    for i in range(length):
        line[i] *= lam
    for kp in range(2):
        pp = p0 if kp == 0 else p1
        m_init = m_init0 if kp == 0 else m_init1
        fac = fac0 if kp == 0 else fac1
        line[0] = _cc_mirror_1d_known(line, length, pp, m_init)
        for i in range(1, length):
            line[i] += pp * line[i - 1]
        line[length - 1] = fac * (pp * line[length - 2] + line[length - 1])
        for i in range(length - 2, -1, -1):
            line[i] = pp * (line[i + 1] - line[i])



@njit(inline="always", fastmath=False)
def _sample_point_d1(vol, nx, ny, nz, rx, ry, rz):
    ix = int(math.floor(rx))
    iy = int(math.floor(ry))
    iz = int(math.floor(rz))
    dx = rx - ix
    dy = ry - iy
    dz = rz - iz
    ix0 = mirror_idx(ix, nx); ix1 = mirror_idx(ix + 1, nx)
    iy0 = mirror_idx(iy, ny); iy1 = mirror_idx(iy + 1, ny)
    iz0 = mirror_idx(iz, nz); iz1 = mirror_idx(iz + 1, nz)
    c00 = vol[iz0, iy0, ix0] * (1.0 - dx) + vol[iz0, iy0, ix1] * dx
    c01 = vol[iz0, iy1, ix0] * (1.0 - dx) + vol[iz0, iy1, ix1] * dx
    c10 = vol[iz1, iy0, ix0] * (1.0 - dx) + vol[iz1, iy0, ix1] * dx
    c11 = vol[iz1, iy1, ix0] * (1.0 - dx) + vol[iz1, iy1, ix1] * dx
    return (c00 * (1.0 - dy) + c01 * dy) * (1.0 - dz) + (c10 * (1.0 - dy) + c11 * dy) * dz



@njit(inline="always", fastmath=False)
def _sample_point_d0(vol, nx, ny, nz, rx, ry, rz):
    ix = mirror_idx(int(math.floor(rx + 0.5)), nx)
    iy = mirror_idx(int(math.floor(ry + 0.5)), ny)
    iz = mirror_idx(int(math.floor(rz + 0.5)), nz)
    return vol[iz, iy, ix]



@njit(cache=True, parallel=True, fastmath=False)
def _reslice_stack(volumes_xyz, transforms, interpolation, which, compute_mean, compute_mask, out_xyz, n_threads):
    """Reslice all frames in parallel and accumulate mean/common-FOV mask."""
    n_frames, nx, ny, nz = volumes_xyz.shape
    p0, p1, lam, m_init0, m_init1, fac0, fac1 = _spline4_filter_parameters()
    pole2 = math.sqrt(8.0) - 3.0
    gain2 = (1.0 - pole2) * (1.0 - 1.0 / pole2)
    fac2 = pole2 / (pole2 * pole2 - 1.0)
    start2 = int(math.ceil(-30.0 / math.log(abs(pole2))))

    max_dim = max(nx, max(ny, nz))
    coeff_tls = np.empty((n_threads, nz, ny, nx), dtype=np.float64)
    line_tls = np.empty((n_threads, max_dim), dtype=np.float64)
    integral_tls = np.zeros((n_threads, nx, ny, nz), dtype=np.float64)
    count_tls = np.zeros((n_threads, nx, ny, nz), dtype=np.int64)
    tiny = _TINY

    for worker in prange(n_threads):
        tid = np.int64(worker)
        lo, hi = _frame_range(tid, n_threads, 0, n_frames)
        for t in range(lo, hi):
            M = transforms[t]
            M00, M01, M02, M03 = M[0, 0], M[0, 1], M[0, 2], M[0, 3]
            M10, M11, M12, M13 = M[1, 0], M[1, 1], M[1, 2], M[1, 3]
            M20, M21, M22, M23 = M[2, 0], M[2, 1], M[2, 2], M[2, 3]

            write_vol = (which == 2) or (which == 1 and t > 0)
            read_vol = write_vol or compute_mean

            c_loc = count_tls[tid]
            i_loc = integral_tls[tid]

            if not read_vol:
                if compute_mask:
                    for ix in range(nx):
                        x1 = ix + 1.0
                        for iy in range(ny):
                            y1 = iy + 1.0
                            bx = M00 * x1 + M01 * y1 + M03
                            by = M10 * x1 + M11 * y1 + M13
                            bz = M20 * x1 + M21 * y1 + M23
                            for iz in range(nz):
                                z1 = iz + 1.0
                                vx = bx + M02 * z1
                                vy = by + M12 * z1
                                vz = bz + M22 * z1
                                if (1.0 - tiny <= vx <= nx + tiny and
                                    1.0 - tiny <= vy <= ny + tiny and
                                    1.0 - tiny <= vz <= nz + tiny):
                                    c_loc[ix, iy, iz] += 1
                continue

            coeff = coeff_tls[tid]
            line = line_tls[tid]
            for iz in range(nz):
                for iy in range(ny):
                    for ix in range(nx):
                        v = volumes_xyz[t, ix, iy, iz]
                        coeff[iz, iy, ix] = v if math.isfinite(v) else 0.0

            if interpolation == 4:
                # A singleton axis has no recursive filtering and therefore no gain.
                gain = (lam if nx > 1 else 1.) * (lam if ny > 1 else 1.) * (lam if nz > 1 else 1.)
                for iz in range(nz):
                    for iy in range(ny):
                        for ix in range(nx):
                            coeff[iz, iy, ix] *= gain
                if nx > 1:
                    for iz in range(nz):
                        for iy in range(ny):
                            _prefilter_d4_line(coeff[iz, iy, :], nx, p0, p1, 1.0, m_init0, m_init1, fac0, fac1)
                if ny > 1:
                    for iz in range(nz):
                        for ix in range(nx):
                            for iy in range(ny):
                                line[iy] = coeff[iz, iy, ix]
                            _prefilter_d4_line(line[:ny], ny, p0, p1, 1.0, m_init0, m_init1, fac0, fac1)
                            for iy in range(ny):
                                coeff[iz, iy, ix] = line[iy]
                if nz > 1:
                    for iy in range(ny):
                        for ix in range(nx):
                            for iz in range(nz):
                                line[iz] = coeff[iz, iy, ix]
                            _prefilter_d4_line(line[:nz], nz, p0, p1, 1.0, m_init0, m_init1, fac0, fac1)
                            for iz in range(nz):
                                coeff[iz, iy, ix] = line[iz]
            elif interpolation == 2:
                if nx > 1:
                    for iz in range(nz):
                        for iy in range(ny):
                            _prefilter_d2_line(coeff[iz, iy, :], nx, pole2, gain2, fac2, start2)
                if ny > 1:
                    for iz in range(nz):
                        for ix in range(nx):
                            for iy in range(ny):
                                line[iy] = coeff[iz, iy, ix]
                            _prefilter_d2_line(line[:ny], ny, pole2, gain2, fac2, start2)
                            for iy in range(ny):
                                coeff[iz, iy, ix] = line[iy]
                if nz > 1:
                    for iy in range(ny):
                        for ix in range(nx):
                            for iz in range(nz):
                                line[iz] = coeff[iz, iy, ix]
                            _prefilter_d2_line(line[:nz], nz, pole2, gain2, fac2, start2)
                            for iz in range(nz):
                                coeff[iz, iy, ix] = line[iz]

            for ix in range(nx):
                x1 = ix + 1.0
                for iy in range(ny):
                    y1 = iy + 1.0
                    bx = M00 * x1 + M01 * y1 + M03
                    by = M10 * x1 + M11 * y1 + M13
                    bz = M20 * x1 + M21 * y1 + M23
                    for iz in range(nz):
                        z1 = iz + 1.0
                        vx = bx + M02 * z1
                        vy = by + M12 * z1
                        vz = bz + M22 * z1
                        if (1.0 - tiny <= vx <= nx + tiny and
                            1.0 - tiny <= vy <= ny + tiny and
                            1.0 - tiny <= vz <= nz + tiny):
                            c_loc[ix, iy, iz] += 1
                            if interpolation == 4:
                                val = sample_point_d4(coeff, nx, ny, nz, vx - 1.0, vy - 1.0, vz - 1.0)
                            elif interpolation == 2:
                                val = _sample_point_d2(coeff, nx, ny, nz, vx - 1.0, vy - 1.0, vz - 1.0)
                            elif interpolation == 1:
                                val = _sample_point_d1(coeff, nx, ny, nz, vx - 1.0, vy - 1.0, vz - 1.0)
                            else:
                                val = _sample_point_d0(coeff, nx, ny, nz, vx - 1.0, vy - 1.0, vz - 1.0)
                            if compute_mean and math.isfinite(val):
                                i_loc[ix, iy, iz] += val
                            if write_vol:
                                out_xyz[ix, iy, iz, t] = val
                        elif write_vol:
                            out_xyz[ix, iy, iz, t] = np.nan

    mean_out = np.empty((nx, ny, nz), dtype=np.float64)
    mask_out = np.empty((nx, ny, nz), dtype=np.bool_)
    for ix in prange(nx):
        for iy in range(ny):
            for iz in range(nz):
                cnt = 0
                acc = 0.0
                for tid in range(n_threads):
                    cnt += count_tls[tid, ix, iy, iz]
                    acc += integral_tls[tid, ix, iy, iz]
                mask_out[ix, iy, iz] = (cnt == n_frames)
                if compute_mean:
                    mean_out[ix, iy, iz] = (acc / cnt) if cnt > 0 else np.nan

    if compute_mask and which > 0:
        t_start = 0 if which == 2 else 1
        for ix in prange(nx):
            for iy in range(ny):
                for iz in range(nz):
                    if not mask_out[ix, iy, iz]:
                        for t in range(t_start, n_frames):
                            out_xyz[ix, iy, iz, t] = np.nan

    return mean_out, mask_out



@njit(fastmath=False)
def _fit_single(coeff, aff, ref_aff, pts, vals, des, norm, act, interp, sp,
                ob, ib, tb, mb, rb, db, gr, pb, ta):
    return _fit_one_frame(coeff, aff, ref_aff, pts, vals, des, norm, act, interp, sp,
                          ob, ib, tb, mb, rb, db, gr, pb, ta)
