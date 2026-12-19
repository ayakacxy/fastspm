"""Fourth-degree B-spline interpolation and prefiltering kernels with mirror boundaries."""

# Based on SPM's B-spline algorithm by John Ashburner. See NOTICE.md.

import math

import numpy as np
from numba import njit, prange


@njit(inline="always")
def mirror_idx(i, m):
    if i < 0:
        i = -i
    if i < m:
        return i
    if m == 1:
        return 0
    m2 = (m - 1) * 2
    i = i % m2
    return i if i < m else m2 - i


@njit(inline="always")
def bspline4_weights(x):
    """Exact branchless 4th-degree B-spline weights matching SPM wt4()."""
    i0 = int(math.floor(x - 1.5))
    u = (x - i0) - 2.0  # u in [-0.5, 0.5)

    t0 = u - 0.5
    t0_2 = t0 * t0
    w0 = (t0_2 * t0_2) * (1.0 / 24.0)

    d1 = 1.0 + u
    w1 = d1 * (d1 * (d1 * (5.0 / 6.0 - d1 * (1.0 / 6.0)) - 1.25) + 5.0 / 24.0) + 55.0 / 96.0

    u2 = u * u
    w2 = u2 * (u2 * 0.25 - 0.625) + 115.0 / 192.0

    d3 = 1.0 - u
    w3 = d3 * (d3 * (d3 * (5.0 / 6.0 - d3 * (1.0 / 6.0)) - 1.25) + 5.0 / 24.0) + 55.0 / 96.0

    t4 = -0.5 - u
    t4_2 = t4 * t4
    w4 = (t4_2 * t4_2) * (1.0 / 24.0)

    return i0, w0, w1, w2, w3, w4


@njit(inline="always")
def sample_point_d4(c, m0, m1, m2, rx0, rx1, rx2):
    i0, wx0, wx1, wx2, wx3, wx4 = bspline4_weights(rx0)
    i1, wy0, wy1, wy2, wy3, wy4 = bspline4_weights(rx1)
    i2, wz0, wz1, wz2, wz3, wz4 = bspline4_weights(rx2)

    # Fast path: interior voxels (no mirror/modulo needed, direct unrolled loads)
    if (i0 >= 0 and i0 + 4 < m0 and
        i1 >= 0 and i1 + 4 < m1 and
        i2 >= 0 and i2 + 4 < m2):
        acc_z = 0.0
        for kz in range(5):
            wz = wz0 if kz == 0 else (wz1 if kz == 1 else (wz2 if kz == 2 else (wz3 if kz == 3 else wz4)))
            iz = i2 + kz
            acc_y = 0.0
            for ky in range(5):
                wy = wy0 if ky == 0 else (wy1 if ky == 1 else (wy2 if ky == 2 else (wy3 if ky == 3 else wy4)))
                iy = i1 + ky
                acc_x = (
                    c[iz, iy, i0] * wx0 +
                    c[iz, iy, i0 + 1] * wx1 +
                    c[iz, iy, i0 + 2] * wx2 +
                    c[iz, iy, i0 + 3] * wx3 +
                    c[iz, iy, i0 + 4] * wx4
                )
                acc_y += acc_x * wy
            acc_z += acc_y * wz
        return acc_z
    else:
        # Boundary path with mirror
        ix0 = mirror_idx(i0, m0)
        ix1 = mirror_idx(i0 + 1, m0)
        ix2 = mirror_idx(i0 + 2, m0)
        ix3 = mirror_idx(i0 + 3, m0)
        ix4 = mirror_idx(i0 + 4, m0)

        acc_z = 0.0
        for kz in range(5):
            wz = wz0 if kz == 0 else (wz1 if kz == 1 else (wz2 if kz == 2 else (wz3 if kz == 3 else wz4)))
            iz = mirror_idx(i2 + kz, m2)
            acc_y = 0.0
            for ky in range(5):
                wy = wy0 if ky == 0 else (wy1 if ky == 1 else (wy2 if ky == 2 else (wy3 if ky == 3 else wy4)))
                iy = mirror_idx(i1 + ky, m1)
                acc_x = (
                    c[iz, iy, ix0] * wx0 +
                    c[iz, iy, ix1] * wx1 +
                    c[iz, iy, ix2] * wx2 +
                    c[iz, iy, ix3] * wx3 +
                    c[iz, iy, ix4] * wx4
                )
                acc_y += acc_x * wy
            acc_z += acc_y * wz
        return acc_z


# Opt-1: Single-threaded float64 (strict IEEE-754)
@njit(parallel=False, fastmath=False)
def sample_bspline4_serial(c, x0, x1, x2):
    m2, m1, m0 = c.shape
    n = x0.size
    out = np.empty(n, dtype=np.float64)
    tiny = 5e-2
    for j in range(n):
        vx0 = x0[j]
        vx1 = x1[j]
        vx2 = x2[j]
        if (vx0 >= 1.0 - tiny and vx0 <= m0 + tiny and
            vx1 >= 1.0 - tiny and vx1 <= m1 + tiny and
            vx2 >= 1.0 - tiny and vx2 <= m2 + tiny):
            out[j] = sample_point_d4(c, m0, m1, m2, vx0 - 1.0, vx1 - 1.0, vx2 - 1.0)
        else:
            out[j] = np.nan
    return out


# Opt-2: Multi-threaded float64 (strict IEEE-754)
@njit(cache=True, parallel=True, fastmath=False)
def sample_bspline4(c, x0, x1, x2):
    m2, m1, m0 = c.shape
    n = x0.size
    out = np.empty(n, dtype=np.float64)
    tiny = 5e-2
    for j in prange(n):
        vx0 = x0[j]
        vx1 = x1[j]
        vx2 = x2[j]
        if (vx0 >= 1.0 - tiny and vx0 <= m0 + tiny and
            vx1 >= 1.0 - tiny and vx1 <= m1 + tiny and
            vx2 >= 1.0 - tiny and vx2 <= m2 + tiny):
            out[j] = sample_point_d4(c, m0, m1, m2, vx0 - 1.0, vx1 - 1.0, vx2 - 1.0)
        else:
            out[j] = np.nan
    return out


# Opt-3: Multi-threaded float32 volume + float64 weights/accumulators (strict IEEE)
@njit(parallel=True, fastmath=False)
def sample_bspline4_f32(c, x0, x1, x2):
    m2, m1, m0 = c.shape
    n = x0.size
    out = np.empty(n, dtype=np.float32)
    tiny = 5e-2
    for j in prange(n):
        vx0 = x0[j]
        vx1 = x1[j]
        vx2 = x2[j]
        if (vx0 >= 1.0 - tiny and vx0 <= m0 + tiny and
            vx1 >= 1.0 - tiny and vx1 <= m1 + tiny and
            vx2 >= 1.0 - tiny and vx2 <= m2 + tiny):
            out[j] = np.float32(sample_point_d4(c, m0, m1, m2, vx0 - 1.0, vx1 - 1.0, vx2 - 1.0))
        else:
            out[j] = np.nan
    return out


# Opt-4: Fused affine resampling (no coordinate arrays allocated/read from RAM, strict IEEE)
@njit(parallel=True, fastmath=False)
def sample_bspline4_affine_f32(c, M):
    m2, m1, m0 = c.shape
    out = np.empty((m2, m1, m0), dtype=np.float32)
    tiny = 5e-2
    M00, M01, M02, M03 = M[0, 0], M[0, 1], M[0, 2], M[0, 3]
    M10, M11, M12, M13 = M[1, 0], M[1, 1], M[1, 2], M[1, 3]
    M20, M21, M22, M23 = M[2, 0], M[2, 1], M[2, 2], M[2, 3]

    for iz in prange(m2):
        z1 = iz + 1.0
        bx0 = M02 * z1 + M03
        bx1 = M12 * z1 + M13
        bx2 = M22 * z1 + M23
        for iy in range(m1):
            y1 = iy + 1.0
            cx0 = M01 * y1 + bx0
            cx1 = M11 * y1 + bx1
            cx2 = M21 * y1 + bx2
            for ix in range(m0):
                x1 = ix + 1.0
                vx0 = M00 * x1 + cx0
                vx1 = M10 * x1 + cx1
                vx2 = M20 * x1 + cx2
                if (vx0 >= 1.0 - tiny and vx0 <= m0 + tiny and
                    vx1 >= 1.0 - tiny and vx1 <= m1 + tiny and
                    vx2 >= 1.0 - tiny and vx2 <= m2 + tiny):
                    out[iz, iy, ix] = np.float32(
                        sample_point_d4(c, m0, m1, m2, vx0 - 1.0, vx1 - 1.0, vx2 - 1.0)
                    )
                else:
                    out[iz, iy, ix] = np.nan
    return out


@njit(inline="always", fastmath=False)
def _cc_mirror_1d_known(arr, m, p, m_init):
    if m_init < m:
        pi = p
        s = arr[0]
        for i in range(1, m_init):
            s += pi * arr[i]
            pi *= p
        return s
    else:
        pi = p
        ip = 1.0 / p
        p2i = p ** (m - 1.0)
        s = arr[0] + p2i * arr[m - 1]
        p2i *= p2i * ip
        for i in range(1, m - 1):
            s += (pi + p2i) * arr[i]
            pi *= p
            p2i *= ip
        return s / (1.0 - pi * pi)


@njit(inline="always", fastmath=False)
def _spline4_filter_parameters():
    p0 = math.sqrt(664.0 - math.sqrt(438976.0)) + math.sqrt(304.0) - 19.0
    p1 = math.sqrt(664.0 + math.sqrt(438976.0)) - math.sqrt(304.0) - 19.0
    lam = (1.0 - p0) * (1.0 - 1.0 / p0) * (1.0 - p1) * (1.0 - 1.0 / p1)
    m_init0 = int(math.ceil(-30.0 / math.log(abs(p0))))
    m_init1 = int(math.ceil(-30.0 / math.log(abs(p1))))
    fac0 = p0 / (p0 * p0 - 1.0)
    fac1 = p1 / (p1 * p1 - 1.0)
    return p0, p1, lam, m_init0, m_init1, fac0, fac1


@njit(cache=True, fastmath=False)
def _prefilter_spline4_line(line, parameters):
    p0, p1, gain, m_init0, m_init1, fac0, fac1 = parameters
    n = line.size
    for i in range(n):
        line[i] *= gain
    for p, m_init, fac in ((p0, m_init0, fac0), (p1, m_init1, fac1)):
        line[0] = _cc_mirror_1d_known(line, n, p, m_init)
        for i in range(1, n):
            line[i] += p * line[i - 1]
        line[n - 1] = fac * (p * line[n - 2] + line[n - 1])
        for i in range(n - 2, -1, -1):
            line[i] = p * (line[i + 1] - line[i])


@njit(cache=True, fastmath=False)
def _bsplinc_d4_singleton(vol, c):
    m2, m1, m0 = vol.shape
    c[:] = vol
    parameters = _spline4_filter_parameters()
    if m0 > 1:
        for z in range(m2):
            for y in range(m1):
                _prefilter_spline4_line(c[z, y, :], parameters)
    if m1 > 1:
        for z in range(m2):
            for x in range(m0):
                _prefilter_spline4_line(c[z, :, x], parameters)
    if m2 > 1:
        for y in range(m1):
            for x in range(m0):
                _prefilter_spline4_line(c[:, y, x], parameters)
    return c


@njit(cache=True, fastmath=False)
def bspline4_coefficients(vol, c):
    """Write degree-four mirror coefficients, filtering only non-singleton axes."""
    m2, m1, m0 = vol.shape
    if m0 == 1 or m1 == 1 or m2 == 1:
        return _bsplinc_d4_singleton(vol, c)
    return _bsplinc_d4_regular(vol, c)


@njit(cache=True, parallel=True, fastmath=False)
def _bsplinc_d4_regular(vol, c):
    m2, m1, m0 = vol.shape
    p0, p1, lam, m_init0, m_init1, fac0, fac1 = _spline4_filter_parameters()
    gain = lam * lam * lam

    # Fused Pass 1 (Copy + Gain + X) + Pass 2 (Y) inside the SAME Z-slice!
    # Each Z-slice (91*109*8 = 79 KB) stays hot in L1/L2 cache!
    for iz in prange(m2):
        # 1a. Copy + Gain + X-axis IIR
        for iy in range(m1):
            src_row = vol[iz, iy]
            row = c[iz, iy]
            for ix in range(m0):
                row[ix] = src_row[ix] * gain
            # Pole 0
            row[0] = _cc_mirror_1d_known(row, m0, p0, m_init0)
            for ix in range(1, m0):
                row[ix] += p0 * row[ix - 1]
            row[m0 - 1] = fac0 * (p0 * row[m0 - 2] + row[m0 - 1])
            for ix in range(m0 - 2, -1, -1):
                row[ix] = p0 * (row[ix + 1] - row[ix])
            # Pole 1
            row[0] = _cc_mirror_1d_known(row, m0, p1, m_init1)
            for ix in range(1, m0):
                row[ix] += p1 * row[ix - 1]
            row[m0 - 1] = fac1 * (p1 * row[m0 - 2] + row[m0 - 1])
            for ix in range(m0 - 2, -1, -1):
                row[ix] = p1 * (row[ix + 1] - row[ix])

        # 1b. Y-axis IIR immediately while slice is hot in L1/L2 cache (vectorized along X)
        for kp in range(2):
            pp = p0 if kp == 0 else p1
            m_init = m_init0 if kp == 0 else m_init1
            fac = fac0 if kp == 0 else fac1

            row0 = c[iz, 0]
            if m_init < m1:
                pi = pp
                for iy in range(1, m_init):
                    row_y = c[iz, iy]
                    for ix in range(m0):
                        row0[ix] += pi * row_y[ix]
                    pi *= pp
            else:
                ip = 1.0 / pp
                p2i_init = pp ** (m1 - 1.0)
                row_last = c[iz, m1 - 1]
                for ix in range(m0):
                    row0[ix] += p2i_init * row_last[ix]
                pi = pp
                p2i = p2i_init * p2i_init * ip
                for iy in range(1, m1 - 1):
                    w = pi + p2i
                    row_y = c[iz, iy]
                    for ix in range(m0):
                        row0[ix] += w * row_y[ix]
                    pi *= pp
                    p2i *= ip
                inv_d = 1.0 / (1.0 - pi * pi)
                for ix in range(m0):
                    row0[ix] *= inv_d

            for iy in range(1, m1):
                cur = c[iz, iy]
                prv = c[iz, iy - 1]
                for ix in range(m0):
                    cur[ix] += pp * prv[ix]

            r_last = c[iz, m1 - 1]
            r_prev = c[iz, m1 - 2]
            for ix in range(m0):
                r_last[ix] = fac * (pp * r_prev[ix] + r_last[ix])
            for iy in range(m1 - 2, -1, -1):
                cur = c[iz, iy]
                nxt = c[iz, iy + 1]
                for ix in range(m0):
                    cur[ix] = pp * (nxt[ix] - cur[ix])

    # Pass 2: Z-axis IIR (parallel over Y, vectorized along contiguous X)
    for iy in prange(m1):
        for kp in range(2):
            pp = p0 if kp == 0 else p1
            m_init = m_init0 if kp == 0 else m_init1
            fac = fac0 if kp == 0 else fac1

            row0 = c[0, iy]
            if m_init < m2:
                pi = pp
                for iz in range(1, m_init):
                    row_z = c[iz, iy]
                    for ix in range(m0):
                        row0[ix] += pi * row_z[ix]
                    pi *= pp
            else:
                ip = 1.0 / pp
                p2i_init = pp ** (m2 - 1.0)
                row_last = c[m2 - 1, iy]
                for ix in range(m0):
                    row0[ix] += p2i_init * row_last[ix]
                pi = pp
                p2i = p2i_init * p2i_init * ip
                for iz in range(1, m2 - 1):
                    w = pi + p2i
                    row_z = c[iz, iy]
                    for ix in range(m0):
                        row0[ix] += w * row_z[ix]
                    pi *= pp
                    p2i *= ip
                inv_d = 1.0 / (1.0 - pi * pi)
                for ix in range(m0):
                    row0[ix] *= inv_d

            for iz in range(1, m2):
                cur = c[iz, iy]
                prv = c[iz - 1, iy]
                for ix in range(m0):
                    cur[ix] += pp * prv[ix]

            r_last = c[m2 - 1, iy]
            r_prev = c[m2 - 2, iy]
            for ix in range(m0):
                r_last[ix] = fac * (pp * r_prev[ix] + r_last[ix])
            for iz in range(m2 - 2, -1, -1):
                cur = c[iz, iy]
                nxt = c[iz + 1, iy]
                for ix in range(m0):
                    cur[ix] = pp * (nxt[ix] - cur[ix])

    return c


@njit(inline="always", fastmath=False)
def bspline4_w_dw(x):
    i0 = int(math.floor(x - 1.5))
    u = (x - i0) - 2.0

    a0 = 2.0 + u
    t0 = a0 - 2.5
    t0_2 = t0 * t0
    w0 = (t0_2 * t0_2) * (1.0 / 24.0)
    r0 = a0 * 2.0 - 5.0
    dw0 = (1.0 / 48.0) * r0 * r0 * r0

    a1 = 1.0 + u
    w1 = a1 * (a1 * (a1 * (5.0 / 6.0 - a1 * (1.0 / 6.0)) - 1.25) + 5.0 / 24.0) + 55.0 / 96.0
    dw1 = a1 * (a1 * (a1 * (-2.0 / 3.0) + 2.5) - 2.5) + 5.0 / 24.0

    u2 = u * u
    w2 = u2 * (u2 * 0.25 - 0.625) + 115.0 / 192.0
    dw2 = u * (u2 - 1.25)

    a3 = 1.0 - u
    w3 = a3 * (a3 * (a3 * (5.0 / 6.0 - a3 * (1.0 / 6.0)) - 1.25) + 5.0 / 24.0) + 55.0 / 96.0
    dw3 = -(a3 * (a3 * (a3 * (-2.0 / 3.0) + 2.5) - 2.5) + 5.0 / 24.0)

    a4 = 2.0 - u
    t4 = a4 - 2.5
    t4_2 = t4 * t4
    w4 = (t4_2 * t4_2) * (1.0 / 24.0)
    r4 = a4 * 2.0 - 5.0
    dw4 = -((1.0 / 48.0) * r4 * r4 * r4)

    return i0, w0, w1, w2, w3, w4, dw0, dw1, dw2, dw3, dw4


@njit(inline="always", fastmath=False)
def _eval_slice_y5(c, iz, i1, i0, wx0, wx1, wx2, wx3, wx4, dwx0, dwx1, dwx2, dwx3, dwx4,
                   wy0, wy1, wy2, wy3, wy4, dwy0, dwy1, dwy2, dwy3, dwy4):
    # Completely unrolled 5x5 X-Y plane (zero branches, pure FMA)
    iy = i1
    v0 = c[iz, iy, i0]; v1 = c[iz, iy, i0+1]; v2 = c[iz, iy, i0+2]; v3 = c[iz, iy, i0+3]; v4 = c[iz, iy, i0+4]
    d0 = v0*wx0 + v1*wx1 + v2*wx2 + v3*wx3 + v4*wx4
    g0 = v0*dwx0 + v1*dwx1 + v2*dwx2 + v3*dwx3 + v4*dwx4
    d1 = d0 * wy0; g10 = g0 * wy0; g11 = d0 * dwy0

    iy = i1 + 1
    v0 = c[iz, iy, i0]; v1 = c[iz, iy, i0+1]; v2 = c[iz, iy, i0+2]; v3 = c[iz, iy, i0+3]; v4 = c[iz, iy, i0+4]
    d0 = v0*wx0 + v1*wx1 + v2*wx2 + v3*wx3 + v4*wx4
    g0 = v0*dwx0 + v1*dwx1 + v2*dwx2 + v3*dwx3 + v4*dwx4
    d1 += d0 * wy1; g10 += g0 * wy1; g11 += d0 * dwy1

    iy = i1 + 2
    v0 = c[iz, iy, i0]; v1 = c[iz, iy, i0+1]; v2 = c[iz, iy, i0+2]; v3 = c[iz, iy, i0+3]; v4 = c[iz, iy, i0+4]
    d0 = v0*wx0 + v1*wx1 + v2*wx2 + v3*wx3 + v4*wx4
    g0 = v0*dwx0 + v1*dwx1 + v2*dwx2 + v3*dwx3 + v4*dwx4
    d1 += d0 * wy2; g10 += g0 * wy2; g11 += d0 * dwy2

    iy = i1 + 3
    v0 = c[iz, iy, i0]; v1 = c[iz, iy, i0+1]; v2 = c[iz, iy, i0+2]; v3 = c[iz, iy, i0+3]; v4 = c[iz, iy, i0+4]
    d0 = v0*wx0 + v1*wx1 + v2*wx2 + v3*wx3 + v4*wx4
    g0 = v0*dwx0 + v1*dwx1 + v2*dwx2 + v3*dwx3 + v4*dwx4
    d1 += d0 * wy3; g10 += g0 * wy3; g11 += d0 * dwy3

    iy = i1 + 4
    v0 = c[iz, iy, i0]; v1 = c[iz, iy, i0+1]; v2 = c[iz, iy, i0+2]; v3 = c[iz, iy, i0+3]; v4 = c[iz, iy, i0+4]
    d0 = v0*wx0 + v1*wx1 + v2*wx2 + v3*wx3 + v4*wx4
    g0 = v0*dwx0 + v1*dwx1 + v2*dwx2 + v3*dwx3 + v4*dwx4
    d1 += d0 * wy4; g10 += g0 * wy4; g11 += d0 * dwy4

    return d1, g10, g11


@njit(inline="always", fastmath=False)
def sample_point_d4_with_gradient(c, m0, m1, m2, rx0, rx1, rx2):
    i0, wx0, wx1, wx2, wx3, wx4, dwx0, dwx1, dwx2, dwx3, dwx4 = bspline4_w_dw(rx0)
    i1, wy0, wy1, wy2, wy3, wy4, dwy0, dwy1, dwy2, dwy3, dwy4 = bspline4_w_dw(rx1)
    i2, wz0, wz1, wz2, wz3, wz4, dwz0, dwz1, dwz2, dwz3, dwz4 = bspline4_w_dw(rx2)

    if (i0 >= 0 and i0 + 4 < m0 and
        i1 >= 0 and i1 + 4 < m1 and
        i2 >= 0 and i2 + 4 < m2):
        d1, g10, g11 = _eval_slice_y5(c, i2, i1, i0, wx0, wx1, wx2, wx3, wx4, dwx0, dwx1, dwx2, dwx3, dwx4, wy0, wy1, wy2, wy3, wy4, dwy0, dwy1, dwy2, dwy3, dwy4)
        d2 = d1 * wz0; g20 = g10 * wz0; g21 = g11 * wz0; g22 = d1 * dwz0

        d1, g10, g11 = _eval_slice_y5(c, i2+1, i1, i0, wx0, wx1, wx2, wx3, wx4, dwx0, dwx1, dwx2, dwx3, dwx4, wy0, wy1, wy2, wy3, wy4, dwy0, dwy1, dwy2, dwy3, dwy4)
        d2 += d1 * wz1; g20 += g10 * wz1; g21 += g11 * wz1; g22 += d1 * dwz1

        d1, g10, g11 = _eval_slice_y5(c, i2+2, i1, i0, wx0, wx1, wx2, wx3, wx4, dwx0, dwx1, dwx2, dwx3, dwx4, wy0, wy1, wy2, wy3, wy4, dwy0, dwy1, dwy2, dwy3, dwy4)
        d2 += d1 * wz2; g20 += g10 * wz2; g21 += g11 * wz2; g22 += d1 * dwz2

        d1, g10, g11 = _eval_slice_y5(c, i2+3, i1, i0, wx0, wx1, wx2, wx3, wx4, dwx0, dwx1, dwx2, dwx3, dwx4, wy0, wy1, wy2, wy3, wy4, dwy0, dwy1, dwy2, dwy3, dwy4)
        d2 += d1 * wz3; g20 += g10 * wz3; g21 += g11 * wz3; g22 += d1 * dwz3

        d1, g10, g11 = _eval_slice_y5(c, i2+4, i1, i0, wx0, wx1, wx2, wx3, wx4, dwx0, dwx1, dwx2, dwx3, dwx4, wy0, wy1, wy2, wy3, wy4, dwy0, dwy1, dwy2, dwy3, dwy4)
        d2 += d1 * wz4; g20 += g10 * wz4; g21 += g11 * wz4; g22 += d1 * dwz4
        return d2, g20, g21, g22
    else:
        ix0 = mirror_idx(i0, m0); ix1 = mirror_idx(i0+1, m0); ix2 = mirror_idx(i0+2, m0); ix3 = mirror_idx(i0+3, m0); ix4 = mirror_idx(i0+4, m0)
        d2 = 0.0; g20 = 0.0; g21 = 0.0; g22 = 0.0
        for kz in range(5):
            wz = wz0 if kz == 0 else (wz1 if kz == 1 else (wz2 if kz == 2 else (wz3 if kz == 3 else wz4)))
            dwz = dwz0 if kz == 0 else (dwz1 if kz == 1 else (dwz2 if kz == 2 else (dwz3 if kz == 3 else dwz4)))
            iz = mirror_idx(i2 + kz, m2)
            d1 = 0.0; g10 = 0.0; g11 = 0.0
            for ky in range(5):
                wy = wy0 if ky == 0 else (wy1 if ky == 1 else (wy2 if ky == 2 else (wy3 if ky == 3 else wy4)))
                dwy = dwy0 if ky == 0 else (dwy1 if ky == 1 else (dwy2 if ky == 2 else (dwy3 if ky == 3 else dwy4)))
                iy = mirror_idx(i1 + ky, m1)
                v0 = c[iz, iy, ix0]; v1 = c[iz, iy, ix1]; v2 = c[iz, iy, ix2]; v3 = c[iz, iy, ix3]; v4 = c[iz, iy, ix4]
                d0 = v0*wx0 + v1*wx1 + v2*wx2 + v3*wx3 + v4*wx4
                g0 = v0*dwx0 + v1*dwx1 + v2*dwx2 + v3*dwx3 + v4*dwx4
                d1 += d0 * wy; g10 += g0 * wy; g11 += d0 * dwy
            d2 += d1 * wz; g20 += g10 * wz; g21 += g11 * wz; g22 += d1 * dwz
        return d2, g20, g21, g22


@njit(parallel=True, fastmath=False)
def sample_bspline4_with_gradient(c, x0, x1, x2, f, df0, df1, df2):
    m2, m1, m0 = c.shape
    n = x0.size
    tiny = 5e-2
    for j in prange(n):
        vx0 = x0[j]
        vx1 = x1[j]
        vx2 = x2[j]
        if (vx0 >= 1.0 - tiny and vx0 <= m0 + tiny and
            vx1 >= 1.0 - tiny and vx1 <= m1 + tiny and
            vx2 >= 1.0 - tiny and vx2 <= m2 + tiny):
            val, g0, g1, g2 = sample_point_d4_with_gradient(c, m0, m1, m2, vx0 - 1.0, vx1 - 1.0, vx2 - 1.0)
            f[j] = val; df0[j] = g0; df1[j] = g1; df2[j] = g2
        else:
            f[j] = np.nan; df0[j] = np.nan; df1[j] = np.nan; df2[j] = np.nan
