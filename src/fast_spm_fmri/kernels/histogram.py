"""Joint histogram kernel for SPM-aligned normalized mutual information coregistration."""

# Based on SPM hist2 by John Ashburner. See NOTICE.md.

import math

import numpy as np
from numba import njit, prange


RAN_TABLE = np.array([
    0.656619, 0.891183, 0.488144, 0.992646, 0.373326, 0.531378, 0.181316, 0.501944, 0.422195,
    0.660427, 0.673653, 0.95733, 0.191866, 0.111216, 0.565054, 0.969166, 0.0237439, 0.870216,
    0.0268766, 0.519529, 0.192291, 0.715689, 0.250673, 0.933865, 0.137189, 0.521622, 0.895202,
    0.942387, 0.335083, 0.437364, 0.471156, 0.14931, 0.135864, 0.532498, 0.725789, 0.398703,
    0.358419, 0.285279, 0.868635, 0.626413, 0.241172, 0.978082, 0.640501, 0.229849, 0.681335,
    0.665823, 0.134718, 0.0224933, 0.262199, 0.116515, 0.0693182, 0.85293, 0.180331, 0.0324186,
    0.733926, 0.536517, 0.27603, 0.368458, 0.0128863, 0.889206, 0.866021, 0.254247, 0.569481,
    0.159265, 0.594364, 0.3311, 0.658613, 0.863634, 0.567623, 0.980481, 0.791832, 0.152594,
    0.833027, 0.191863, 0.638987, 0.669, 0.772088, 0.379818, 0.441585, 0.48306, 0.608106,
    0.175996, 0.00202556, 0.790224, 0.513609, 0.213229, 0.10345, 0.157337, 0.407515, 0.407757,
    0.0526927, 0.941815, 0.149972, 0.384374, 0.311059, 0.168534, 0.896648
], dtype=np.float32)


@njit(inline="always", fastmath=False)
def _sample_trilinear_uint8(vol, d0, d1, d2, x, y, z):
    ix = int(math.floor(x))
    iy = int(math.floor(y))
    iz = int(math.floor(z))
    dx1 = np.float32(x - ix)
    dx2 = np.float32(1.0 - float(dx1))
    dy1 = np.float32(y - iy)
    dy2 = np.float32(1.0 - float(dy1))
    dz1 = np.float32(z - iz)
    dz2 = np.float32(1.0 - float(dz1))

    ix0 = ix - 1; iy0 = iy - 1; iz0 = iz - 1
    k222 = np.float32(vol[iz0, iy0, ix0])
    k122 = np.float32(vol[iz0, iy0, ix0 + 1])
    k212 = np.float32(vol[iz0, iy0 + 1, ix0])
    k112 = np.float32(vol[iz0, iy0 + 1, ix0 + 1])
    v0 = (k222 * dx2 + k122 * dx1) * dy2 + (k212 * dx2 + k112 * dx1) * dy1
    if iz < d2 - 1:
        k221 = np.float32(vol[iz0 + 1, iy0, ix0])
        k121 = np.float32(vol[iz0 + 1, iy0, ix0 + 1])
        k211 = np.float32(vol[iz0 + 1, iy0 + 1, ix0])
        k111 = np.float32(vol[iz0 + 1, iy0 + 1, ix0 + 1])
        v1 = (k221 * dx2 + k121 * dx1) * dy2 + (k211 * dx2 + k111 * dx1) * dy1
        return v0 * dz2 + v1 * dz1
    return v0


@njit(fastmath=False)
def _axis_samples(step, limit, inclusive):
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Histogram sampling steps must be finite and positive.")

    count = 0
    value = np.float32(1.0)
    while value < limit or (inclusive and value == limit):
        count += 1
        next_value = value + step
        if next_value <= value:
            raise ValueError("Histogram sampling step is too small to advance in float32.")
        value = next_value

    samples = np.empty(count, dtype=np.float32)
    value = np.float32(1.0)
    for i in range(count):
        samples[i] = value
        value += step
    return samples


@njit(cache=True, parallel=True, fastmath=False)
def joint_histogram(M, g, f, s0, ran, H_tls, H_out):
    dg2, dg1, dg0 = g.shape
    df2, df1, df0 = f.shape
    n_threads = H_tls.shape[0]
    s0x, s0y, s0z = np.float32(s0[0]), np.float32(s0[1]), np.float32(s0[2])
    sx = s0x if dg0 > 1 else np.float32(0.0)
    sy = s0y if dg1 > 1 else np.float32(0.0)
    sz = s0z if dg2 > 1 else np.float32(0.0)

    # SPM adds each step in float32. Calculating index * step can visit a
    # different location after accumulating the rounding of many steps.
    xs = _axis_samples(s0x, np.float32(dg0) - sx, False)
    ys = _axis_samples(s0y, np.float32(dg1) - sy, False)
    zs = _axis_samples(s0z, np.float32(dg2) - sz, True)

    # Zero TLS in parallel
    for t in prange(n_threads):
        for k in range(65536):
            H_tls[t, k] = 0.0

    M0, M1, M2 = M[0], M[1], M[2]
    M4, M5, M6 = M[4], M[5], M[6]
    M8, M9, M10 = M[8], M[9], M[10]
    M12, M13, M14 = M[12], M[13], M[14]

    steps_per_z = (ys.size * xs.size * 3) % 97

    # Bind each contiguous slice range to a histogram explicitly. The
    # compiled kernel no longer embeds a process-specific thread ID lookup.
    width, extra = divmod(zs.size, n_threads)
    for part in prange(n_threads):
        tid = np.int64(part)
        H_loc = H_tls[tid]
        start = tid * width + min(tid, extra)
        for iz_idx in range(start, start + width + int(tid < extra)):
            z = zs[iz_idx]
            iran = (iz_idx * steps_per_z) % 97

            for y in ys:
                for x in xs:
                    iran += 1
                    if iran == 97:
                        iran = 0
                    rx = np.float32(x + ran[iran] * sx)
                    iran += 1
                    if iran == 97:
                        iran = 0
                    ry = np.float32(y + ran[iran] * sy)
                    iran += 1
                    if iran == 97:
                        iran = 0
                    rz = np.float32(z + ran[iran] * sz)

                    xp = np.float32(M0 * rx + M4 * ry + M8 * rz + M12)
                    yp = np.float32(M1 * rx + M5 * ry + M9 * rz + M13)
                    zp = np.float32(M2 * rx + M6 * ry + M10 * rz + M14)

                    if (zp >= 1.0 and zp <= df2 and
                        yp >= 1.0 and yp < df1 and
                        xp >= 1.0 and xp < df0):
                        vf = _sample_trilinear_uint8(f, df0, df1, df2, xp, yp, zp)
                        ivf = int(math.floor(vf))
                        vg = _sample_trilinear_uint8(g, dg0, dg1, dg2, rx, ry, rz)
                        ivg = int(math.floor(vg + 0.5))
                        frac = np.float32(vf - ivf)
                        idx = ivf + (ivg << 8)
                        H_loc[idx] += np.float32(1.0) - frac
                        if ivf < 255:
                            H_loc[idx + 1] += frac

    # Parallel reduction across threads
    for k in prange(65536):
        s = 0.0
        for t in range(n_threads):
            s += H_tls[t, k]
        H_out[k] = s
