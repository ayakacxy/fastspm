"""Numba kernels for coupled three-component full multigrid (FMG) deformation solver."""

from numba import njit, prange
import numpy as np

_LIMIT = 1.000001
_PAIRS = ((0, 1), (0, 2), (1, 2))


@njit(cache=True)
def _transfer_axis(array, indices, weights, axis):
    # Treat each trailing slice as a contiguous block. Avoid transposing
    # and copying the entire vector or tensor field between filter passes.
    before = 1
    after = 1
    for dim in range(4):
        if dim < axis:
            before *= array.shape[dim]
        elif dim > axis:
            after *= array.shape[dim]
    source = array.reshape(before, array.shape[axis], after)
    result = np.empty((before, len(indices), after), dtype=np.float32)
    for row in range(before):
        for sample in range(len(indices)):
            left, center, right = indices[sample, :3]
            a, b, c = weights[sample, :3]
            if indices.shape[1] == 4:
                last = indices[sample, 3]
                d = weights[sample, 3]
                for col in range(after):
                    result[row, sample, col] = (a * source[row, left, col] + b * source[row, center, col]
                                                + c * source[row, right, col] + d * source[row, last, col])
            else:
                for col in range(after):
                    result[row, sample, col] = (a * source[row, left, col] + b * source[row, center, col]
                                                + c * source[row, right, col])
    return result



@njit(cache=True)
def _scale_components(array, scale):
    rows = array.reshape(-1, len(scale))
    for i in range(len(rows)):
        for c in range(len(scale)):
            rows[i, c] *= scale[c]
    return array



@njit(cache=True, parallel=True)
def _transfer_last(array, indices, weights, scale):
    """Filter the final spatial axis and convert units in the same pass."""
    nx, ny, _, components = array.shape
    result = np.empty((nx, ny, len(indices), components), dtype=np.float32)
    for i in prange(nx):
        for j in range(ny):
            for k in range(len(indices)):
                left, center, right = indices[k, 0], indices[k, 1], indices[k, 2]
                a, b, c = weights[k, 0], weights[k, 1], weights[k, 2]
                for channel in range(components):
                    value = (a * array[i, j, left, channel] + b * array[i, j, center, channel]
                             + c * array[i, j, right, channel])
                    if indices.shape[1] == 4:
                        value += weights[k, 3] * array[i, j, indices[k, 3], channel]
                    result[i, j, k, channel] = np.float32(value) * scale[channel]
    return result



@njit(cache=True, inline="always")
def _at(field, i, j, k, neighbours, coefficients, absolute, cross):
    xi, yj, zk = neighbours
    im, ip = xi[i, 1], xi[i, 3]
    jm, jp = yj[j, 1], yj[j, 3]
    km, kp = zk[k, 1], zk[k, 3]
    imm, ipp = xi[i, 0], xi[i, 4]
    jmm, jpp = yj[j, 0], yj[j, 4]
    kmm, kpp = zk[k, 0], zk[k, 4]
    rx = ry = rz = 0.
    for c in range(3):
        center = np.float64(field[i, j, k, c])
        twice = 2 * center
        value = absolute[c] * center
        value += coefficients[0, c] * (np.float64(field[im,j,k,c]) + field[ip,j,k,c] - twice)
        value += coefficients[1, c] * (np.float64(field[i,jm,k,c]) + field[i,jp,k,c] - twice)
        value += coefficients[2, c] * (np.float64(field[i,j,km,c]) + field[i,j,kp,c] - twice)
        value += coefficients[3, c] * (np.float64(field[imm,j,k,c]) + field[ipp,j,k,c] - twice)
        value += coefficients[4, c] * (np.float64(field[i,jmm,k,c]) + field[i,jpp,k,c] - twice)
        value += coefficients[5, c] * (np.float64(field[i,j,kmm,c]) + field[i,j,kpp,c] - twice)
        value += coefficients[6, c] * (np.float64(field[im,jm,k,c]) + field[im,jp,k,c]
                                        + field[ip,jm,k,c] + field[ip,jp,k,c] - 4 * center)
        value += coefficients[7, c] * (np.float64(field[im,j,km,c]) + field[im,j,kp,c]
                                        + field[ip,j,km,c] + field[ip,j,kp,c] - 4 * center)
        value += coefficients[8, c] * (np.float64(field[i,jm,km,c]) + field[i,jm,kp,c]
                                        + field[i,jp,km,c] + field[i,jp,kp,c] - 4 * center)
        if c == 0:
            rx = value
        elif c == 1:
            ry = value
        else:
            rz = value
    rx += cross * (
        field[ip, jm, k, 1] - field[ip, jp, k, 1] + field[im, jp, k, 1] - field[im, jm, k, 1]
        + field[ip, j, km, 2] - field[ip, j, kp, 2] + field[im, j, kp, 2] - field[im, j, km, 2]
    )
    ry += cross * (
        field[im, jp, k, 0] - field[ip, jp, k, 0] + field[ip, jm, k, 0] - field[im, jm, k, 0]
        + field[i, jp, km, 2] - field[i, jp, kp, 2] + field[i, jm, kp, 2] - field[i, jm, km, 2]
    )
    rz += cross * (
        field[im, j, kp, 0] - field[ip, j, kp, 0] + field[ip, j, km, 0] - field[im, j, km, 0]
        + field[i, jm, kp, 1] - field[i, jp, kp, 1] + field[i, jp, km, 1] - field[i, jm, km, 1]
    )
    return rx, ry, rz



@njit(cache=True, parallel=True)
def _momentum(field, neighbours, coefficients, absolute, cross):
    result = np.empty_like(field)
    nx, ny, nz, _ = field.shape
    for row in prange(nx * ny):
        i, j = row // ny, row % ny
        for k in range(nz):
            x, y, z = _at(field, i, j, k, neighbours, coefficients, absolute, cross)
            result[i, j, k, 0] = x
            result[i, j, k, 1] = y
            result[i, j, k, 2] = z
    return result



@njit(cache=True, inline="always")
def _local_inverse(hessian, diagonal, i, j, k):
    # Compute the six inverse entries in registers while the Hessian is hot.
    xx, yy, zz, xy, xz, yz = hessian[i, j, k]
    xx = (xx + diagonal[0]) * _LIMIT
    yy = (yy + diagonal[1]) * _LIMIT
    zz = (zz + diagonal[2]) * _LIMIT
    xy, xz, yz = np.float64(xy), np.float64(xz), np.float64(yz)
    a, b, c = yy*zz - yz*yz, xx*zz - xz*xz, xx*yy - xy*xy
    d, e, f = xz*yz - xy*zz, xy*yz - xz*yy, xy*xz - xx*yz
    scale = 1 / (xx*a + xy*d + xz*e)
    return a*scale, b*scale, c*scale, d*scale, e*scale, f*scale



@njit(cache=True, inline="always")
def _tensor_times_vector(hessian, field, i, j, k):
    xx, yy, zz, xy, xz, yz = hessian[i, j, k]
    x, y, z = field[i, j, k]
    return xx*x + xy*y + xz*z, xy*x + yy*y + yz*z, xz*x + yz*y + zz*z



@njit(cache=True, inline="always")
def _residual_line(rhs, hessian, field, result, i, j, neighbours, coefficients, absolute, cross):
    for k in range(field.shape[2]):
        x, y, z = _at(field, i, j, k, neighbours, coefficients, absolute, cross)
        hx, hy, hz = _tensor_times_vector(hessian, field, i, j, k)
        result[i, j, k, 0] = rhs[i, j, k, 0] - (np.float32(x) + hx)
        result[i, j, k, 1] = rhs[i, j, k, 1] - (np.float32(y) + hy)
        result[i, j, k, 2] = rhs[i, j, k, 2] - (np.float32(z) + hz)



@njit(cache=True, parallel=True)
def _residual(rhs, hessian, field, neighbours, coefficients, absolute, cross):
    result = np.empty_like(field)
    nx, ny = field.shape[:2]
    if field.size < 45000:
        for i in range(nx):
            for j in range(ny):
                _residual_line(rhs, hessian, field, result, i, j, neighbours, coefficients, absolute, cross)
    else:
        for i in prange(nx):
            for j in range(ny):
                _residual_line(rhs, hessian, field, result, i, j, neighbours, coefficients, absolute, cross)
    return result



@njit(cache=True, inline="always")
def _relax_line(field, rhs, hessian, diagonal, i, j, third, neighbours,
                coefficients, absolute, cross):
    for k in range(third, field.shape[2], 3):
        rx, ry, rz = _at(field, i, j, k, neighbours, coefficients, absolute, cross)
        hx, hy, hz = _tensor_times_vector(hessian, field, i, j, k)
        bx, by, bz = rhs[i, j, k]
        x, y, z = bx - rx - hx, by - ry - hy, bz - rz - hz
        xx, yy, zz, xy, xz, yz = _local_inverse(hessian, diagonal, i, j, k)
        field[i, j, k, 0] += xx*x + xy*y + xz*z
        field[i, j, k, 1] += xy*x + yy*y + yz*z
        field[i, j, k, 2] += xz*x + yz*y + zz*z



@njit(cache=True)
def _relax_serial(field, rhs, hessian, diagonal, sweeps, neighbours, coefficients, absolute, cross):
    for colour in range(27 * sweeps):
        for i in range(colour % 3, field.shape[0], 3):
            for j in range(colour // 3 % 3, field.shape[1], 3):
                _relax_line(field, rhs, hessian, diagonal, i, j, colour // 9 % 3, neighbours,
                            coefficients, absolute, cross)



def _relax_sweeps(field, rhs, hessian, diagonal, sweeps, neighbours, coefficients, absolute, cross):
    nx, ny = field.shape[:2]
    for colour in range(27 * sweeps):
        first, second, third = colour % 3, colour // 3 % 3, colour // 9 % 3
        count_y = (ny - second + 2) // 3
        count_x = (nx - first + 2) // 3
        # Updates in each colour are independent for the radius-two stencil.
        for row in prange(count_x * count_y):
            i, j = first + 3 * (row // count_y), second + 3 * (row % count_y)
            _relax_line(field, rhs, hessian, diagonal, i, j, third, neighbours,
                        coefficients, absolute, cross)


_relax_parallel = njit(cache=True, parallel=True, fastmath=False)(_relax_sweeps)
