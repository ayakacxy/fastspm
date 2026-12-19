"""Numba kernels for quadratic tissue sampling and cubic B-spline field operations."""

import math

from numba import njit, prange
import numpy as np


@njit(parallel=True, cache=True)
def sample_linear(volume, coords):
    """Trilinear sampling of XYZ data with nearest-edge extension."""
    result = np.empty(coords.shape[0], dtype=np.float32)
    for point in prange(coords.shape[0]):
        x = min(max(coords[point, 0], 0), volume.shape[0] - 1)
        y = min(max(coords[point, 1], 0), volume.shape[1] - 1)
        z = min(max(coords[point, 2], 0), volume.shape[2] - 1)
        i, j, k = int(x), int(y), int(z)
        ip, jp, kp = min(i + 1, volume.shape[0] - 1), min(j + 1, volume.shape[1] - 1), min(k + 1, volume.shape[2] - 1)
        fx, fy, fz = x - i, y - j, z - k
        lower = ((1-fx) * volume[i,j,k] + fx * volume[ip,j,k]) * (1-fy)
        lower += ((1-fx) * volume[i,jp,k] + fx * volume[ip,jp,k]) * fy
        upper = ((1-fx) * volume[i,j,kp] + fx * volume[ip,j,kp]) * (1-fy)
        upper += ((1-fx) * volume[i,jp,kp] + fx * volume[ip,jp,kp]) * fy
        result[point] = lower * (1-fz) + upper * fz
    return result



@njit(cache=True)
def _quadratic_axis(coordinate, size):
    center = int(np.floor(coordinate + .5))
    fraction = coordinate - center
    left = abs(center - 1)
    right = center + 1 if center < size - 1 else size - 2
    weights = (
        .5 * (.5 - fraction) ** 2, .75 - fraction**2, .5 * (.5 + fraction) ** 2
    )
    derivatives = (fraction - .5, -2 * fraction, fraction + .5)
    return (left, center, right), weights, derivatives



@njit(parallel=True, cache=True)
def _sample_tissues_numba(volume, points, lower_background, upper_background, derivative=False):
    output = np.empty((len(points), 6), dtype=np.float32)
    gradients = np.zeros((len(points) if derivative else 0, 6, 3), dtype=np.float32)
    nx, ny, nz = volume.shape[:3]
    for p in prange(len(points)):
        x = points[p, 0]
        y = points[p, 1]
        z = points[p, 2]
        inside = 0 <= x <= nx-1 and 0 <= y <= ny-1 and 0 <= z <= nz-1
        if inside:
            xi, xw, xd = _quadratic_axis(x, nx)
            yi, yw, yd = _quadratic_axis(y, ny)
            zi, zw, zd = _quadratic_axis(z, nz)
            for tissue in range(6):
                value = 0.
                gx = gy = gz = 0.
                for i in range(3):
                    for j in range(3):
                        left = volume[xi[i], yi[j], zi[0], tissue]
                        mid = volume[xi[i], yi[j], zi[1], tissue]
                        right = volume[xi[i], yi[j], zi[2], tissue]
                        line = zw[0] * left + zw[1] * mid + zw[2] * right
                        value += xw[i] * yw[j] * line
                        if derivative:
                            gx += xd[i] * yw[j] * line
                            gy += xw[i] * yd[j] * line
                            gz += xw[i] * yw[j] * (zd[0] * left + zd[1] * mid + zd[2] * right)
                output[p,tissue] = np.exp(value)
                if derivative:
                    gradients[p, tissue, 0] = gx
                    gradients[p, tissue, 1] = gy
                    gradients[p, tissue, 2] = gz
        else:
            for tissue in range(6):
                background = lower_background if z < 0 else upper_background
                output[p,tissue] = background[tissue]
        total = 0.
        for tissue in range(6):
            total += output[p, tissue]
        # A custom atlas can have an entirely empty end plane.
        if total == 0.:
            output[p, 5] = 1.
            total = 1.
        for tissue in range(6):
            output[p, tissue] /= total
        if derivative and inside:
            for axis in range(3):
                expected = 0.
                for tissue in range(6):
                    expected += output[p, tissue] * gradients[p, tissue, axis]
                for tissue in range(6):
                    gradients[p, tissue, axis] = output[p, tissue] * (gradients[p, tissue, axis] - expected)
    return output, gradients



@njit(parallel=True, cache=True)
def _cubic_prefilter_lines(lines):
    """Solve the cubic cardinal-spline coefficient system with reflected ends."""
    length = lines.shape[1]
    upper = np.empty(length, dtype=np.float64)
    diagonal = np.empty(length, dtype=np.float64)
    diagonal[0] = 4
    upper[0] = .5
    for i in range(1, length):
        lower = 2 if i == length - 1 else 1
        diagonal[i] = 4 - lower * upper[i - 1]
        upper[i] = 1 / diagonal[i]
    for row in prange(lines.shape[0]):
        lines[row, 0] *= 1.5
        for i in range(1, length):
            lower = 2 if i == length - 1 else 1
            lines[row, i] = (6 * lines[row, i] - lower * lines[row, i - 1]) / diagonal[i]
        for i in range(length - 2, -1, -1):
            lines[row, i] -= upper[i] * lines[row, i + 1]



@njit(cache=True)
def _cubic_axis(coordinate, size):
    coordinate = min(max(coordinate, 0), size - 1)
    floor = int(coordinate)
    f = coordinate - floor
    complement = 1 - f
    weights = (
        complement**3 / 6, (4 + f*f*(3*f-6)) / 6,
        (4 + complement**2*(3*complement-6)) / 6, f**3 / 6,
    )
    if size == 1:
        return (0, 0, 0, 0), weights
    last = size - 1
    # At the last knot the fourth tap has zero weight.
    indices = (abs(floor - 1), floor, min(floor + 1, 2 * last - floor - 1),
               max(0, min(floor + 2, 2 * last - floor - 2)))
    return indices, weights



@njit(cache=True)
def _cubic_point(coefficients, cx, cy, cz):
    xi, wx = _cubic_axis(cx, coefficients.shape[0])
    yi, wy = _cubic_axis(cy, coefficients.shape[1])
    zi, wz = _cubic_axis(cz, coefficients.shape[2])
    x = y = z = 0.
    for c in range(3):
        value = 0.
        for i in range(4):
            plane = 0.
            for j in range(4):
                line = (wz[0] * coefficients[xi[i], yi[j], zi[0], c]
                        + wz[1] * coefficients[xi[i], yi[j], zi[1], c]
                        + wz[2] * coefficients[xi[i], yi[j], zi[2], c]
                        + wz[3] * coefficients[xi[i], yi[j], zi[3], c])
                plane += wy[j] * line
            value += wx[i] * plane
        if c == 0:
            x = value
        elif c == 1:
            y = value
        else:
            z = value
    return np.float32(x), np.float32(y), np.float32(z)



@njit(cache=True, parallel=True)
def invert_cubic_points(coefficients, coords):
    result = np.empty_like(coords)
    failures = 0
    for p in prange(len(coords)):
        x, y, z = coords[p]
        for _ in range(120):
            dx, dy, dz = _cubic_point(coefficients, x, y, z)
            nx, ny, nz = coords[p, 0] - dx, coords[p, 1] - dy, coords[p, 2] - dz
            error = max(abs(nx - x), abs(ny - y), abs(nz - z))
            x, y, z = nx, ny, nz
            if error < 1e-6:
                break
        # A locally expanding but invertible field can make the fixed-point
        # iteration oscillate. Damp only those inverse samples, never the fit.
        if error >= 1e-4:
            x, y, z = coords[p]
            for _ in range(120):
                dx, dy, dz = _cubic_point(coefficients, x, y, z)
                rx = coords[p, 0] - dx - x
                ry = coords[p, 1] - dy - y
                rz = coords[p, 2] - dz - z
                error = max(abs(rx), abs(ry), abs(rz))
                if error < 1e-6:
                    break
                x, y, z = x + .5*rx, y + .5*ry, z + .5*rz
        if not np.isfinite(error) or error >= 1e-4:
            failures += 1
        result[p, 0], result[p, 1], result[p, 2] = x, y, z
    return result, failures



@njit(parallel=True, cache=True)
def _sample_cubic_vector(coefficients, coords):
    result = np.empty((coords.shape[0], 3), dtype=np.float32)
    for p in prange(coords.shape[0]):
        x, y, z = _cubic_point(coefficients, coords[p, 0], coords[p, 1], coords[p, 2])
        result[p, 0] = x
        result[p, 1] = y
        result[p, 2] = z
    return result



@njit(cache=True, parallel=True)
def _expand_cubic_lines(lines, size, stride, expanded):
    indices = np.empty((size, 4), dtype=np.int64)
    weights = np.empty((size, 4), dtype=np.float64)
    for i in range(size):
        taps, values = _cubic_axis(i / stride, lines.shape[1])
        for k in range(4):
            indices[i, k] = taps[k]
            weights[i, k] = values[k]
    for row in prange(lines.shape[0]):
        for i in range(size):
            value = 0.
            for k in range(4):
                value += weights[i, k] * lines[row, indices[i, k]]
            expanded[row, i] = value
    return expanded

