"""Numba kernels for native-space segmentation coordinate mapping and cleanup."""

from numba import njit, prange
import numpy as np


@njit(cache=True, parallel=True)
def _native_coordinates(displacement, stride, matrix, atlas_matrix, reverse, data, correction,
                        scale, start, stop):
    nx, ny = displacement.shape[:2]
    offsets = np.arange(nx+1) * ny * (stop-start)
    coords = np.empty((offsets[-1], 3))
    adjusted = np.empty(offsets[-1])
    for i in prange(nx):
        row = offsets[i]
        for j in range(ny):
            for k in range(start, stop):
                x = i / stride[0] + displacement[i, j, k, 0]
                y = j / stride[1] + displacement[i, j, k, 1]
                z = k / stride[2] + displacement[i, j, k, 2]
                for c in range(3):
                    reverse[i, j, k, c] = matrix[c, 0]*x + matrix[c, 1]*y + matrix[c, 2]*z + matrix[c, 3]
                value = data[i, j, k]
                for c in range(3):
                    coords[row, c] = (atlas_matrix[c, 0]*x + atlas_matrix[c, 1]*y
                                      + atlas_matrix[c, 2]*z + atlas_matrix[c, 3])
                adjusted[row] = np.float32(value * correction[i, j, k] / scale) if value else np.nan
                row += 1
    return coords, adjusted, offsets



@njit(cache=True, parallel=True)
def _cleanup_probabilities(probabilities, strength, output):
    """Read the original six-neighbour map and write in NIfTI storage order."""
    nx, ny, nz = probabilities.shape[:3]
    for i in prange(nx):
        left, right = max(0, np.int64(i) - 1), min(nx - 1, np.int64(i) + 1)
        for j in range(ny):
            back, front = max(0, j - 1), min(ny - 1, j + 1)
            for k in range(nz):
                low, high = max(0, k - 1), min(nz - 1, k + 1)
                # A one-hot background voxel stays one-hot under multiplicative cleanup.
                if probabilities[i, j, k, 5] == 1 and not (
                    probabilities[i, j, k, 0] or probabilities[i, j, k, 1] or probabilities[i, j, k, 2]
                    or probabilities[i, j, k, 3] or probabilities[i, j, k, 4]
                ):
                    for c in range(6):
                        output[i, j, k, c] = probabilities[i, j, k, c]
                    continue
                total = np.float32(0)
                for c in range(6):
                    value = probabilities[i, j, k, c]
                    if strength:
                        neighbours = (probabilities[left, j, k, c] + probabilities[right, j, k, c]
                                      + probabilities[i, back, k, c] + probabilities[i, front, k, c]
                                      + probabilities[i, j, low, c] + probabilities[i, j, high, c])
                        value *= np.exp(np.float32(strength / 6) * neighbours)
                    total += value
                    output[i, j, k, c] = value
                if strength:
                    for c in range(6):
                        output[i, j, k, c] /= total

