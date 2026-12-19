"""Numba kernels for TPM histogram likelihood and affine Gauss-Newton system."""

import math

from numba import njit, prange
import numpy as np


@njit(cache=True, parallel=True)
def _histogram_counts(indices, priors, density, evaluate, counts):
    blocks = counts.shape[0]
    score = 0.
    for block in prange(blocks):
        local = counts[block]
        for b in range(256):
            for k in range(6):
                local[b, k] = 0.
        subtotal = 0.
        for row in range(block * 8192, min(len(indices), (block + 1) * 8192)):
            index = indices[row]
            probability = np.finfo(np.float64).eps
            for k in range(6):
                probability += density[index, k] * priors[row, k]
            for k in range(6):
                local[index, k] += density[index, k] * priors[row, k] / probability
            if evaluate:
                subtotal += np.log(probability)
        score += subtotal
    return counts.sum(axis=0), score



@njit(cache=True, parallel=True)
def _affine_system(points, bins, priors, derivative, density):
    """Accumulate the affine normal equations before the parameter transform."""
    blocks = (len(points) + 4095) // 4096
    normal = np.zeros((blocks, 12, 12))
    gradient = np.zeros((blocks, 12))
    for block in prange(blocks):
        row = np.empty(12)
        for i in range(block * 4096, min(len(points), (block + 1) * 4096)):
            denominator = 0.
            for k in range(6):
                denominator += density[bins[i], k] * priors[i, k]
            for axis in range(3):
                slope = 0.
                for k in range(6):
                    slope += derivative[i, k, axis] * density[bins[i], k]
                for j in range(4):
                    row[4 * axis + j] = slope / denominator * points[i, j]
            for j in range(12):
                gradient[block, j] += row[j]
                for k in range(12):
                    normal[block, j, k] += row[j] * row[k]
    return normal.sum(axis=0), gradient.sum(axis=0)

