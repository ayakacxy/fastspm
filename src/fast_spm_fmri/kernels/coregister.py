"""Parallel Numba kernels for SPM-aligned joint-histogram coregistration."""

import math

from numba import njit, prange
import numpy as np

_EPS = np.finfo(np.float64).eps


@njit(cache=True, parallel=True, fastmath=False)
def _intensity_range(values):
    minimum = np.inf
    maximum = -np.inf
    for i in prange(values.size):
        value = values[i]
        if np.isfinite(value):
            minimum = min(minimum, value)
            maximum = max(maximum, value)
    return minimum, maximum


@njit(cache=True, parallel=True, fastmath=False)
def _intensity_histogram(values, offset, scale, workers):
    bins = 2048
    partitions = min(workers, values.size)
    counts = np.zeros((partitions, bins), dtype=np.int64)
    for part in prange(partitions):
        start = part * values.size // partitions
        stop = (part + 1) * values.size // partitions
        for i in range(start, stop):
            if np.isfinite(values[i]):
                index = math.floor((values[i] + offset) * scale + 0.5)
                counts[part, min(max(index, 1), bins) - 1] += 1
    return counts.sum(axis=0)


@njit(cache=True, parallel=True, fastmath=False)
def _quantize_uint8(values, minimum, scale, dither, accuracy):
    output = np.empty(values.size, dtype=np.uint8)
    for i in prange(values.size):
        value = values[i] - minimum
        if dither.size:
            value += dither[i] * accuracy
        value *= scale
        if np.isnan(value) or value >= 255:
            output[i] = 255
        elif value <= 0:
            output[i] = 0
        else:
            output[i] = math.floor(value + 0.5)
    return output


@njit(cache=True, parallel=True, fastmath=False)
def _convolve_columns(H, kernel):
    rows, columns = H.shape
    size = kernel.size
    out = np.zeros((rows, columns + size - 1), dtype=np.float64)
    for i in prange(rows):
        for j in range(columns):
            value = H[i, j]
            if value != 0.0:
                for m in range(size):
                    out[i, j + m] += value * kernel[m]
    return out


@njit(cache=True, parallel=True, fastmath=False)
def _convolve_rows(H, kernel):
    rows, columns = H.shape
    size = kernel.size
    out_rows = rows + size - 1
    out = np.zeros((out_rows, columns), dtype=np.float64)
    # Gather per output row in ascending source-row order to match exact FP sum
    # while keeping innermost writes contiguous along columns.
    for out_i in prange(out_rows):
        i_lo = max(0, out_i - size + 1)
        i_hi = min(rows, out_i + 1)
        for i in range(i_lo, i_hi):
            w = kernel[out_i - i]
            for j in range(columns):
                value = H[i, j]
                if value != 0.0:
                    out[out_i, j] += value * w
    return out


@njit(cache=True, parallel=True, fastmath=False)
def _histogram_cost(H, cost_id):
    rows, columns = H.shape
    total = 0.0
    for j in range(columns):
        for i in range(rows):
            total += H[i, j] + 2.220446049250313e-16
    if cost_id == 0:
        column_sums = np.empty(columns, dtype=np.float64)
        col_entropies = np.empty(columns, dtype=np.float64)
        # spm_coreg reduces joint entropy down each column, then across columns.
        # Parallelize the expensive log2 evaluations per column while keeping exact
        # column-major accumulation order for total, column_sums, row_sums and joint.
        for j in prange(columns):
            cs = 0.0
            entropy = 0.0
            for i in range(rows):
                value = (H[i, j] + _EPS) / total
                cs += value
                entropy += value * math.log2(value)
            column_sums[j] = cs
            col_entropies[j] = entropy

        row_sums = np.empty(rows, dtype=np.float64)
        for i in prange(rows):
            rs = 0.0
            for j in range(columns):
                rs += (H[i, j] + _EPS) / total
            row_sums[i] = rs

        joint = 0.0
        first = 0.0
        for j in range(columns):
            joint += col_entropies[j]
            first += column_sums[j] * math.log2(column_sums[j])
        second = 0.0
        for i in range(rows):
            second += row_sums[i] * math.log2(row_sums[i])
        return -(first + second) / joint

    normalised = np.empty_like(H)
    column_sums = np.zeros(columns)  # sum(H, 1)
    row_sums = np.zeros(rows)        # sum(H, 2)
    for i in range(rows):
        for j in range(columns):
            value = (H[i, j] + 2.220446049250313e-16) / total
            normalised[i, j] = value
            column_sums[j] += value
            row_sums[i] += value

    if cost_id == 3:
        mean_row = 0.0
        for i in range(rows):
            mean_row += row_sums[i] * (i + 1)
        mean_col = 0.0
        for j in range(columns):
            mean_col += column_sums[j] * (j + 1)
        var_row = 0.0
        for i in range(rows):
            var_row += row_sums[i] * ((i + 1) - mean_row) ** 2
        var_col = 0.0
        for j in range(columns):
            var_col += column_sums[j] * ((j + 1) - mean_col) ** 2
        covariance = 0.0
        for i in range(rows):
            for j in range(columns):
                covariance += normalised[i, j] * ((i + 1) - mean_row) * ((j + 1) - mean_col)
        return -covariance / (math.sqrt(var_row) * math.sqrt(var_col))

    marginal = 0.0
    for j in range(columns):
        marginal += column_sums[j] * math.log2(column_sums[j])
    for i in range(rows):
        marginal += row_sums[i] * math.log2(row_sums[i])

    mutual = 0.0
    for i in range(rows):
        for j in range(columns):
            value = normalised[i, j]
            mutual += value * math.log2(value / (row_sums[i] * column_sums[j]))
    if cost_id == 1:
        return -mutual
    return 2.0 * mutual / marginal
