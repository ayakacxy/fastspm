"""Numba kernels for Gaussian mixture posteriors, EM moments, and bias derivatives."""

import math

from numba import njit, prange
import numpy as np

COMPONENT_POSTERIOR = 0
TISSUE_POSTERIOR = 1
LIKELIHOOD_ONLY = 2
EM_MOMENTS = 3
BIAS_DERIVATIVES = 4
_TINY = np.finfo(np.float64).eps ** 2


@njit(cache=True, parallel=True)
def _posterior(values, prior, tissue, means, precisions, intercept, weights, mode):
    columns = len(tissue) if mode == COMPONENT_POSTERIOR else (6 if mode == TISSUE_POSTERIOR else 0)
    if mode == BIAS_DERIVATIVES:
        columns = 2
    output = np.zeros((len(values), columns), dtype=np.float64)
    total = 0.
    blocks = (len(values) + 2047) // 2048
    count = blocks if mode == EM_MOMENTS else 0
    partial = np.zeros((count, 3, len(tissue)))
    expected = np.zeros((count, 6))
    for block in prange(blocks):
        logits = np.empty(len(tissue))
        weighted_prior = np.empty(6)
        subtotal = 0.
        for i in range(block * 2048, min((block + 1) * 2048, len(values))):
            normalization = 0.
            for k in range(6):
                probability = prior[i, k] * weights[k]
                weighted_prior[k] = probability
                normalization += probability
            if mode == TISSUE_POSTERIOR and not np.isfinite(values[i]):
                for k in range(6):
                    output[i, k] = weighted_prior[k] / normalization
                continue
            # Component peaks are bounded by the variance floor. Evaluate
            # ordinary intensities directly and shift the far tails only.
            mass = 0.
            peak = 0.
            for k in range(len(tissue)):
                error = values[i] - means[k]
                density = np.exp(intercept[k] - error * error * precisions[k])
                logits[k] = density * weighted_prior[tissue[k]]
                mass += logits[k]
            if mass < 1e-250:
                peak = -np.inf
                for k in range(len(tissue)):
                    error = values[i] - means[k]
                    logits[k] = intercept[k] - error * error * precisions[k]
                    if weighted_prior[tissue[k]] == 0:
                        logits[k] = -np.inf
                    peak = max(peak, logits[k])
                mass = 0.
                for k in range(len(tissue)):
                    logits[k] = np.exp(logits[k] - peak) * weighted_prior[tissue[k]]
                    mass += logits[k]
            if mode == EM_MOMENTS:
                for k in range(6):
                    expected[block, k] += prior[i, k] / normalization
                for k in range(len(tissue)):
                    q = logits[k] / mass
                    error = values[i] - means[k]
                    partial[block, 0, k] += q
                    partial[block, 1, k] += q * values[i]
                    partial[block, 2, k] += q * error * error
            elif mode == BIAS_DERIVATIVES:
                first = second = 0.
                for k in range(len(tissue)):
                    precision = logits[k] / mass * (2 * precisions[k])
                    first += precision * (means[k] - values[i])
                    second += precision
                output[i, 0] = 1 + values[i] * first
                output[i, 1] = 1 + values[i] * values[i] * second
            elif mode == COMPONENT_POSTERIOR:
                for k in range(len(tissue)):
                    output[i, k] = logits[k] / mass
            elif mode == TISSUE_POSTERIOR:
                for k in range(len(tissue)):
                    output[i, tissue[k]] += logits[k] / mass
            subtotal += peak + np.log(mass / normalization)
        total += subtotal
    return output, total, partial, expected



@njit(cache=True, parallel=True)
def _moments(data, posterior, prior, weights, means):
    blocks = (len(data) + 2047) // 2048
    components = posterior.shape[1]
    partial = np.zeros((blocks, 3, components))
    expected = np.zeros((blocks, 6))
    for block in prange(blocks):
        for i in range(block * 2048, min((block + 1) * 2048, len(data))):
            denominator = 0.
            for k in range(6):
                denominator += prior[i, k] * weights[k]
            for k in range(6):
                expected[block, k] += prior[i, k] / denominator
            value = data[i]
            for k in range(components):
                mass = posterior[i, k]
                error = value - means[k]
                partial[block, 0, k] += mass
                partial[block, 1, k] += mass * value
                partial[block, 2, k] += mass * error * error
    return partial.sum(axis=0), expected.sum(axis=0)



@njit(cache=True, parallel=True)
def _sum_scores(scores):
    # Match the same prange reduction as the portable 2048-voxel blocks.
    total = 0.
    for block in prange(len(scores)):
        total += scores[block]
    return total



@njit(cache=True, parallel=True)
def _class_likelihood(data, tissue, means, precision, intercept):
    output = np.zeros((len(data), 6))
    for block in prange((len(data) + 2047) // 2048):
        logits = np.empty(len(tissue))
        for i in range(block * 2048, min((block + 1) * 2048, len(data))):
            peak = -np.inf
            for k in range(len(tissue)):
                error = data[i] - means[k]
                logits[k] = intercept[k] - error * error * precision[k]
                peak = max(peak, logits[k])
            for k in range(len(tissue)):
                output[i, tissue[k]] += np.exp(logits[k] - peak)

    return output

