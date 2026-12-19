"""Tissue-conditioned Gaussian mixture and smooth multiplicative bias."""

from dataclasses import dataclass

import numpy as np
from ...kernels.segmentation.model import (
    _posterior,
    _moments,
    _sum_scores,
    _class_likelihood,
)
from .numerics import conjugate_gradient

COMPONENT_POSTERIOR = 0
TISSUE_POSTERIOR = 1
LIKELIHOOD_ONLY = 2
EM_MOMENTS = 3
BIAS_DERIVATIVES = 4

_TINY = np.finfo(np.float64).eps ** 2
# spm_preproc8 resets randn('state', 0) before the one-time Gaussian split.
# For one channel with [1,1,2,3,4,2] components this consumes exactly 13
# standard normal draws, including the two draws with zero mixing weight.
_SPLIT_NORMALS = np.array([
    -.432564811994831, -1.66558437823810, .125332306474831, .287676420358549,
    -1.14647135068146, 1.19091546564299, 1.18916420165210, -.0376332765933176,
    .327292361408654, .174639142820925, -.186708577681439, .725790548293303,
    -.588316543014189,
])


def logsumexp(values, axis, keepdims=False):
    peak = values.max(axis=axis, keepdims=True)
    result = peak + np.log(np.exp(values - peak).sum(axis=axis, keepdims=True))
    return result if keepdims else result.squeeze(axis=axis)




@dataclass
class TissueMixture:
    tissue: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    weights: np.ndarray
    variance_floor: float
    variance_prior: float
    tissue_weights: np.ndarray

    @classmethod
    def initialise(cls, data, priors):
        raw_variance = float(np.var(data))
        variance_floor = _TINY
        means = []
        for tissue_prior in priors.T:
            weights = tissue_prior.astype(np.float64)
            means.append(np.dot(weights, data) / (weights.sum() + _TINY))
        variance_prior = raw_variance / 36
        pooled = (np.sum(priors * (data[:, None] - means)**2) + variance_prior) / (len(data)+1)
        return cls(np.arange(6), np.asarray(means), np.full(6, max(pooled, variance_floor)), np.ones(6),
                   variance_floor, variance_prior, np.full(6, 1/6))

    def split(self, counts):
        counts = np.asarray(counts, dtype=int)
        tissue = np.repeat(np.arange(6), counts)
        # Custom larger models keep the deterministic NumPy initialization.
        draws = (_SPLIT_NORMALS[:len(tissue)] if len(tissue) <= len(_SPLIT_NORMALS)
                 else np.random.default_rng(42).standard_normal(len(tissue)))
        mixing = 1 / (1 + np.exp(-.25 * (np.asarray(counts) - 1))) - .5
        self.means = (self.means[tissue] + np.sqrt(self.variances[tissue])
                      * mixing[tissue] * draws)
        self.variances = self.variances[tissue] * (1 - mixing[tissue])
        self.weights = 1 / np.asarray(counts)[tissue]
        self.tissue = tissue

    def gaussian_log_density(self, data):
        return (np.log(self.weights) - .5 * np.log(2 * np.pi * self.variances)
                - .5 * (data[:, None] - self.means) ** 2 / self.variances)

    def parameters(self):
        intercept = np.log(self.weights) - .5 * np.log(2 * np.pi * self.variances)
        return self.tissue, self.means, .5 / self.variances, intercept, self.tissue_weights

    def _evaluate(self, data, prior, mode):
        from . import native
        params = self.parameters()
        if (native.enabled("em") and native.library()
                and prior.dtype == np.float32 and prior.flags.c_contiguous
                and prior.shape == (len(data), 6) and native.standard(data, *params)):
            if mode == EM_MOMENTS:
                scores, stats, expected = native.moments(data, prior, *params[1:])
                return None, _sum_scores(scores), stats, expected
            if mode == BIAS_DERIVATIVES:
                result = native.bias_derivatives(data, prior, *params[1:])
                if result is not None:
                    derivatives, scores = result
                    return derivatives, _sum_scores(scores), None, None
            if mode == LIKELIHOOD_ONLY:
                scores = native.likelihood(data, prior, *params[1:])
                if scores is not None:
                    return np.empty((len(data), 0), dtype=np.float64), _sum_scores(scores), None, None
        return _posterior(data, prior, *params, mode)

    def responsibilities(self, data, prior, *, mode=COMPONENT_POSTERIOR):
        output, score, _, _ = self._evaluate(data, prior, mode)
        return output, score

    def em_step(self, data, prior):
        """Update from block statistics without materializing all posteriors."""
        _, score, partial, expected = self._evaluate(data, prior, EM_MOMENTS)
        self._update_parameters(partial.sum(axis=0), expected.sum(axis=0))
        return score

    def update(self, data, posterior, prior):
        self._update_parameters(*_moments(data, posterior, prior, self.tissue_weights, self.means))

    def _update_parameters(self, moments, expected):
        mass, first, second = moments
        # SPM starts the zeroth moment at eps^2 and adds it again for
        # means and mixing fractions. Keep centered moments for stability.
        mass = mass + _TINY
        mean = first / (mass + _TINY)
        centered = second + _TINY * self.means**2 - mass * (first / mass - self.means)**2
        self.means = mean
        self.variances = np.maximum((np.maximum(centered, 0.) + self.variance_prior) / (mass + 1),
                                    self.variance_floor)
        class_mass = np.bincount(self.tissue, weights=mass, minlength=6)
        mix_mass = np.bincount(self.tissue, weights=mass + _TINY, minlength=6)
        self.weights = (mass + _TINY) / mix_mass[self.tissue]
        weights = (class_mass + 100) / (expected + 600)
        self.tissue_weights = weights / weights.sum()

    def class_likelihood(self, data):
        intercept = np.log(self.weights) - .5 * np.log(2 * np.pi * self.variances)
        return _class_likelihood(data, self.tissue, self.means, .5 / self.variances, intercept)




class BiasBasis:
    """SPM's low-frequency orthonormal DCT basis evaluated at sampled voxels."""

    def __init__(self, shape, stride, voxel_sizes, fwhm_mm, bias_regularisation):
        self.shape = tuple(shape)
        self.axes = []
        penalties = []
        for size, step, voxel in zip(shape, stride, voxel_sizes):
            scale = size * voxel / fwhm_mm
            frequency = np.arange(min(size, int(np.ceil(2 * scale))))
            positions = np.arange(0, size, step)
            basis = np.sqrt(2 / size) * np.cos(np.pi / size * (positions[:, None] + .5) * frequency)
            basis[:, 0] /= np.sqrt(2)
            self.axes.append(basis)
            penalties.append(voxel * np.exp(2 * (frequency / scale)**2))
        self.penalty = bias_regularisation * np.einsum("i,j,k->ijk", *penalties)
        self.coefficients = np.zeros_like(self.penalty)
        self.products = None
        self._projection_paths = {}
        self._buffers = None

    def _contract(self, equation, axes, data):
        key = equation, tuple(a.shape for a in axes)
        if key not in self._projection_paths:
            self._projection_paths[key] = np.einsum_path(equation, *axes, data, optimize="greedy")[0]
        return np.einsum(equation, *axes, data, optimize=self._projection_paths[key])

    def spatial(self, coefficients):
        return self._contract("ia,jb,kc,abc->ijk", self.axes, coefficients)

    def project(self, volume):
        return self._contract("ia,jb,kc,ijk->abc", self.axes, volume)

    def score_penalty(self, coefficients):
        return .5 * np.sum(coefficients**2 * self.penalty)

    def update(self, values, mask, derivatives, model, prior, objective, corrected, log_sum):
        """Return the accepted corrected samples and log-Jacobian sum."""
        if self._buffers is None or self._buffers[0].shape != mask.shape:
            self._buffers = (np.empty(mask.shape), np.empty(mask.shape))
        gradient, curvature = self._buffers
        gradient.fill(0)
        curvature.fill(0)
        gradient[mask] = derivatives[:, 0]
        curvature[mask] = derivatives[:, 1]
        rhs = (self.project(gradient) - self.penalty * self.coefficients).ravel()

        # On small DCT bases, form B.T @ diag(curvature) @ B once using
        # separable products instead of visiting every voxel in every CG step.
        if self.coefficients.size <= 640:
            if self.products is None:
                # B[:,p]*B[:,q] is symmetric. Contract only the unique
                # pairs, then recover the full normal matrix in C order.
                self.products = []
                lookup = []
                for axis in self.axes:
                    n = axis.shape[1]
                    i, j = np.triu_indices(n)
                    self.products.append(np.ascontiguousarray(axis[:, i] * axis[:, j]))
                    index = np.empty((n, n), dtype=np.intp)
                    index[i, j] = index[j, i] = np.arange(len(i))
                    lookup.append(index)
                a, b, c = lookup
                indices = ((a[:, None, None, :, None, None]*self.products[1].shape[1]
                            + b[None, :, None, None, :, None])*self.products[2].shape[1]
                           + c[None, None, :, None, None, :])
                self._gram_index = indices.reshape(rhs.size, rhs.size)
            packed = self._contract("ia,jb,kc,ijk->abc", self.products, curvature)
            gram = packed.ravel()[self._gram_index]
            gram.flat[::rhs.size + 1] += self.penalty.ravel()

            # Match the dense normal-equation solve in spm_preproc8.
            step = np.linalg.solve(gram, rhs).reshape(self.coefficients.shape)
        else:
            def apply(flat):
                shaped = flat.reshape(self.coefficients.shape)
                return (self.project(curvature * self.spatial(shaped)) + self.penalty * shaped).ravel()

            diagonal = self.penalty + max(curvature.mean(), 1e-8)
            step = conjugate_gradient(apply, rhs, lambda v: v / diagonal.ravel(),
                                      maxiter=128, rtol=1e-8).reshape(self.coefficients.shape)
        current = objective - self.score_penalty(self.coefficients)
        for fraction in .5 ** np.arange(12):
            candidate = self.coefficients + fraction * step
            trial = self.spatial(candidate)
            moved = trial[mask]
            with np.errstate(over="ignore", invalid="ignore"):
                trial_values = values * np.exp(moved).astype(np.float32)
            if not np.isfinite(trial_values).all():
                continue
            _, likelihood = model.responsibilities(trial_values, prior, mode=LIKELIHOOD_ONLY)
            jacobian = float(moved.sum())
            if likelihood + jacobian - self.score_penalty(candidate) >= current:
                self.coefficients = candidate
                return trial_values, jacobian
        return corrected, log_sum

    def full_correction(self, voxel_sizes, fwhm_mm, regularisation):
        dense = BiasBasis(self.shape, np.ones(3, dtype=int), voxel_sizes, fwhm_mm, regularisation)
        return np.exp(dense.spatial(self.coefficients)).astype(np.float32)
