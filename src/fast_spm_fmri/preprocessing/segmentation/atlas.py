"""Tissue probability priors and T1-to-atlas affine estimation."""

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from ...kernels.segmentation.atlas import (
    _histogram_counts,
    _affine_system,
)
from .numerics import sample_tissues

from ...io import load_nifti


@dataclass
class TissueAtlas:
    log_priors: np.ndarray
    affine: np.ndarray
    lower_background: np.ndarray
    upper_background: np.ndarray

    @property
    def shape(self):
        return self.log_priors.shape[:3]

    @classmethod
    def from_nifti(cls, path):
        resolved = Path(path).resolve()
        stat = resolved.stat()
        return _load_cached_atlas(str(resolved), stat.st_mtime_ns, stat.st_size)

    def sample(self, coordinates):
        """Sample the SPM log-TPM with quadratic splines and normalize the six priors."""
        shape = coordinates.shape[:-1]
        priors, _ = sample_tissues(self.log_priors, coordinates.reshape(-1, 3),
                                  self.lower_background, self.upper_background)
        return priors.reshape(*shape, 6)

    def sample_with_gradient(self, points):
        """Return normalized priors and derivatives in atlas voxel coordinates."""
        return sample_tissues(self.log_priors, points, self.lower_background,
                              self.upper_background, True)


@lru_cache(maxsize=2)
def _load_cached_atlas(resolved_path, mtime_ns, size):
    image = load_nifti(resolved_path)
    if len(image.shape) != 4 or image.shape[3] != 6 or min(image.shape[:3]) < 2:
        raise ValueError("The TPM must have six tissue volumes and three nondegenerate axes.")
    data = image.frames(dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("The TPM contains nonfinite probabilities.")
    data = np.clip(data, 0, 1)
    data /= np.maximum(data.sum(axis=-1, keepdims=True), 1)
    lower = np.ascontiguousarray(data[:, :, 0].mean(axis=(0, 1)), dtype=np.float32)
    upper = np.ascontiguousarray(data[:, :, -1].mean(axis=(0, 1)), dtype=np.float32)
    log_priors = np.ascontiguousarray(np.log(data + 1e-4))
    for arr in (log_priors, lower, upper):
        arr.setflags(write=False)
    return TissueAtlas(log_priors, image.affine, lower, upper)


def transform_points(affine, points):
    return points @ affine[:3, :3].T + affine[:3, 3]


def point_grid(shape):
    return np.moveaxis(np.indices(shape, dtype=np.float32), 0, -1)


# MNI affine prior in SPM's rotation/stretch coordinates.
_MEAN = np.r_[np.zeros(6), .0667, .0039, .0008, .0333, .0071, .1071]
_PRIOR = np.eye(12) * 1e-5
_PRIOR[6:, 6:] = 1e4 * np.array([
    [.0902, -.0345, -.0106, -.0025, -.0005, -.0163],
    [-.0345, .7901, .3883, .0041, -.0103, -.0116],
    [-.0106, .3883, 2.2599, .0113, .0396, -.006],
    [-.0025, .0041, .0113, .0925, .0471, -.044],
    [-.0005, -.0103, .0396, .0471, .2964, -.0062],
    [-.0163, -.0116, -.006, -.044, -.0062, .1144],
])
_ROTATION = (np.array([1, 2, 2]), np.array([0, 0, 1]))
_STRETCH = (np.array([0, 1, 2, 1, 2, 2]), np.array([0, 0, 0, 1, 1, 2]))


def _affine_from_parameters(parameters):
    rotation = np.zeros((3, 3))
    rotation[_ROTATION] = -parameters[3:6]
    skew = rotation - rotation.T
    angle = np.linalg.norm(parameters[3:6])
    r = np.eye(3) + np.sinc(angle / np.pi) * skew + .5 * np.sinc(angle / (2*np.pi))**2 * (skew @ skew)
    stretch = np.zeros((3, 3))
    stretch[_STRETCH] = parameters[6:]
    log_stretch = stretch + stretch.T - np.diag(stretch.diagonal())
    eigenvalues, eigenvectors = np.linalg.eigh(log_stretch)
    affine = np.eye(4)
    affine[:3, :3] = (eigenvectors * np.exp(eigenvalues)) @ eigenvectors.T @ r
    affine[:3, 3] = parameters[:3]
    return affine


def _affine_parameters(affine):
    linear = affine[:3, :3]
    eigenvalues, eigenvectors = np.linalg.eigh(linear @ linear.T)
    stretch = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
    log_stretch = (eigenvectors * (.5*np.log(eigenvalues))) @ eigenvectors.T
    rotation = np.linalg.solve(stretch, linear)
    angle = np.arccos(np.clip((np.trace(rotation)-1)/2, -1, 1))
    log_rotation = (rotation-rotation.T) / (2*np.sinc(angle/np.pi))
    return np.r_[affine[:3, 3], -log_rotation[_ROTATION], log_stretch[_STRETCH]]




_HIST_SIGMA = 4 / np.sqrt(8 * np.log(2))
_HIST_KERNEL = np.array([math.erf((x + .5) / (np.sqrt(2) * _HIST_SIGMA))
                         - math.erf((x - .5) / (np.sqrt(2) * _HIST_SIGMA))
                         for x in np.arange(-15, 16)]) / 2


def _histogram_likelihood(indices, priors, initial):
    blocks = (len(indices) + 8191) // 8192
    counts_buf = np.empty((blocks, 256, 6), dtype=np.float64)
    density = initial
    previous = 0.
    for iteration in range(32):
        counts, score = _histogram_counts(indices, priors, density, iteration % 4 == 3, counts_buf)
        counts += np.finfo(float).eps
        regularized = counts + np.finfo(float).eps
        smooth = np.column_stack([np.convolve(column, _HIST_KERNEL, mode="same") for column in regularized.T])
        smooth /= regularized.sum()
        density = smooth / (smooth.sum(axis=1, keepdims=True) * smooth.sum(axis=0))
        if iteration % 4 == 3:
            if (score - previous) / counts.sum() < 1e-5:
                break
            previous = score
    return density, float(np.sum(counts * np.log(density))), counts.sum()




def _affine_bins(sampled, intensity_step):
    """SPM maff8: obtain the clipping limits from the 4000-bin cumulative histogram."""
    finite = np.isfinite(sampled)
    mask = finite & (sampled != 0)
    values = sampled[mask].astype(np.float64)
    usable = values[values != -3024]
    if usable.size < 32:
        raise ValueError("The T1 has too few samples for affine estimation.")
    lo, hi = float(sampled[finite].min()), float(sampled[finite].max())
    if hi <= lo:
        raise ValueError("The T1 intensities have no usable range.")
    width = (hi-lo)/3999
    indices = np.floor((usable-lo)/width + .5).astype(int)
    cumulative = np.bincount(indices, minlength=4000).cumsum()
    bounds = np.searchsorted(cumulative, np.array([.0005, .9995])*usable.size, side="right")
    low, high = lo + width*bounds
    if high <= low:
        raise ValueError("The T1 intensities have no usable range.")
    if intensity_step:
        values += np.random.default_rng(42).uniform(-.5, .5, values.size)*intensity_step
    bins = np.floor(np.clip((values-low) * 255 / (high-low), 0, 255) + .5).astype(int)
    return mask, bins


def _fit_affine(volume, affine, atlas, initial, spacing, fwhm, iterations, intensity_step):
    inverse_atlas = np.linalg.inv(atlas.affine)
    voxel_sizes = np.linalg.norm(affine[:3, :3], axis=0)
    stride = np.maximum(1, np.floor(spacing / voxel_sizes + .5).astype(int))
    sampled = volume[tuple(slice(None, None, step) for step in stride)]
    mask, bins = _affine_bins(sampled, intensity_step)
    points = np.column_stack((transform_points(affine, np.argwhere(mask)*stride), np.ones(len(bins))))
    adjustment = np.prod(np.sqrt(1 + 4*np.pi * ((fwhm + voxel_sizes.mean()) /
                             (np.sqrt(8*np.log(2)) * voxel_sizes * stride))**2))
    precision = _PRIOR * adjustment
    parameters = _affine_parameters(initial) if initial is not None else _MEAN.copy()
    density = np.ones((256, 6))
    score = -np.inf
    step = np.zeros(12)

    for _ in range(iterations):
        updated = False
        for trial_index, factor in enumerate(.5 ** np.arange(12)):
            trial = parameters - factor * step
            matrix = (inverse_atlas @ _affine_from_parameters(trial))[:3]
            coords = points @ matrix.T
            valid = coords[:, 2] >= 0
            if np.count_nonzero(valid) < 32:
                continue
            trial_coords = coords[valid]
            trial_bins = bins[valid]
            # The first trial usually succeeds. Retain its derivatives for
            # the affine normal equations instead of sampling the TPM twice.
            if trial_index == 0:
                priors, derivative = atlas.sample_with_gradient(trial_coords)
            else:
                priors = atlas.sample(trial_coords)
            # spm_maff8 carries h1 into the next trial, including after backtracking.
            density, log_likelihood, mass = _histogram_likelihood(trial_bins, priors, density)
            delta = trial - _MEAN
            trial_score = (log_likelihood - .5 * delta @ precision @ delta) / (mass * np.log(2))
            if abs(trial_score - score) < 1e-4 or (trial_index == 11 and trial_score < score):
                return _affine_from_parameters(trial), score
            if trial_score >= score:
                updated = True
                break
        if not updated:
            break
        score, parameters = trial_score, trial
        if trial_index:
            priors, derivative = atlas.sample_with_gradient(trial_coords)
        curvature, gradient = _affine_system(points[valid], trial_bins, priors, derivative, density)
        transform_gradient = np.empty((12, 12))
        for i in range(12):
            perturb = trial.copy()
            perturb[i] += 1e-7
            next_matrix = (inverse_atlas @ _affine_from_parameters(perturb))[:3]
            transform_gradient[:, i] = ((next_matrix - matrix) / 1e-7).ravel()
        normal = transform_gradient.T @ curvature @ transform_gradient + precision
        rhs = -transform_gradient.T @ gradient + precision @ delta
        step = np.linalg.solve(normal, rhs)
    return _affine_from_parameters(parameters), score


def estimate_affine(volume, affine, atlas, *, iterations=200, sample_mm=3., intensity_step=0.):
    """Estimate the MNI affine with SPM's tissue histogram model and MNI prior."""
    centered = affine.copy()
    centered[:3, 3] -= transform_points(affine, (np.array(volume.shape)-1)/2)
    centred_fit, centred_cost = _fit_affine(volume, centered, atlas, None, 8., 16., iterations, intensity_step)
    header_fit, header_cost = _fit_affine(volume, affine, atlas, None, 8., 16., iterations, intensity_step)
    initial = centred_fit @ centered @ np.linalg.inv(affine) if centred_cost > header_cost else header_fit
    fine, _ = _fit_affine(volume, affine, atlas, initial, sample_mm, 16., iterations, intensity_step)
    result, _ = _fit_affine(volume, affine, atlas, fine, sample_mm, 0., iterations, intensity_step)
    return result
