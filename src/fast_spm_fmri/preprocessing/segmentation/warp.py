"""Regularized Gauss-Newton deformation on the sampled subject grid."""

import numpy as np
from numba import get_num_threads
from ...kernels.segmentation.warp import (
    _maximum_gradient,
    _warped_points,
    _matching_term,
    _pack_fmg,
)

from .multigrid import ElasticRegularizer, solve_fmg
from .numerics import CosineTransform, conjugate_gradient, invert_cubic_points, linear_interpolate


def interpolate_displacement(displacement, coordinates):
    return np.stack([linear_interpolate(displacement[..., axis], coordinates)
                     for axis in range(3)], axis=-1)




def _central_difference(field, axis):
    indices = np.arange(field.shape[axis])
    upper = np.minimum(indices + 1, indices.size - 1)
    lower = np.maximum(indices - 1, 0)
    return (np.take(field, upper, axis=axis) - np.take(field, lower, axis=axis)) * .5


def _adjoint_difference(field, axis):
    result = -_central_difference(field, axis)
    moved = np.moveaxis(result, axis, 0)
    values = np.moveaxis(field, axis, 0)
    moved[0] -= values[0]
    moved[-1] += values[-1]
    return result


def _cg_step(field, gradient, spacing_mm, regularisation, iteration):
    shape = field.shape[:3]
    axes = [2 * (1 - np.cos(np.pi * np.arange(n) / n)) / size**2
            for n, size in zip(shape, spacing_mm)]
    axes = (axes[0][:, None, None], axes[1][None, :, None], axes[2][None, None, :])
    laplace = sum(axes)
    bend = .1 * 2**max(9 - iteration, 0) * laplace**2
    # Diagonal terms of SPM's elastic operator in physical voxel units.
    penalty = regularisation * np.prod(spacing_mm) * np.stack([
        (bend + .01 * laplace + .05 * axis) * spacing_mm[i]**2 + 1e-4
        for i, axis in enumerate(axes)
    ], axis=-1)

    transform = CosineTransform(shape)

    def transform_components(displacement, operator):
        return np.stack([operator(displacement[..., axis]) for axis in range(3)], axis=-1)

    cross_weight = .05 * regularisation * np.prod(spacing_mm)

    def elastic_cross(value):
        # Reflected boundary differences make the paired cross terms adjoints.
        result = np.zeros_like(value)
        for first, second in ((0, 1), (0, 2), (1, 2)):
            result[..., first] += cross_weight * _adjoint_difference(
                _central_difference(value[..., second], second), first
            )
            result[..., second] += cross_weight * _adjoint_difference(
                _central_difference(value[..., first], first), second
            )
        return result

    def apply(vector):
        coefficients = vector.reshape(field.shape)
        value = transform_components(coefficients, transform.inverse)
        curvature = gradient * (gradient * value).sum(axis=-1, keepdims=True)
        return (penalty * coefficients
                + transform_components(curvature + elastic_cross(value), transform.forward)).ravel()

    def energy(value):
        coefficients = transform_components(value, transform.forward)
        return .5 * (np.sum(penalty * coefficients**2) + np.sum(value * elastic_cross(value)))

    rhs = (transform_components(gradient - elastic_cross(field), transform.forward)
           - penalty * transform_components(field, transform.forward)).ravel()
    preconditioner = 1 / np.broadcast_to(penalty + .01, field.shape).ravel()

    def precondition(vector):
        return vector * preconditioner

    step = conjugate_gradient(apply, rhs, precondition, maxiter=35, rtol=3e-3)
    return transform_components(step.reshape(field.shape), transform.inverse), energy




def _fmg_step(field, gradient, spacing_mm, regularisation, iteration, *, fast=False):
    strength = regularisation * np.prod(spacing_mm)
    weights = strength * np.array([0, 0, .1 * 2**max(9 - iteration, 0), .01, .04])
    operator = ElasticRegularizer(field.shape[:3], spacing_mm, weights)
    momentum = operator.apply(field)

    def energy(value):
        applied = momentum if value is field else operator.apply(value)
        return .5 * np.sum(value * applied, dtype=np.float64)

    from . import native
    if (native.enabled("fmg") and get_num_threads() >= 4 and native.fmg_library()
            and gradient.dtype == np.float32 and momentum.shape == gradient.shape == field.shape
            and field.ndim == 4 and field.shape[-1] == 3 and min(field.shape[:3]) >= 2
            and field.size < 2**29 and np.shape(spacing_mm) == (3,) and weights.shape == (5,)
            and np.all(np.isfinite(weights) & (weights >= 0))
            and np.all(np.isfinite(spacing_mm) & (spacing_mm > 0))):
        hessian = np.empty((*field.shape[:3], 6), np.float32, order="F")
        rhs = np.empty(field.shape, np.float32, order="F")
        _pack_fmg(gradient, momentum, hessian, rhs)
        n = 1 if fast else 2
        return native.fmg(hessian, rhs, spacing_mm, weights, n, n), energy

    gx, gy, gz = np.moveaxis(gradient, -1, 0)
    hessian = np.stack((gx*gx, gy*gy, gz*gz, gx*gy, gx*gz, gy*gz), axis=-1)
    if fast:
        return solve_fmg(hessian, gradient - momentum, spacing_mm, weights, cycles=1, sweeps=1), energy
    return solve_fmg(hessian, gradient - momentum, spacing_mm, weights), energy


def update_deformation(atlas, matrix, selected, field, indices, likelihood, spacing_mm,
                       regularisation, tissue_weights, iteration, solver, previous_energy):
    """Use the last accepted warp penalty as in spm_preproc8 (llr)."""
    current_coords = _warped_points(selected, field.reshape(-1, 3), indices, matrix)
    base, derivatives = atlas.sample_with_gradient(current_coords)
    gradient = np.zeros((field.size // 3, 3), dtype=np.float64)
    cost = _matching_term(base, derivatives, likelihood, tissue_weights, matrix, indices, gradient)
    gradient = gradient.reshape(field.shape).astype(np.float32)
    if solver == "cg":
        step, energy = _cg_step(field, gradient, spacing_mm, regularisation, iteration)
    else:
        step, energy = _fmg_step(field, gradient, spacing_mm, regularisation, iteration, fast=solver == "fmg-fast")
    if not np.isfinite(step).all():
        raise RuntimeError("The non-linear deformation solve failed.")
    # The regularizer changes during the first ten iterations. SPM compares
    # the new penalized score to the one actually accepted on the last step.
    baseline = cost + previous_energy
    for factor in .75 ** np.arange(12):
        candidate = np.asarray(field + float(factor) * step, dtype=np.float32)
        candidate_energy = energy(candidate)
        prior = atlas.sample(_warped_points(selected, candidate.reshape(-1, 3), indices, matrix))
        score = _matching_term(prior, derivatives[:0], likelihood, tissue_weights, matrix, indices,
                               gradient.reshape(-1, 3)) + candidate_energy
        if score <= baseline:
            return candidate, baseline - score, prior, candidate_energy
    return field, 0., base, previous_energy


def invert_displacement(field, coordinates, *, coefficients=None):
    """Invert sampled subject displacements by fixed-point iteration."""
    if coefficients is not None:
        result, failures = invert_cubic_points(coefficients, coordinates.reshape(-1, 3))
        if failures:
            raise RuntimeError("Inverse deformation did not converge.")
        return result.reshape(coordinates.shape)
    estimate = coordinates
    for _ in range(120):
        displacement = interpolate_displacement(field, estimate)
        update = coordinates - displacement
        if np.max(np.abs(update - estimate)) < 1e-4:
            return update
        estimate = update
    raise RuntimeError("Inverse deformation did not converge.")
