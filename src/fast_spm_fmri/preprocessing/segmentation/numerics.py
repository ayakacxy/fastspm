"""NumPy and Numba numerical primitives for segmentation."""

import numpy as np
from ...kernels.segmentation.numerics import (
    sample_linear,
    _quadratic_axis,
    _sample_tissues_numba,
    _cubic_prefilter_lines,
    _cubic_axis,
    _cubic_point,
    invert_cubic_points,
    _sample_cubic_vector,
    _expand_cubic_lines,
)




def linear_interpolate(volume, coordinates):
    return sample_linear(volume, coordinates.reshape(-1, 3)).reshape(coordinates.shape[:-1])




def sample_tissues(volume, points, lower_background, upper_background, derivative=False):
    from . import native
    args = (volume, points, lower_background, upper_background)
    if native.enabled("tpm") and native.library() and native.compatible(*args):
        return native.sample_six(*args, derivative)
    return _sample_tissues_numba(*args, derivative)




class CosineTransform:
    """Orthogonal DCT-II and inverse from NumPy's real FFT."""

    def __init__(self, shape):
        self.shape = tuple(shape)
        self.phases = tuple(np.exp(-.5j * np.pi * np.arange(n) / n) for n in shape)
        self.scales = tuple(np.r_[1 / np.sqrt(n), np.full(n - 1, np.sqrt(2 / n))] for n in shape)

    def forward(self, values):
        for axis, (n, phase, scale) in enumerate(zip(self.shape, self.phases, self.scales)):
            moved = np.moveaxis(values, axis, -1)
            mirrored = np.concatenate((moved, moved[..., ::-1]), axis=-1)
            coefficients = (.5 * np.fft.rfft(mirrored)[..., :n] * phase).real * scale
            values = np.moveaxis(coefficients, -1, axis)
        return values

    def inverse(self, values):
        for axis, (n, phase, scale) in enumerate(zip(self.shape, self.phases, self.scales)):
            moved = np.moveaxis(values, axis, -1)
            spectrum = np.zeros(moved.shape[:-1] + (n + 1,), dtype=np.complex128)
            spectrum[..., :n] = 2 * (moved / scale) * phase.conj()
            spatial = np.fft.irfft(spectrum, n=2 * n)[..., :n]
            values = np.moveaxis(spatial, -1, axis)
        return values


def conjugate_gradient(apply, rhs, precondition, *, maxiter, rtol):
    estimate = np.zeros_like(rhs)
    residual = rhs.copy()
    threshold = rtol * np.linalg.norm(rhs)
    if np.linalg.norm(residual) <= threshold:
        return estimate
    z = precondition(residual)
    direction = z.copy()
    product = np.dot(residual, z)
    for _ in range(maxiter):
        applied = apply(direction)
        curvature = np.dot(direction, applied)
        if curvature <= 0 or not np.isfinite(curvature):
            raise RuntimeError("The conjugate-gradient system lost positive curvature.")
        step = product / curvature
        estimate += step * direction
        residual -= step * applied
        if np.linalg.norm(residual) <= threshold:
            break
        z = precondition(residual)
        next_product = np.dot(residual, z)
        direction = z + (next_product / product) * direction
        product = next_product
    return estimate




def cubic_coefficients(field):
    coefficients = np.array(field, dtype=np.float64, copy=True)
    for axis in range(3):
        moved = np.ascontiguousarray(np.moveaxis(coefficients, axis, -1))
        if moved.shape[-1] > 1:
            _cubic_prefilter_lines(moved.reshape(-1, moved.shape[-1]))
        coefficients = np.moveaxis(moved, -1, axis)
    return np.ascontiguousarray(coefficients)




def cubic_interpolate(coefficients, coordinates):
    return _sample_cubic_vector(coefficients, coordinates.reshape(-1, 3)).reshape(coordinates.shape)




def cubic_interpolate_grid(coefficients, shape, stride):
    """Expand a regular lattice using three separable cubic passes."""
    result = coefficients
    for step, axis in enumerate(np.argsort(np.asarray(shape) / coefficients.shape[:3])):
        lines = np.ascontiguousarray(np.moveaxis(result, axis, -1))
        flat = lines.reshape(-1, lines.shape[-1])
        expanded = np.empty((len(flat), shape[axis]), dtype=np.float32 if step == 2 else np.float64)
        _expand_cubic_lines(flat, shape[axis], stride[axis], expanded)
        result = np.moveaxis(expanded.reshape((*lines.shape[:-1], shape[axis])), -1, axis)
    return result
