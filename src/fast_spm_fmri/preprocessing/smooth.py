"""Spatial smoothing with the kernel and boundary rules of SPM Smooth."""

import math

import numpy as np

from ..kernels.spatial import _convolve_lines


def _smoothing_kernel(fwhm_vox, *, normalize=True, radius=None):
    sigma = fwhm_vox / math.sqrt(8 * math.log(2))
    if radius is None:
        radius = math.floor(6 * sigma + 0.5)
    variance = sigma * sigma + np.finfo(float).eps
    erf_scale = 1 / math.sqrt(2 * variance)
    exp_scale = -0.5 / variance
    gaussian_scale = math.sqrt(variance / (2 * math.pi))

    # The Gaussian is integrated against the linear spline basis.
    def basis_integral(x):
        return 0.5 * math.erf(erf_scale * x) * x + gaussian_scale * math.exp(exp_scale * x * x)

    half = [max(0, basis_integral(x + 1) + basis_integral(x - 1) - 2 * basis_integral(x))
            for x in range(radius + 1)]
    kernel = np.array(half[:0:-1] + half)
    return kernel / kernel.sum() if normalize else kernel


def spatial_kernels(affine, fwhm_mm, *, normalize=True):
    """Return the three SPM smoothing kernels in x, y, z order."""
    affine = np.asarray(affine, dtype=np.float64)
    if affine.shape != (4, 4):
        raise ValueError("The affine must have shape (4, 4).")
    widths = np.asarray(fwhm_mm, dtype=np.float64)
    if widths.ndim == 0:
        widths = np.repeat(widths, 3)
    if widths.shape != (3,) or not np.all(np.isfinite(widths)) or np.any(widths < 0):
        raise ValueError("FWHM must be a finite nonnegative scalar or a triple in millimetres.")
    voxel_sizes = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.all(np.isfinite(voxel_sizes)) or np.any(voxel_sizes == 0):
        raise ValueError("All three voxel sizes must be finite and positive.")
    return tuple(_smoothing_kernel(width, normalize=normalize) for width in widths / voxel_sizes)


def smooth_volume(volume, kernels):
    """Smooth one XYZ volume; treat nonfinite values as zero and renormalize z edges."""
    source = np.asarray(volume, dtype=np.float64, order="C")
    if source.ndim != 3 or 0 in source.shape:
        raise ValueError("Spatial smoothing requires a nonempty (X, Y, Z) volume.")
    source = np.where(np.isfinite(source), source, 0)
    scratch = np.empty_like(source)
    for axis, kernel in enumerate(kernels):
        if kernel.size == 1:
            if axis != 2 and kernel[0] != 1:
                source *= kernel[0]
            continue
        _convolve_lines(np.moveaxis(source, axis, -1), np.moveaxis(scratch, axis, -1),
                        kernel, axis == 2)
        source, scratch = scratch, source
    return source
