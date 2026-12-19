"""SPM 26.10.01 Coregister: Estimate (rigid registration by joint-histogram cost)."""

from dataclasses import dataclass
import math

import numpy as np
from numba import get_num_threads

from ..io.geometry import nibabel_affine_to_spm, spm_affine_to_nibabel, validate_affine
from ..kernels.coregister import (
    _convolve_columns,
    _convolve_rows,
    _histogram_cost,
    _intensity_histogram,
    _intensity_range,
    _quantize_uint8,
)
from ..kernels.histogram import RAN_TABLE, joint_histogram
from .realign import _rigid_matrix
from .smooth import _smoothing_kernel, smooth_volume

_EPS = np.finfo(np.float64).eps
_COST_IDS = {"nmi": 0, "mi": 1, "ecc": 2, "ncc": 3}
_DEFAULT_DITHER_SEED = 42
_GOLD = (1.0 + math.sqrt(5.0)) / 2.0
_GOLD1 = 1.0 - (math.sqrt(5.0) - 1.0) / 2.0


@dataclass(frozen=True)
class CoregistrationResult:
    """Rigid parameters, their matrix, and the source affine after registration.

    ``parameters`` and ``transform`` follow ``spm_coreg``: voxels of the
    reference map to voxels of the source through
    ``inv(source_affine) @ transform @ reference_affine`` in SPM's one-based
    voxel convention. ``source_affine`` is the updated zero-based voxel-to-world
    matrix, i.e. ``inv(transform) @ original_source_affine`` in world space.
    """

    parameters: np.ndarray
    transform: np.ndarray
    source_affine: np.ndarray
    cost: float


def to_uint8(data, accuracy=0.0, *, seed=_DEFAULT_DITHER_SEED, dither=True):
    """Scale an image to bytes as SPM's loaduint8 does.

    ``accuracy`` is the stored-integer step (the slope for integer data, else
    zero). Integer data are dithered by uniform noise of that size before
    rounding. SPM uses a legacy MATLAB generator for the noise; a seeded NumPy
    generator is used here, so exact bytes differ while the statistics match.
    Disable dithering to test its effect with the same intensity range.
    """
    image = np.ascontiguousarray(data, dtype=np.float64)
    values = image.ravel()
    minimum, maximum = _intensity_range(values)
    if not np.isfinite(minimum):
        raise ValueError("The image contains no finite voxels.")
    maximum += accuracy
    if not maximum > minimum:
        raise ValueError("The image has no intensity range.")

    # A second pass lets a few hot spots saturate: the top 0.01% of voxels are ignored.
    bins = 2048
    counts = _intensity_histogram(values, (maximum - minimum) / (bins - 1) - minimum,
                                  (bins - 1) / (maximum - minimum), get_num_threads())
    above = np.nonzero(np.cumsum(counts) / counts.sum() > 0.9999)[0]
    cut = (above[0] + 1) if above.size else bins
    maximum = (minimum * bins - maximum + cut * (maximum - minimum)) / (bins - 1)
    if not maximum > minimum:
        raise ValueError(
            "The robust intensity maximum collapsed onto the minimum; the image has an extreme "
            "outlier that leaves almost all voxels in the lowest histogram bin."
        )

    noise = np.random.default_rng(seed).random(values.size) if dither and accuracy != 0 else np.empty(0)
    return _quantize_uint8(values, minimum, 255.0 / (maximum - minimum),
                           noise, accuracy).reshape(image.shape)


def smooth_uint8(volume, voxel_sizes, separation):
    """Smooth bytes towards the final sampling distance, as spm_coreg's smooth_uint8."""
    voxel_sizes = np.asarray(voxel_sizes, dtype=np.float64)
    fwhm = np.sqrt(np.maximum(separation ** 2 - voxel_sizes ** 2, 0.0)) / voxel_sizes
    kernels = tuple(
        _smoothing_kernel(width, normalize=True, radius=math.ceil(2 * width)) for width in fwhm
    )
    smoothed = smooth_volume(volume.astype(np.float64), kernels)
    return np.fmax(np.fmin(np.floor(smoothed + 0.5), 255.0), 0.0).astype(np.uint8)


def _fit_quadratic(positions, values, origin):
    offset = np.asarray(positions, dtype=np.float64) - origin
    basis = np.column_stack((np.ones(3), offset, offset ** 2))
    return np.linalg.pinv(basis) @ np.asarray(values, dtype=np.float64)


def _bracket(evaluate, f0):
    t = [[0.0, f0], [1.0, evaluate(1.0)]]
    if t[1][1] > t[0][1]:
        t[0], t[1] = t[1], t[0]
    new = t[1][0] + _GOLD * (t[1][0] - t[0][0])
    t.append([new, evaluate(new)])

    while t[1][1] > t[2][1]:
        pol = _fit_quadratic([point[0] for point in t], [point[1] for point in t], t[1][0])
        if pol[2] > 0:
            step = -pol[1] / (2 * pol[2] + _EPS)
            if step > (1 + _GOLD) * (t[2][0] - t[1][0]):
                step = (1 + _GOLD) * (t[2][0] - t[1][0])
            position = t[1][0] + step
        else:
            position = t[2][0] + _GOLD * (t[2][0] - t[1][0])
        u = [position, evaluate(position)]

        if (t[1][0] < u[0]) == (u[0] < t[2][0]):
            if u[1] < t[2][1]:
                t[0], t[1] = t[1], u
                return t
            if u[1] > t[1][1]:
                t[2] = u
                return t
        t[0], t[1], t[2] = t[1], t[2], u
    return t


def _search(evaluate, t, tolerance):
    distance = math.inf
    previous = math.inf
    t = sorted(t, key=lambda point: point[1])
    low = min(point[0] for point in t)
    high = max(point[0] for point in t)

    for _ in range(128):
        if abs(t[0][0] - 0.5 * (low + high)) + 0.5 * (high - low) <= 2 * tolerance:
            return t[0][1], t[0][0]
        before_previous, previous = previous, distance
        pol = _fit_quadratic([point[0] for point in t], [point[1] for point in t], t[0][0])
        distance = -pol[1] / (2 * pol[2] + _EPS)
        position = t[0][0] + distance
        margin = 2 * _EPS * abs(t[0][0]) + _EPS
        if (abs(distance) > abs(before_previous) / 2 or position < low + margin
                or position > high - margin or pol[2] <= 0):
            if t[0][0] >= 0.5 * (low + high):
                distance = _GOLD1 * (low - t[0][0])
            else:
                distance = _GOLD1 * (high - t[0][0])
            position = t[0][0] + distance
        u = [position, evaluate(position)]

        if u[1] <= t[0][1]:
            if u[0] >= t[0][0]:
                low = t[0][0]
            else:
                high = t[0][0]
            t[2], t[1], t[0] = t[1], t[0], u
        else:
            if u[0] < t[0][0]:
                low = u[0]
            else:
                high = u[0]
            if u[1] <= t[1][1]:
                t[2], t[1] = t[1], u
            elif u[1] <= t[2][1]:
                t[2] = u
    return t[0][1], t[0][0]


def _line_minimum(point, direction, function, value, tolerance_scale):
    def evaluate(position):
        return function(point + position * direction)

    tolerance = 1.0 / math.sqrt(np.sum((direction / tolerance_scale) ** 2))
    bracket = _bracket(evaluate, value)
    value, best = _search(evaluate, bracket, tolerance)
    direction = direction * best
    return point + direction, direction, value


def powell(point, directions, tolerance_scale, function):
    """Port of spm_powell: conjugate-direction minimisation with parabolic line searches."""
    point = np.asarray(point, dtype=np.float64).copy()
    directions = np.asarray(directions, dtype=np.float64).copy()
    tolerance_scale = np.asarray(tolerance_scale, dtype=np.float64)
    value = function(point)
    for _ in range(512):
        biggest = len(point) - 1
        start = point.copy()
        value_start = value
        largest_drop = 0.0
        for i in range(len(point)):
            previous_value = value
            point, _, value = _line_minimum(point, directions[:, i], function, value, tolerance_scale)
            if abs(previous_value - value) > largest_drop:
                largest_drop = abs(previous_value - value)
                biggest = i
        if (len(point) == 1
                or math.sqrt(np.sum(((point - start) / tolerance_scale) ** 2)) < 1
                or abs((value - value_start) / (value + value_start)) < 1e-6):
            return point, value
        extrapolated = function(2.0 * point - start)
        if extrapolated < value:
            point, directions[:, biggest], value = _line_minimum(
                point, point - start, function, value, tolerance_scale
            )
    raise RuntimeError("Too many Powell iterations in coregistration.")


class CoregistrationProblem:
    """Joint-histogram objective between a fixed reference and a moved source image."""

    def __init__(self, reference, reference_affine, source, source_affine, *, separation_mm=(4, 2),
                 smoothing_fwhm=(7, 7), cost="nmi", reference_step=0.0, source_step=0.0,
                 seed=_DEFAULT_DITHER_SEED, dither=True):
        if cost not in _COST_IDS:
            raise ValueError("Coregistration cost must be 'nmi', 'mi', 'ecc' or 'ncc'.")
        self.separation = tuple(float(s) for s in np.atleast_1d(separation_mm))
        if not self.separation or any(not np.isfinite(s) or s <= 0 for s in self.separation):
            raise ValueError("Coregistration separations must be positive and finite.")
        fwhm = np.asarray(smoothing_fwhm, dtype=np.float64)
        if fwhm.shape != (2,) or not np.all(np.isfinite(fwhm)) or np.any(fwhm < 0):
            raise ValueError("The histogram smoothing FWHM must be two nonnegative values.")
        for image in (reference, source):
            if np.ndim(image) != 3:
                raise ValueError("Coregistration needs 3D (X, Y, Z) images.")

        self.cost_id = _COST_IDS[cost]
        self.reference_mat = nibabel_affine_to_spm(validate_affine(reference_affine))
        self.source_mat = nibabel_affine_to_spm(validate_affine(source_affine))
        self.reference_voxels = np.sqrt((self.reference_mat[:3, :3] ** 2).sum(axis=0))
        source_voxels = np.sqrt((self.source_mat[:3, :3] ** 2).sum(axis=0))
        final_sep = self.separation[-1]
        self._reference = np.ascontiguousarray(
            smooth_uint8(to_uint8(reference, reference_step, seed=seed, dither=dither),
                         self.reference_voxels, final_sep)
            .transpose(2, 1, 0))
        self._source = np.ascontiguousarray(
            smooth_uint8(to_uint8(source, source_step, seed=seed, dither=dither), source_voxels, final_sep)
            .transpose(2, 1, 0))
        limit = np.ceil(2 * fwhm).astype(int)
        self._kernels = tuple(
            _smoothing_kernel(width, normalize=True, radius=int(radius))
            for width, radius in zip(fwhm, limit)
        )
        self._tls = np.zeros((get_num_threads(), 65536), dtype=np.float64)
        self._histogram = np.zeros(65536, dtype=np.float64)

    def cost(self, parameters, separation):
        """Evaluate the cost; lower is better (negative NMI by default)."""
        matrix = np.linalg.solve(self.source_mat, _rigid_matrix(np.asarray(parameters))) @ self.reference_mat
        steps = (separation / self.reference_voxels).astype(np.float32)
        joint_histogram(matrix.T.ravel(), self._reference, self._source, steps, RAN_TABLE,
                       self._tls, self._histogram)
        H = self._histogram.reshape(256, 256, order="F")
        H = _convolve_columns(H, self._kernels[0])
        H = _convolve_rows(H, self._kernels[1])
        return float(_histogram_cost(H, self.cost_id))

    def estimate(self, initial_parameters=None, tolerance=(0.02, 0.02, 0.02, 0.001, 0.001, 0.001)):
        """Run SPM's coarse-to-fine Powell search from the initial rigid parameters."""
        parameters = np.zeros(6) if initial_parameters is None else np.asarray(initial_parameters, float).ravel()
        scale = np.asarray(tolerance, dtype=np.float64)[:len(parameters)]
        directions = np.diag(scale * 20)
        value = math.nan
        for separation in self.separation:
            parameters, value = powell(parameters, directions, scale,
                                       lambda x, s=separation: self.cost(x, s))
        return parameters, value


def estimate_coregistration(reference, reference_affine, source, source_affine, *,
                            separation_mm=(4, 2), tolerance=(0.02, 0.02, 0.02, 0.001, 0.001, 0.001),
                            smoothing_fwhm=(7, 7), cost="nmi", initial_parameters=None,
                            reference_step=0.0, source_step=0.0, seed=_DEFAULT_DITHER_SEED, dither=True):
    """Register ``source`` to ``reference`` rigidly; the reference stays fixed.

    Affines are zero-based voxel-to-world matrices in millimetres. The
    ``*_step`` arguments give the stored-integer step (the NIfTI slope for
    integer data, otherwise zero), which controls SPM's intensity dithering.
    Set `dither=False` to disable noise while retaining the same intensity range.
    """
    problem = CoregistrationProblem(
        reference, reference_affine, source, source_affine, separation_mm=separation_mm,
        smoothing_fwhm=smoothing_fwhm, cost=cost, reference_step=reference_step,
        source_step=source_step, seed=seed, dither=dither,
    )
    parameters, value = problem.estimate(initial_parameters, tolerance)
    transform = _rigid_matrix(parameters)
    updated = np.linalg.solve(transform, problem.source_mat)
    return CoregistrationResult(parameters, transform, spm_affine_to_nibabel(updated), value)
