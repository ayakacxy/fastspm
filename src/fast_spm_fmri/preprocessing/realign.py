"""SPM 26.10.01 rigid-motion estimation for one or more fMRI runs."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import local
from pathlib import Path
import math
import os

import numpy as np
from numba import get_num_threads
from ..kernels.realign import (
    _quadratic_prefilter_axis,
    _prefilter_d2_line,
    _convolve_1d_no_norm,
    _convolve_1d_norm,
    _frame_range,
    _estimate_coefficients_stack_d2,
    _quadratic_weights,
    _sample_padded_d2,
    _sample_point_d2,
    _quadratic_indices,
    _sample_quadratic,
    _solve_linear_inplace,
    _inv_4x4_mul,
    _left_mul_inv_rigid_inplace,
    _fit_one_frame,
    _fit_single,
    _accumulate_mean_d2,
    _deletion_influence_indexed,
    _gram_subset,
    _prefilter_d4_line,
    _sample_point_d1,
    _sample_point_d0,
    _reslice_stack,
)

from ..io.geometry import nibabel_affine_to_spm, spm_affine_to_nibabel, validate_affine
from ..kernels.bspline import (
    _cc_mirror_1d_known,
    _spline4_filter_parameters,
    mirror_idx,
    bspline4_coefficients,
    sample_bspline4,
    sample_bspline4_with_gradient,
    sample_point_d4,
)
from .smooth import smooth_volume, spatial_kernels


_TINY = 5e-2
_LOCAL_FIT = Path(__file__).resolve().parents[1] / "kernels" / "_realign_fit.dylib"


def _fit_library():
    override = os.environ.get("FAST_SPM_REALIGN_LIB")
    if override is not None:  # An explicit empty string forces the Numba path.
        return override
    return str(_LOCAL_FIT) if _LOCAL_FIT.is_file() else None


@dataclass(frozen=True)
class RealignRun:
    """Estimated voxel-to-world affines and SPM motion rows for a single run."""

    affines: np.ndarray
    motion_parameters: np.ndarray


@dataclass(frozen=True)
class ResliceResult:
    """Resliced volumes, optional mean image, and common FOV mask."""

    resliced: np.ndarray | None
    mean: np.ndarray | None
    mask: np.ndarray | None


def _rigid_matrix(parameters):
    translation = parameters[:3]
    ca, cb, cc = np.cos(parameters[3:])
    sa, sb, sc = np.sin(parameters[3:])
    pitch = np.array([[1, 0, 0], [0, ca, sa], [0, -sa, ca]])
    roll = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    yaw = np.array([[cc, sc, 0], [-sc, cc, 0], [0, 0, 1]])
    matrix = np.eye(4)
    matrix[:3, :3] = pitch @ roll @ yaw
    matrix[:3, 3] = translation
    return matrix


def _motion_parameters(affines):
    """Extract SPM pitch, roll, and yaw in radians relative to the run's first frame."""
    relative = np.linalg.solve(affines[0].T, affines.transpose(0, 2, 1)).transpose(0, 2, 1)
    motion = np.empty((len(relative), 6))
    motion[:, :3] = relative[:, :3, 3]
    for row, matrix in zip(motion, relative):
        linear = matrix[:3, :3]
        shape = np.linalg.cholesky(linear.T @ linear).T
        if np.linalg.det(linear) < 0:
            shape[0] *= -1
        rotation = np.linalg.solve(shape.T, linear.T).T
        roll = np.arcsin(np.clip(rotation[0, 2], -1, 1))
        if (abs(roll) - np.pi / 2) ** 2 < 1e-9:
            pitch = 0.0
            yaw = np.arctan2(-rotation[1, 0], -rotation[2, 0] / rotation[0, 2])
        else:
            pitch = np.arctan2(rotation[1, 2], rotation[2, 2])
            yaw = np.arctan2(rotation[0, 1], rotation[0, 0])
        row[3:] = (pitch, roll, yaw)
    return motion




def _fit_series_pass(coeff_stack, affines, start_idx, reference_affine, points, values,
                     design, normal, active, interpolation, second_pass, padded=None):
    library = _fit_library()
    fit = _fit_series_numba
    if library:
        from ..kernels.realign_native import load_fit
        return load_fit(library)(coeff_stack, affines, start_idx, reference_affine, points, values,
                                 design, normal, active, interpolation, second_pass, fit, padded)
    return fit(coeff_stack, affines, start_idx, reference_affine, points, values,
               design, normal, active, interpolation, second_pass)


def _fit_series_numba(coeff_stack, affines, start_idx, reference_affine, points, values,
                     design, normal, active, interpolation, second_pass):
    """Dispatch independent frames as workers finish variable-length fits."""
    n_frames = len(affines)
    k = active.size
    sampled = np.empty((n_frames, 3, 4))
    scales = np.ones(n_frames)
    status = np.zeros(n_frames, dtype=np.int64)
    scratch = local()

    def fit(idx):
        if not hasattr(scratch, "buffers"):
            scratch.buffers = (np.empty(len(points)), np.empty(len(points), dtype=np.uint8),
                               np.empty((k, k)), np.empty(k), np.empty(k), np.empty(k),
                               np.empty(6), np.empty((3, 4)))
        obs, indices, matrix, rhs, delta, grad, params, tmp = scratch.buffers
        scales[idx], status[idx] = _fit_one_frame(
            coeff_stack[idx], affines[idx], reference_affine, points, values,
            design, normal, active, interpolation, second_pass,
            obs, indices, sampled[idx], matrix, rhs, delta, grad, params, tmp,
        )

    workers = min(get_num_threads(), n_frames - start_idx)
    if workers <= 1:
        for idx in range(start_idx, n_frames):
            fit(idx)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fit, range(start_idx, n_frames)))
    return scales, status, sampled




def _estimate_coefficients(volume, affine, interpolation, fwhm):
    coefficients = np.array(volume, dtype=np.float64, order="F", copy=True)
    coefficients[~np.isfinite(coefficients)] = 0.0
    if interpolation == 2:
        for axis in range(3):
            if coefficients.shape[axis] > 1:
                _quadratic_prefilter_axis(np.moveaxis(coefficients, axis, -1))
    else:
        coefficients = bspline4_coefficients(coefficients.T, np.empty_like(coefficients.T)).T
    kernels = spatial_kernels(affine, fwhm, normalize=False)
    return np.ascontiguousarray(smooth_volume(coefficients, kernels).T)


def _evaluate(coefficients, points, interpolation, gradient=False):
    if interpolation == 2:
        return _sample_quadratic(coefficients, points, gradient)
    x, y, z = points.T
    if not gradient:
        return sample_bspline4(coefficients, x, y, z), None
    values = np.empty(points.shape[0])
    derivatives = np.empty((3, points.shape[0]))
    sample_bspline4_with_gradient(coefficients, x, y, z, values, *derivatives)
    return values, derivatives.T


def _sampling_points(shape, affine, separation, sample_jitter):
    skip = separation / np.linalg.norm(affine[:3, :3], axis=0)
    margins = (0.5, 0.5, 0.0 if shape[2] < 3 else 0.5)
    axes = [1 + np.arange(math.floor((length - margin - 1) / step) + 1) * step
            for length, margin, step in zip(shape, margins, skip)]
    mesh = np.meshgrid(*axes, indexing="ij")
    points = np.stack([component.ravel(order="F") for component in mesh], axis=1)
    active = np.array([0, 1, 5] if shape[2] < 3 else [0, 1, 2, 3, 4, 5])
    dims = 2 if shape[2] < 3 else 3
    if sample_jitter is None:
        # SPM resets a legacy MATLAB generator before each series.
        jitter = np.random.default_rng(0).random((dims, len(points))).T * 0.5
    else:
        jitter = np.asarray(sample_jitter(len(points), dims), dtype=np.float64)
        if jitter.shape != (len(points), dims) or not np.isfinite(jitter).all():
            raise ValueError("Sampling jitter must be finite and match the point count and dimensions.")
        if np.any((jitter < 0) | (jitter > 0.5)):
            raise ValueError("Sampling jitter must be in [0, 0.5] voxels.")
    points[:, :dims] += jitter
    return points, active


def _map_points(points, transform):
    return points @ transform[:3, :3].T + transform[:3, 3]


def _design_matrix(reference_affine, points, gradient, active):
    columns = []
    delta = 1e-6
    reference_inverse = np.linalg.inv(reference_affine)
    for parameter in active:
        step = np.zeros(6)
        step[parameter] = delta
        transform = reference_inverse @ np.linalg.solve(_rigid_matrix(step), reference_affine)
        difference = _map_points(points, transform) - points
        columns.append(np.einsum("ij,ij->i", difference, gradient) / -delta)
    return np.stack(columns, axis=1)




def _quality_mask(design, values, quality):
    active = np.arange(len(values))
    augmented = np.ascontiguousarray(np.column_stack((design, values)), dtype=np.float64)
    initial = augmented.T @ augmented
    original_det = np.linalg.det(initial)
    normal = initial.copy()
    while original_det > 0 and np.linalg.det(normal) / original_det > quality:
        remove = math.floor(len(active) / 10.0 + 0.5)
        if remove == 0:
            break
        influence = _deletion_influence_indexed(augmented, active, np.linalg.inv(normal))
        rejected = np.argpartition(influence, remove - 1)[:remove]
        dropped = active[rejected]
        keep = np.ones(len(active), dtype=bool)
        keep[rejected] = False
        active = active[keep]
        normal -= _gram_subset(augmented, dropped)
    return active


def _normal_matrix(design):
    normal = design.T @ design
    normal.flat[::len(normal) + 1] += np.max(normal.diagonal()) * 1e-5
    if not np.any(normal):
        raise ValueError("The reference contains no usable spatial gradients.")
    return normal


def _check_fit_status(status):
    for code in status:
        if code == -1:
            raise ValueError("Insufficient overlap for Realign Estimate: fewer than 32 valid samples.")
        if code == -2:
            raise ValueError("The overlapping Realign reference samples have no signal.")


def _estimate_series(volumes, affines, separation, fwhm, quality, interpolation, register_to_mean, sample_jitter):
    if len(volumes) < 2:
        return affines
    reference_affine = affines[0].copy()
    points, active = _sampling_points(volumes[0].shape, reference_affine, separation, sample_jitter)
    if len(points) < 32:
        raise ValueError("Fewer than 32 samples in the reference volume.")

    padded = None
    same_shape = all(v.shape == volumes[0].shape for v in volumes)
    # A shared kernel is valid only when the physical voxel sizes agree.
    sizes = np.linalg.norm(affines[:, :3, :3], axis=1)
    if same_shape and interpolation == 2 and np.allclose(sizes, sizes[0], rtol=1e-7, atol=0):
        # NIfTI frames are already views. Convert float32 inside the thread-local
        # float64 workspace, avoiding both a cast per frame and a full stack copy.
        if isinstance(volumes, np.ndarray) and volumes.dtype in (np.float32, np.float64):
            vol_stack = volumes
        else:
            vol_stack = np.stack(volumes, dtype=np.float64)
        nx, ny, nz = volumes[0].shape
        if _fit_library() and len(active) == 6:
            padded = np.empty((len(volumes), nz+2, ny+2, nx+2), dtype=np.float64)
            coeff_stack = padded[:, 1:-1, 1:-1, 1:-1]
        else:
            coeff_stack = np.empty((len(volumes), nz, ny, nx), dtype=np.float64)
        kx, ky, kz = spatial_kernels(reference_affine, fwhm, normalize=False)
        _estimate_coefficients_stack_d2(vol_stack, coeff_stack, kx, ky, kz, get_num_threads())
        if padded is not None:
            # Each axis extends the faces filled on previous axes, including corners.
            for axis in (3, 2, 1):
                v = np.moveaxis(padded, axis, 0)
                v[0] = v[min(2, len(v)-2)]
                v[-1] = v[max(1, len(v)-3)]
        values, gradient = _evaluate(coeff_stack[0], points, interpolation, gradient=True)
    else:
        coeff_list = [_estimate_coefficients(v, affines[i], interpolation, fwhm) for i, v in enumerate(volumes)]
        values, gradient = _evaluate(coeff_list[0], points, interpolation, gradient=True)
        coeff_stack = np.stack(coeff_list, axis=0) if same_shape else None

    design = _design_matrix(reference_affine, points, gradient, active)
    if len(volumes) > 2 and quality < 1:
        keep = _quality_mask(design, values, quality)
        points, values, gradient, design = points[keep], values[keep], gradient[keep], design[keep]
    normal = _normal_matrix(design)

    if coeff_stack is not None:
        scales, status, sampled = _fit_series_pass(
            coeff_stack, affines, 1, reference_affine, points, values,
            design, normal, active, interpolation, False, padded,
        )
        _check_fit_status(status)

        if register_to_mean:
            if interpolation == 2:
                native_result = None
                library = _fit_library()
                if library and padded is not None:
                    from ..kernels.realign_native import load_accumulate_mean
                    fn_mean = load_accumulate_mean(library)
                    if fn_mean is not None:
                        native_result = fn_mean(
                            padded, sampled, scales, points, values, gradient, get_num_threads()
                        )
                if native_result is not None:
                    values, gradient = native_result
                else:
                    values, gradient = _accumulate_mean_d2(
                        padded if padded is not None else coeff_stack, sampled, scales, points, values,
                        gradient, get_num_threads(), padded is not None
                    )
            else:
                counts = np.ones(len(points), dtype=np.int64)
                mean_values = values.copy()
                mean_gradient = gradient.copy()
                shape_xyz = np.asarray(coeff_stack.shape[1:][::-1])
                for index in range(1, len(volumes)):
                    final_points = _map_points(points, sampled[index])
                    valid = np.all((final_points >= 1 - _TINY) & (final_points <= shape_xyz + _TINY), axis=1)
                    samples, derivatives = _evaluate(coeff_stack[index], final_points[valid], interpolation, gradient=True)
                    counts[valid] += 1
                    mean_values[valid] += samples * scales[index]
                    mean_gradient[valid] += derivatives * scales[index]
                values = mean_values / counts
                gradient = mean_gradient / counts[:, None]

            design = _design_matrix(reference_affine, points, gradient, active)
            normal = _normal_matrix(design)
            _, status, _ = _fit_series_pass(
                coeff_stack, affines, 0, reference_affine, points, values,
                design, normal, active, interpolation, True, padded,
            )
            _check_fit_status(status)
            rebase = np.linalg.solve(affines[0].T, reference_affine.T).T
            affines[...] = rebase @ affines
        return affines

    # Fallback for multi-run first frames with heterogeneous shapes
    n_pts = len(points)
    k = active.size
    obs_buf = np.empty(n_pts, dtype=np.float64)
    idx_buf = np.empty(n_pts, dtype=np.uint8)
    T_buf = np.empty((3, 4), dtype=np.float64)
    M_buf = np.empty((k, k), dtype=np.float64)
    rhs_buf = np.empty(k, dtype=np.float64)
    delta_buf = np.empty(k, dtype=np.float64)
    grad_rhs = np.empty(k, dtype=np.float64)
    params_buf = np.empty(6, dtype=np.float64)
    tmp_aff = np.empty((3, 4), dtype=np.float64)

    if register_to_mean:
        counts = np.ones(len(points), dtype=np.int64)
        mean_values = values.copy()
        mean_gradient = gradient.copy()
    for index in range(1, len(volumes)):
        scale, code = _fit_single(
            coeff_list[index], affines[index], reference_affine, points, values,
            design, normal, active, interpolation, False,
            obs_buf, idx_buf, T_buf, M_buf, rhs_buf, delta_buf, grad_rhs, params_buf, tmp_aff,
        )
        _check_fit_status((code,))
        if register_to_mean:
            shape_xyz = np.asarray(coeff_list[index].shape[::-1])
            final_points = _map_points(points, T_buf)
            valid = np.all((final_points >= 1 - _TINY) & (final_points <= shape_xyz + _TINY), axis=1)
            samples, derivatives = _evaluate(coeff_list[index], final_points[valid], interpolation, gradient=True)
            counts[valid] += 1
            mean_values[valid] += samples * scale
            mean_gradient[valid] += derivatives * scale
    if register_to_mean:
        values = mean_values / counts
        gradient = mean_gradient / counts[:, None]
        design = _design_matrix(reference_affine, points, gradient, active)
        normal = _normal_matrix(design)
        for index in range(len(volumes)):
            _, code = _fit_single(
                coeff_list[index], affines[index], reference_affine, points, values,
                design, normal, active, interpolation, True,
                obs_buf, idx_buf, T_buf, M_buf, rhs_buf, delta_buf, grad_rhs, params_buf, tmp_aff,
            )
            _check_fit_status((code,))
        rebase = np.linalg.solve(affines[0].T, reference_affine.T).T
        affines[...] = rebase @ affines
    return affines


def estimate_realign(runs, affines, *, separation_mm=1.5, smoothing_fwhm_mm=1.0, quality=0.95,
                     interpolation=2, register_to_mean=True, sample_jitter=None):
    """Estimate rigid motion for XYZ[T] arrays with zero-based voxel-to-world affines.

    Supply a single run and its affine, or sequences of runs and corresponding
    affines. Each run accepts one shared affine or one affine per time frame.
    Returns a tuple of RealignRun outputs in input order. Motion rows carry
    translations in millimetres and SPM Euler rotations in radians.

    The deterministic sampling jitter uses NumPy's generator by default.
    Supply sample_jitter(point_count, dimensions) to reproduce jitter recorded
    from a reference SPM session. Degrees two and four use mirrored boundaries.
    """
    if not np.isfinite(separation_mm) or separation_mm <= 0:
        raise ValueError("Realign separation must be positive and finite.")
    if not np.isfinite(smoothing_fwhm_mm) or smoothing_fwhm_mm < 0:
        raise ValueError("Realign smoothing FWHM must be nonnegative and finite.")
    if not 0 < quality <= 1:
        raise ValueError("Realign quality must be in (0, 1].")
    if interpolation not in (2, 4):
        raise ValueError("Realign supports degree-two or degree-four B-splines.")
    if isinstance(runs, np.ndarray):
        runs, affines = (runs,), (affines,)
    runs, affines = tuple(runs), tuple(affines)
    if not runs or len(runs) != len(affines):
        raise ValueError("Supply one affine or affine series per nonempty run.")

    frames = []
    matrices = []
    for run, affine in zip(runs, affines):
        run = np.asarray(run)
        if run.ndim not in (3, 4) or 0 in run.shape:
            raise ValueError("Realign requires a nonempty (X, Y, Z[, T]) run.")
        frames.append((run,) if run.ndim == 3 else np.moveaxis(run, -1, 0))
        affine = np.asarray(affine)
        if affine.shape == (4, 4):
            one_based = nibabel_affine_to_spm(validate_affine(affine))
            matrices.append(np.repeat(one_based[None], len(frames[-1]), axis=0))
        elif affine.shape == (len(frames[-1]), 4, 4):
            matrices.append(np.stack([nibabel_affine_to_spm(frame) for frame in affine]))
        else:
            raise ValueError("Supply a (4, 4) affine or a (T, 4, 4) affine series per run.")

    options = (separation_mm, smoothing_fwhm_mm, quality, interpolation, register_to_mean, sample_jitter)
    if len(frames) > 1:
        originals = np.stack([run_matrices[0] for run_matrices in matrices])
        first_frames = [run[0] for run in frames]
        first_affines = _estimate_series(first_frames, originals.copy(), *options)
        for run_matrices, original, estimated in zip(matrices, originals, first_affines):
            correction = np.linalg.solve(original.T, estimated.T).T
            run_matrices[...] = correction @ run_matrices

    output = []
    for run, run_matrices in zip(frames, matrices):
        estimated = _estimate_series(run, run_matrices, *options)
        zero_based = np.stack([spm_affine_to_nibabel(frame) for frame in estimated])
        output.append(RealignRun(zero_based, _motion_parameters(estimated)))
    return tuple(output)




def reslice_realign(run, affines, *, interpolation=4, mask=True, mean=True, which=2,
                    reference_affine=None):
    """Reslice a 4D run into the reference frame's space, matching spm_reslice."""
    if interpolation not in (0, 1, 2, 4):
        raise ValueError("Reslice supports interpolation degrees 0, 1, 2, or 4.")
    if which not in (0, 1, 2):
        raise ValueError("Reslice 'which' must be 0 (none), 1 (2..N), or 2 (all).")
    data = np.asarray(run, dtype=np.float64)
    if data.ndim != 4 or 0 in data.shape:
        raise ValueError("Reslice requires a nonempty (X, Y, Z, T) array.")
    n_frames = data.shape[3]
    affines = np.asarray(affines, dtype=np.float64)
    if affines.shape != (n_frames, 4, 4):
        raise ValueError(f"Expected affines with shape ({n_frames}, 4, 4), got {affines.shape}.")

    one_based = np.stack([nibabel_affine_to_spm(validate_affine(a)) for a in affines])
    ref_mat = one_based[0] if reference_affine is None else nibabel_affine_to_spm(validate_affine(reference_affine))
    transforms = np.stack([np.linalg.solve(m, ref_mat) for m in one_based])
    volumes_t = np.moveaxis(data, -1, 0)
    if which > 0:
        out_xyz = np.empty(data.shape, dtype=np.float64)
    else:
        out_xyz = np.empty((1, 1, 1, 1), dtype=np.float64)

    mean_img, mask_img = _reslice_stack(
        volumes_t, transforms, interpolation, which, bool(mean), bool(mask), out_xyz, get_num_threads()
    )
    if which == 0:
        resliced = None
    elif which == 1:
        resliced = out_xyz[..., 1:]
    else:
        resliced = out_xyz
    return ResliceResult(
        resliced=resliced,
        mean=mean_img if mean else None,
        mask=mask_img if mask else None,
    )
