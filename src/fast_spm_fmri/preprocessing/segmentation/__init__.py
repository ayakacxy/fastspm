"""Single-channel TPM-based T1 tissue segmentation."""

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import nibabel as nib
import numpy as np
from ...kernels.segmentation.postprocess import (
    _native_coordinates,
    _cleanup_probabilities,
)

from ...io import load_nifti, save_nifti
from ...io.geometry import validate_affine
from . import native
from .cleanup import clean_tissues
from .atlas import TissueAtlas, estimate_affine, point_grid, transform_points
from .model import BIAS_DERIVATIVES, LIKELIHOOD_ONLY, TISSUE_POSTERIOR, BiasBasis, TissueMixture
from .numerics import cubic_coefficients, cubic_interpolate_grid
from .inverse import invert_field
from .warp import update_deformation


@dataclass
class SegmentationFit:
    atlas_matrix: np.ndarray
    stride: np.ndarray
    correction: np.ndarray
    displacement: np.ndarray
    mixture: TissueMixture
    intensity_scale: float
    likelihood: list[float]
    elapsed_seconds: dict[str, float]


def fit_segmentation(image, affine, atlas, *, sample_mm=3., bias_fwhm_mm=60., bias_regularisation=1e-4,
                     warp_regularisation=1., iterations=30, counts=(1, 1, 2, 3, 4, 2),
                     initial_affine=None, warp_solver="fmg", intensity_step=0.):
    """Estimate T1-to-TPM geometry, intensity model, bias and deformation."""
    image = np.asarray(image, dtype=np.float32)
    affine = validate_affine(affine)
    settings = np.array([sample_mm, bias_fwhm_mm, bias_regularisation, warp_regularisation], dtype=float)
    if (image.ndim != 3 or min(image.shape) < 2 or not np.isfinite(settings).all()
            or np.any(settings <= 0) or iterations < 1 or len(counts) != 6
            or any(int(n) != n or n < 1 for n in counts)):
        raise ValueError("Supply a nondegenerate 3D T1 and positive segmentation settings for six tissues.")
    if warp_solver not in ("fmg", "fmg-fast", "cg"):
        raise ValueError("Warp solver must be 'fmg', 'fmg-fast' or 'cg'.")
    start = perf_counter()
    if initial_affine is None:
        initial_affine = estimate_affine(image, affine, atlas, sample_mm=sample_mm, intensity_step=intensity_step)
    affine_seconds = perf_counter() - start
    start = perf_counter()
    initial_affine = validate_affine(initial_affine)
    if np.linalg.det(initial_affine[:3, :3]) <= 0:
        raise ValueError("The T1-to-atlas world affine must preserve orientation.")
    voxel_sizes = np.linalg.norm(affine[:3, :3], axis=0)
    stride = np.minimum(np.maximum(np.floor(sample_mm / voxel_sizes + .5).astype(int), 1),
                        np.array(image.shape) - 1)
    sampled = image[tuple(slice(None, None, size) for size in stride)]
    mask = np.isfinite(sampled) & (sampled != 0) & (sampled != -3024) & (sampled != -1500)
    matrix = np.linalg.solve(atlas.affine, initial_affine @ affine @ np.diag([*stride, 1]))
    points = point_grid(sampled.shape)
    cutoff = 5 / np.linalg.norm(atlas.affine[:3, 2]) - 1
    mask &= transform_points(matrix, points)[..., 2] > cutoff
    if np.count_nonzero(mask) < 32:
        raise ValueError("The T1 has too few positive samples in the atlas fitting domain.")
    scale = float(np.percentile(sampled[mask], 95))
    if scale <= 0 or not np.isfinite(intensity_step) or intensity_step < 0:
        raise ValueError("Invalid T1 scale or quantisation step.")
    sampled = sampled / scale
    values = sampled[mask].astype(np.float64)
    if intensity_step:
        values += np.random.default_rng(42).uniform(-.5, .5, len(values)) * (intensity_step / scale)
    indices = np.flatnonzero(mask)
    selected = points[mask]
    displacement = np.zeros(points.shape, dtype=np.float32)
    corrected = values
    log_sum = 0.
    prior = atlas.sample(transform_points(matrix, selected))
    mixture = TissueMixture.initialise(values, prior)
    independence = np.prod(np.sqrt(1 + 4*np.pi / (8*np.log(2)) * (voxel_sizes.mean() / (voxel_sizes * stride))**2))
    bias_penalty = bias_regularisation * independence
    bias = BiasBasis(image.shape, stride, voxel_sizes, bias_fwhm_mm, bias_penalty)
    history = []
    warp_energy = 0.
    tolerance = 1e-4 * len(values)
    for iteration in range(iterations):
        previous_bias_score = -np.inf
        for bias_iteration in range(8):
            previous = -np.inf
            for _ in range(20):
                cost = mixture.em_step(corrected, prior)
                if cost - previous < tolerance:
                    break
                previous = cost
            # em_step reports the score before its last M-step. SPM uses
            # that score for both the bias stopping test and the line search.
            score = cost + log_sum
            penalized_score = score - bias.score_penalty(bias.coefficients) - warp_energy
            if penalized_score - previous_bias_score <= 2 * tolerance:
                break
            previous_bias_score = penalized_score
            derivatives, _ = mixture.responsibilities(corrected, prior, mode=BIAS_DERIVATIVES)
            corrected, log_sum = bias.update(values, mask, derivatives, mixture, prior, score, corrected, log_sum)
            if iteration == 0 and bias_iteration == 0:
                mixture.split(counts)

        _, cost = mixture.responsibilities(corrected, prior, mode=LIKELIHOOD_ONLY)
        penalized_score = cost + log_sum - bias.score_penalty(bias.coefficients) - warp_energy
        likelihood = mixture.class_likelihood(corrected).astype(np.float32)
        for _ in range(3):
            displacement, improvement, prior, warp_energy = update_deformation(
                atlas, matrix, selected, displacement, indices, likelihood, voxel_sizes * stride,
                warp_regularisation * independence, mixture.tissue_weights, iteration, warp_solver, warp_energy,
            )
            penalized_score += improvement
            if improvement <= tolerance:
                break

        history.append(penalized_score)
        if iteration >= 9 and penalized_score - previous_bias_score <= 2 * tolerance:
            break
    elapsed = {"affine": affine_seconds, "joint_estimation": perf_counter() - start}
    return SegmentationFit(initial_affine, stride, bias.full_correction(voxel_sizes, bias_fwhm_mm, bias_penalty),
                           displacement, mixture, scale, history, elapsed)


def _write_field(path, field, affine, code):
    from ...io.nifti import to_fortran_parallel
    staged = to_fortran_parallel(field)[..., None, :]
    image = nib.Nifti1Image(staged, affine)
    image.header.set_xyzt_units("mm", "sec")
    image.header["pixdim"][4:6] = 0
    image.set_sform(affine, code)
    # qform cannot represent a shear. The exact sform is available in all cases.
    try:
        image.set_qform(affine, code, strip_shears=False)
    except nib.spatialimages.HeaderDataError:
        image.set_qform(None, 0)
    path = Path(path)
    if path.suffix == ".nii" and staged.dtype == image.get_data_dtype() and staged.dtype.isnative:
        image.update_header()
        image.header.set_slope_inter(1.0, 0.0)
        if int(image.header["vox_offset"]) == 0:
            image.header.set_data_offset(352)
        with path.open("wb") as stream:
            image.header.write_to(stream)
            stream.write(memoryview(staged.T).cast("B"))
    else:
        nib.save(image, path)




def segment_t1(t1_path, tpm_path, output_dir, *, sample_mm=3., iterations=30,
               initial_affine=None, cleanup_strength=None, warp_solver="fmg", mrf=1., cleanup=1,
               _atlas=None, _t1_data=None, _t1_affine=None, _t1_source=None,
               _io_pool=None, _io_futures=None, _in_place=False, _return_forward=False):
    """Write native c1–c6, bias correction, and both SPM-shaped deformation fields."""
    if cleanup not in (0, 1, 2) or not np.isfinite(mrf) or mrf < 0:
        raise ValueError("Invalid MRF strength or cleanup level.")
    if cleanup_strength is not None and (not np.isfinite(cleanup_strength) or cleanup_strength < 0):
        raise ValueError("Cleanup strength must be finite and nonnegative.")
    if _t1_data is not None and _t1_affine is not None and _t1_source is not None:
        source = _t1_source
        source_affine = _t1_affine
        data = np.asarray(_t1_data, dtype=np.float32)
        stem = Path(t1_path).name.removesuffix(".gz").removesuffix(".nii")
    else:
        source = load_nifti(t1_path)
        source_affine = source.affine
        if len(source.shape) != 3:
            raise ValueError("Segmentation accepts one 3D T1 image.")
        data = source.frame(dtype=np.float32)
        stem = source.path.name.removesuffix(".gz").removesuffix(".nii")
    output = Path(output_dir)
    if not _in_place and output.exists():
        raise FileExistsError(f"Segmentation output already exists: {output}")
    if _atlas is not None:
        atlas = _atlas
    else:
        from ...templates import resolve_tpm_path
        atlas = TissueAtlas.from_nifti(resolve_tpm_path(tpm_path))
    output.parent.mkdir(parents=True, exist_ok=True)
    step = abs(source.metadata.slope) if source.data_dtype.kind in "iu" else 0.
    fit = fit_segmentation(data, source_affine, atlas, iterations=iterations, intensity_step=step,
                           sample_mm=sample_mm, initial_affine=initial_affine, warp_solver=warp_solver)
    start = perf_counter()
    subject_space = source_affine @ np.diag([*fit.stride, 1])
    subject_to_atlas = fit.atlas_matrix @ subject_space
    tpm_voxel_from_subject = np.linalg.solve(atlas.affine, subject_to_atlas)
    coefficients = cubic_coefficients(fit.displacement)
    model = fit.mixture

    def _run_outputs(folder):
        probability = np.empty((*data.shape, 6), dtype=np.float32)
        correction = fit.correction
        reverse = np.empty((*data.shape, 3), dtype=np.float32, order="F")
        native_displacement = cubic_interpolate_grid(coefficients, data.shape, fit.stride)
        for first in range(0, data.shape[2], 16):
            stop = min(first + 16, data.shape[2])
            coords, adjusted, offsets = _native_coordinates(
                native_displacement, fit.stride, subject_to_atlas, tpm_voxel_from_subject,
                reverse, data, correction, np.float32(fit.intensity_scale), first, stop,
            )
            if native.write_maps(atlas, coords, adjusted, model, probability, first, stop):
                continue
            priors = atlas.sample(coords)
            maps, _ = model.responsibilities(adjusted, priors, mode=TISSUE_POSTERIOR)
            probability[:, :, first:stop] = maps.reshape(*data.shape[:2], stop-first, 6)

        del native_displacement
        if cleanup_strength is None:
            cleaned = clean_tissues(probability, source_affine, mrf, cleanup)
            slope = 1/255
        else:
            cleaned = np.empty_like(probability, order="F")
            _cleanup_probabilities(probability, cleanup_strength, cleaned)
            slope = 1.
        del probability

        def _write_maps_and_bias(cleaned_arr, corr_arr, m_arr, rev_arr):
            for k in range(6):
                save_nifti(folder / f"c{k + 1}{stem}.nii", cleaned_arr[..., k], affine=source_affine,
                           like=source, space_code=2, dtype=cleaned_arr.dtype, slope=slope)
            save_nifti(folder / f"BiasField_{stem}.nii", corr_arr, affine=source_affine, like=source, space_code=2)
            save_nifti(folder / f"m{stem}.nii", m_arr, affine=source_affine, like=source, space_code=2)
            _write_field(folder / f"iy_{stem}.nii", rev_arr, source_affine, 2)

        m_data = np.where(np.isfinite(data), data * correction, 0)
        if _io_pool is not None and _io_futures is not None:
            _io_futures.append(_io_pool.submit(_write_maps_and_bias, cleaned, correction, m_data, reverse))
            forward = invert_field(reverse, source_affine, atlas.shape, atlas.affine)
            _io_futures.append(_io_pool.submit(_write_field, folder / f"y_{stem}.nii", forward, atlas.affine, 2))
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=1) as local_pool:
                fut = local_pool.submit(_write_maps_and_bias, cleaned, correction, m_data, reverse)
                forward = invert_field(reverse, source_affine, atlas.shape, atlas.affine)
                _write_field(folder / f"y_{stem}.nii", forward, atlas.affine, 2)
                fut.result()
        del cleaned
        (folder / "segmentation.json").write_text(json.dumps({
            "t1_to_atlas_affine": fit.atlas_matrix.tolist(),
            "sample_stride": fit.stride.tolist(),
            "iterations": len(fit.likelihood), "iteration_limit": iterations,
            "mrf": mrf, "cleanup": cleanup, "seed": 42, "intensity_step": step,
            "mixture_initialization": "spm_preproc8 single-channel 13-component split",
            "warp_solver": warp_solver,
            "cleanup_strength": cleanup_strength,
            "log_likelihood": fit.likelihood,
            "tissue_weights": model.tissue_weights.tolist(),
            "elapsed_seconds": {**fit.elapsed_seconds, "write_outputs": perf_counter() - start},
            "max_displacement_mm": float(np.linalg.norm(
                fit.displacement @ subject_space[:3, :3].T, axis=-1).max()),
            "methods": {"affine": "TPM-conditioned histogram and MNI-prior Gauss-Newton",
                        "bias": "native DCT basis, Gaussian likelihood Gauss-Newton",
                        "warp": "regularized Gauss-Newton",
                        "inversion": "two tetrahedral passes + affine and membrane extrapolation",
                        "cleanup": "MRF + clean_gwc" if cleanup_strength is None else "legacy mean-field"},
        }, indent=2) + "\n")
        return forward

    if _in_place:
        output.mkdir(parents=True, exist_ok=True)
        forward = _run_outputs(output)
        return (output, forward, atlas.affine) if _return_forward else output

    with TemporaryDirectory(prefix=".segment-", dir=output.parent) as workspace:
        folder = Path(workspace) / "output"
        folder.mkdir()
        forward = _run_outputs(folder)
        if output.exists():
            raise FileExistsError(f"Segmentation output already exists: {output}")
        folder.rename(output)
    return (output, forward, atlas.affine) if _return_forward else output
