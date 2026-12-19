"""Working pipelines for individual fMRI preprocessing stages."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from time import perf_counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fast_spm_fmri.io import load_deformation, load_nifti, quantise_like, resolve_frame_window, save_nifti
from fast_spm_fmri.kernels.array_ops import _store_int16
from fast_spm_fmri.preprocessing.normalise import (
    apply_normalisation,
    prepare_normalisation,
    spm_output_grid,
)
from fast_spm_fmri.preprocessing.smooth import smooth_volume, spatial_kernels


def _stored(values, dtype, slope, intercept):
    if (np.dtype(dtype) == np.int16 and values.dtype in (np.float32, np.float64)
            and values.size >= 65536 and slope and np.isfinite(slope) and np.isfinite(intercept)):
        order = "F" if values.flags.f_contiguous else "C"
        return _store_int16(values.ravel(order), float(slope), float(intercept)).reshape(values.shape, order=order)
    if np.dtype(dtype).kind in "iu":
        return quantise_like(values, dtype, slope, intercept)
    return ((values-intercept)/slope).astype(dtype)


def _save_bold(path, values, source, affine):
    """SPM slice timing and reslice inherit the source dt and pinfo."""
    slope, offset = source.metadata.slope, source.metadata.intercept
    stored = _stored(values, source.data_dtype, slope, offset)
    save_nifti(path, stored, affine=affine, like=source, dtype=source.data_dtype,
               space_code=2, slope=slope, intercept=offset)
    return stored


def normalise_and_smooth(input_path, deformation_path, output_path, *,
                         bounding_box=((-78, -112, -70), (78, 76, 85)),
                         voxel_size=(2, 2, 2), fwhm_mm=None, output_dtype="same", normalised_path=None,
                         _field=None, _field_affine=None):
    """Apply an SPM forward field to a NIfTI run and optionally smooth it.

    With ``output_dtype="same"`` the result follows SPM's Normalise: Write and
    Smooth: it keeps the input storage type, and rounds integer data after
    each stage. Nonfinite inputs to integer conversion become zero. Smoothing therefore operates on
    the stored (rounded) normalised values, as in a two-step SPM batch.
    """
    source = load_nifti(input_path)
    dtype = source.data_dtype if output_dtype == "same" else np.dtype(output_dtype)
    slope, offset = (source.metadata.slope, source.metadata.intercept) if output_dtype == "same" else (1., 0.)
    if _field is not None and _field_affine is not None:
        field, field_affine = _field, _field_affine
    else:
        field, field_affine = load_deformation(deformation_path)
    shape, affine = spm_output_grid(bounding_box, voxel_size)
    grid = prepare_normalisation(source.shape[:3], source.affine, field, field_affine, shape, affine)
    del field
    kernels = spatial_kernels(affine, fwhm_mm) if fwhm_mm is not None else None
    output_shape = shape + source.shape[3:]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".fast-spm-", dir=output_path.parent) as directory:
        from .io.nifti import mapped_output
        # Preserve atomic output replacement. Cross-filesystem and compressed
        # destinations retain the general save path.
        def stage(name, dest):
            if (os.name == "posix" and Path(dest).suffix == ".nii"
                    and Path(dest).parent == output_path.parent and dtype.isnative):
                return mapped_output(Path(directory)/name, output_shape, dtype, affine, source, slope, offset)
            return np.memmap(Path(directory)/(name+".bin"), mode="w+", dtype=dtype,
                             shape=output_shape, order="F")

        def finish(name, dest, array):
            staged = Path(directory)/name
            if staged.exists():
                array.flush()
                staged.replace(dest)
            else:
                save_nifti(dest, array, affine=affine, like=source, dtype=dtype, space_code=2,
                           slope=slope, intercept=offset)

        output = stage("output.nii", output_path)
        intermediate = stage("normalised.nii", normalised_path) if normalised_path is not None else None
        frame_count = source.shape[3] if len(source.shape) == 4 else 1
        from .kernels.spatial import run_groups
        done = run_groups(source, grid, kernels, intermediate, output, slope, offset)
        for index in range(done, frame_count):
            result = _stored(apply_normalisation(source.frame(index), grid), dtype, slope, offset)
            if intermediate is not None:
                if len(source.shape) == 4:
                    intermediate[..., index] = result
                else:
                    intermediate[...] = result
            if kernels is not None:
                physical = result if (slope, offset) == (1., 0.) else result.astype(float)*slope+offset
                result = _stored(smooth_volume(physical, kernels), dtype, slope, offset)
            if len(source.shape) == 3:
                output[...] = result
            else:
                output[..., index] = result
        if intermediate is not None:
            finish("normalised.nii", normalised_path, intermediate)
        finish("output.nii", output_path, output)
        del intermediate, output
    return output_path


def _with_repetition_time(bold, metadata):
    """Use one TR for the Fourier shift and all derived NIfTI headers."""
    if "RepetitionTime" not in metadata:
        return bold
    tr = float(metadata["RepetitionTime"])
    if not np.isfinite(tr) or tr <= 0:
        raise ValueError("RepetitionTime must be positive and finite.")
    if bold.tr_seconds is not None and not np.isclose(bold.tr_seconds, tr, rtol=1e-5, atol=1e-6):
        raise ValueError("BIDS RepetitionTime differs from the NIfTI TR.")
    return replace(bold, metadata=replace(bold.metadata, tr_seconds=tr))


def _time_correct(data, metadata, tr, reference):
    from .preprocessing.slice_timing import correct_slice_timing

    if "SliceTiming" not in metadata:
        if reference is not None:
            raise ValueError("A reference time requires SliceTiming.")
        return data, {"applied": False, "reason": "SliceTiming unavailable"}
    direction = metadata.get("SliceEncodingDirection", "k")
    if direction not in ("i", "i-", "j", "j-", "k", "k-"):
        raise ValueError("Invalid SliceEncodingDirection.")
    tr = metadata.get("RepetitionTime", tr)
    if tr is None:
        raise ValueError("Slice timing requires a repetition time.")
    times = metadata["SliceTiming"]
    if direction.endswith("-"):
        times = times[::-1]
    ref = tr/2 if reference is None else reference
    corrected = correct_slice_timing(data, tr, times, ref, slice_axis="ijk".index(direction[0]))
    return corrected, {"applied": True, "direction": direction, "tr_seconds": tr,
                       "reference_seconds": ref, "times_in_voxel_order": times}


def preprocess(t1_path, bold_path, tpm_path, output_dir, *, metadata=None, reference_time=None,
               center_t1=False, fwhm_mm=(8, 8, 8), drop_first=0, drop_last=0):
    """Run single-session spatial preprocessing with optional frame trimming and BIDS slice timing."""
    from numba import get_num_threads
    from .preprocessing.coregister import estimate_coregistration
    from .preprocessing.realign import estimate_realign, reslice_realign
    from .preprocessing.segmentation import segment_t1
    from .preprocessing.segmentation.atlas import TissueAtlas

    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    from .templates import resolve_tpm_path
    tpm_path = resolve_tpm_path(tpm_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    bold, t1 = load_nifti(bold_path), load_nifti(t1_path)
    if len(t1.shape) != 3 or len(bold.shape) != 4 or bold.shape[3] < 2:
        raise ValueError("Expected 3D T1 and 4D BOLD with multiple frames.")
    start_frame, stop_frame = resolve_frame_window(
        bold.shape[3], drop_first=drop_first, drop_last=drop_last, min_frames=2
    )
    frames_info = {
        "original": int(bold.shape[3]),
        "drop_first": int(start_frame),
        "drop_last": int(bold.shape[3] - stop_frame),
        "kept": int(stop_frame - start_frame),
    }
    info = {} if metadata is None else json.loads(Path(metadata).read_text())
    bold = _with_repetition_time(bold, info)
    with ThreadPoolExecutor(max_workers=3) as loader:
        t1_future = loader.submit(lambda: np.asanyarray(t1._image.dataobj.get_unscaled()))
        atlas_future = loader.submit(TissueAtlas.from_nifti, tpm_path)
        bold_raw = bold.frames(start_frame, stop_frame)
        t1_unscaled = t1_future.result()
        atlas = atlas_future.result()
    data, timing = _time_correct(bold_raw, info, bold.tr_seconds, reference_time)
    del bold_raw
    elapsed = {"load_and_slice_timing": perf_counter()-start}
    with TemporaryDirectory(prefix=".preprocess-", dir=output.parent) as directory:
        work = Path(directory) / "run"
        work.mkdir()
        io_futures = []
        with ThreadPoolExecutor(max_workers=2) as io_pool:
            tick = perf_counter()
            if timing["applied"]:
                b_slope, b_offset = bold.metadata.slope, bold.metadata.intercept
                stored = _stored(data, bold.data_dtype, b_slope, b_offset)
                del data
                io_futures.append(io_pool.submit(
                    save_nifti, work/"abold.nii", stored, affine=bold.affine, like=bold,
                    dtype=bold.data_dtype, space_code=2, slope=b_slope, intercept=b_offset,
                ))
                if b_slope == 1.0 and b_offset == 0.0:
                    data = stored.astype(np.float64)
                else:
                    data = stored.astype(np.float64) * b_slope + b_offset
                del stored
                elapsed["load_and_slice_timing"] = perf_counter()-start
                tick = perf_counter()
            motion = estimate_realign(data, bold.affine)[0]
            res = reslice_realign(data, motion.affines)
            del data
            space = motion.affines[0]
            b_slope, b_offset = bold.metadata.slope, bold.metadata.intercept
            rbold_stored = _stored(res.resliced, bold.data_dtype, b_slope, b_offset)
            slope = float(np.float32(np.nanmax(res.mean)/32767))
            if not np.isfinite(slope) or slope <= 0:
                raise ValueError("Mean EPI has no positive signal.")
            mean = quantise_like(res.mean, np.int16, slope)
            mask_arr = res.mask
            del res
            io_futures.append(io_pool.submit(np.savetxt, work/"rp_bold.txt", motion.motion_parameters))
            io_futures.append(io_pool.submit(
                save_nifti, work/"mask_bold.nii", mask_arr, affine=space, dtype=np.uint8, like=bold
            ))
            rbold_future = io_pool.submit(
                save_nifti, work/"rbold.nii", rbold_stored, affine=space, like=bold,
                dtype=bold.data_dtype, space_code=2, slope=b_slope, intercept=b_offset,
            )
            io_futures.append(rbold_future)
            io_futures.append(io_pool.submit(
                save_nifti, work/"meanbold.nii", mean, affine=space, dtype=np.int16,
                slope=slope, like=bold, space_code=2,
            ))
            del rbold_stored, mask_arr
            elapsed["realign"] = perf_counter()-tick
            tick = perf_counter()
            initial = t1.affine.copy()
            if center_t1:
                def centre(vol):
                    return vol.affine[:3,:3] @ ((np.array(vol.shape[:3])-1)/2) + vol.affine[:3,3]
                initial[:3,3] += centre(bold)-centre(t1)
            scale = t1.metadata.slope
            offset = t1.metadata.intercept
            if scale == 1.0 and offset == 0.0:
                anatomical = np.asarray(t1_unscaled, dtype=np.float64)
            else:
                anatomical = np.asarray(t1_unscaled, dtype=np.float64) * scale + offset
            integer = t1.data_dtype.kind in "iu"
            coreg = estimate_coregistration(mean*slope, space, anatomical, initial, reference_step=slope,
                                            source_step=abs(scale) if integer else 0., seed=42)
            io_futures.append(io_pool.submit(
                t1.save_registered, work/"t1.nii", coreg.source_affine, unscaled=t1_unscaled
            ))
            del t1_unscaled
            elapsed["coregister"] = perf_counter()-tick
            tick = perf_counter()
            _, forward, forward_affine = segment_t1(
                work/"t1.nii", tpm_path, work,
                _atlas=atlas, _t1_data=anatomical, _t1_affine=coreg.source_affine, _t1_source=t1,
                _io_pool=io_pool, _io_futures=io_futures, _in_place=True, _return_forward=True,
            )
            del anatomical
            elapsed["segment"] = perf_counter()-tick
            tick = perf_counter()
            rbold_future.result()
            normalise_and_smooth(work/"rbold.nii", work/"y_t1.nii", work/"swrbold.nii",
                                 fwhm_mm=fwhm_mm, normalised_path=work/"wrbold.nii",
                                 _field=forward, _field_affine=forward_affine)
            del forward
            for fut in io_futures:
                fut.result()
            elapsed["normalise_and_smooth"] = perf_counter()-tick
        elapsed["total"] = perf_counter()-start
        report = {"inputs": [str(p) for p in (t1_path, bold_path, tpm_path)], "threads": get_num_threads(),
                  "frames": frames_info, "slice_timing": timing, "center_t1": center_t1,
                  "frame_affines": motion.affines.tolist(),
                  "original_t1": t1.affine.tolist(), "initial_t1": initial.tolist(),
                  "registered_t1": coreg.source_affine.tolist(), "coreg_parameters": coreg.parameters.tolist(),
                  "fwhm_mm": list(fwhm_mm), "elapsed_seconds": elapsed}
        (work/"preprocess.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        if output.exists():
            raise FileExistsError(output)
        work.rename(output)
    return output


def _normalize_run_specs(bold_runs):
    """Normalize run specs into a list of (bold_path, metadata_path, run_name) tuples."""
    specs = []
    used_names = set()
    for idx, item in enumerate(bold_runs, start=1):
        if isinstance(item, (str, Path)):
            bpath, mpath, name = Path(item), None, None
        elif isinstance(item, dict):
            bpath = Path(item["bold"])
            raw_meta = item.get("metadata")
            if isinstance(raw_meta, dict):
                mpath = raw_meta
            else:
                mpath = Path(raw_meta) if raw_meta is not None else None
            name = item.get("name")
        else:
            bpath = Path(item[0])
            mpath = Path(item[1]) if len(item) > 1 and item[1] is not None else None
            name = item[2] if len(item) > 2 else None
        if not name:
            stem = bpath.name
            if stem.endswith(".nii.gz"):
                stem = stem[:-7]
            elif stem.endswith(".nii"):
                stem = stem[:-4]
            name = stem or f"run-{idx:02d}"
        base_name = name
        suffix = 2
        while name in used_names:
            name = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(name)
        specs.append((bpath, mpath, name))
    return specs


def preprocess_runs(t1_path, bold_runs, tpm_path, output_dir, *, reference_time=None,
                    center_t1=False, fwhm_mm=(8, 8, 8), generate_qc=True,
                    fd_threshold=0.5, overwrite=False, cleanup_intermediates=False,
                    drop_first=0, drop_last=0):
    """Preprocess multiple BOLD runs for one subject with shared T1 coregistration & segmentation.

    All runs are jointly realigned to Run 1's reference space, sharing a single T1-to-EPI
    coregistration and a single Unified Segmentation (``anat/``). Each run receives its own
    slice-timed, realigned, normalised/smoothed outputs and optional offline QC report under
    ``runs/<run_name>/``. Optional ``drop_first`` / ``drop_last`` trims leading/trailing frames
    before slice timing for every run.
    """
    import shutil
    from numba import get_num_threads
    from .preprocessing.coregister import estimate_coregistration
    from .preprocessing.realign import estimate_realign, reslice_realign
    from .preprocessing.segmentation import segment_t1
    from .preprocessing.segmentation.atlas import TissueAtlas

    specs = _normalize_run_specs(bold_runs)
    if not specs:
        raise ValueError("Provide at least one BOLD run.")

    output = Path(output_dir)
    if output.exists():
        if not overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    from .templates import resolve_tpm_path
    tpm_path = resolve_tpm_path(tpm_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    start = perf_counter()
    t1 = load_nifti(t1_path)
    if len(t1.shape) != 3:
        raise ValueError("Expected a 3D T1 image.")

    with ThreadPoolExecutor(max_workers=3) as loader:
        t1_future = loader.submit(lambda: np.asanyarray(t1._image.dataobj.get_unscaled()))
        atlas_future = loader.submit(TissueAtlas.from_nifti, tpm_path)
        loaded_bolds = []
        for bpath, mpath, rname in specs:
            bimg = load_nifti(bpath)
            if len(bimg.shape) != 4 or bimg.shape[3] < 2:
                raise ValueError(f"Expected 4D BOLD with >=2 frames for {bpath}.")
            start_frame, stop_frame = resolve_frame_window(
                bimg.shape[3], drop_first=drop_first, drop_last=drop_last, min_frames=2
            )
            finfo = {
                "original": int(bimg.shape[3]),
                "drop_first": int(start_frame),
                "drop_last": int(bimg.shape[3] - stop_frame),
                "kept": int(stop_frame - start_frame),
            }
            if isinstance(mpath, dict):
                info = dict(mpath)
            else:
                info = {} if mpath is None else json.loads(Path(mpath).read_text(encoding="utf-8"))
            bimg = _with_repetition_time(bimg, info)
            loaded_bolds.append((bpath, mpath, rname, bimg, info, start_frame, stop_frame, finfo))
        t1_unscaled = t1_future.result()
        atlas = atlas_future.result()

    # Stage 1: Slice timing for every run
    run_arrays = []
    run_affines = []
    run_timings = []
    with TemporaryDirectory(prefix=".preprocess-runs-", dir=output.parent) as directory:
        work = Path(directory) / "subject"
        anat_dir = work / "anat"
        runs_root = work / "runs"
        anat_dir.mkdir(parents=True)
        runs_root.mkdir(parents=True)

        io_futures = []
        with ThreadPoolExecutor(max_workers=2) as io_pool:
            for bpath, mpath, rname, bimg, info, start_frame, stop_frame, finfo in loaded_bolds:
                rdir = runs_root / rname
                rdir.mkdir(parents=True)
                raw = bimg.frames(start_frame, stop_frame)
                corrected, timing = _time_correct(raw, info, bimg.tr_seconds, reference_time)
                del raw
                if timing["applied"]:
                    b_slope, b_offset = bimg.metadata.slope, bimg.metadata.intercept
                    stored = _stored(corrected, bimg.data_dtype, b_slope, b_offset)
                    del corrected
                    io_futures.append(io_pool.submit(
                        save_nifti, rdir / "abold.nii", stored, affine=bimg.affine, like=bimg,
                        dtype=bimg.data_dtype, space_code=2, slope=b_slope, intercept=b_offset,
                    ))
                    corrected = (
                        stored.astype(np.float64)
                        if (b_slope == 1.0 and b_offset == 0.0)
                        else stored.astype(np.float64) * b_slope + b_offset
                    )
                    del stored
                run_arrays.append(corrected)
                run_affines.append(bimg.affine)
                run_timings.append(timing)
            elapsed = {"load_and_slice_timing": perf_counter() - start}

            # Stage 2: Joint multi-run Realign & Reslice into Run 1's reference space
            tick = perf_counter()
            motions = estimate_realign(run_arrays, run_affines)
            ref_space = motions[0].affines[0]
            ref_bold = loaded_bolds[0][3]
            rbold_futures = []
            mean_sum = None
            mean_count = 0

            for idx, ((bpath, mpath, rname, bimg, info, _, _, _), data, mot) in enumerate(
                zip(loaded_bolds, run_arrays, motions)
            ):
                rdir = runs_root / rname
                same_grid = (data.shape[:3] == ref_bold.shape[:3])
                target_ref = ref_space if same_grid else mot.affines[0]
                res = reslice_realign(data, mot.affines, reference_affine=target_ref)
                b_slope, b_offset = bimg.metadata.slope, bimg.metadata.intercept
                rbold_stored = _stored(res.resliced, bimg.data_dtype, b_slope, b_offset)
                mslope = float(np.float32(np.nanmax(res.mean) / 32767))
                if not np.isfinite(mslope) or mslope <= 0:
                    raise ValueError(f"Mean EPI has no positive signal for {rname}.")
                mean_q = quantise_like(res.mean, np.int16, mslope)
                if same_grid:
                    mean_sum = res.mean.copy() if mean_sum is None else mean_sum + res.mean
                    mean_count += 1
                mask_arr = res.mask
                del res

                io_futures.append(io_pool.submit(np.savetxt, rdir / "rp_bold.txt", mot.motion_parameters))
                io_futures.append(io_pool.submit(
                    save_nifti, rdir / "mask_bold.nii", mask_arr, affine=target_ref, dtype=np.uint8, like=bimg
                ))
                rfut = io_pool.submit(
                    save_nifti, rdir / "rbold.nii", rbold_stored, affine=target_ref, like=bimg,
                    dtype=bimg.data_dtype, space_code=2, slope=b_slope, intercept=b_offset,
                )
                rbold_futures.append((rdir, rfut))
                io_futures.append(rfut)
                io_futures.append(io_pool.submit(
                    save_nifti, rdir / "meanbold.nii", mean_q, affine=target_ref, dtype=np.int16,
                    slope=mslope, like=bimg, space_code=2,
                ))
                del rbold_stored, mask_arr
                run_arrays[idx] = None
            del run_arrays
            elapsed["realign"] = perf_counter() - tick

            # Stage 3: Shared T1-to-EPI Coregistration (once per subject)
            tick = perf_counter()
            grand_mean = mean_sum / max(mean_count, 1)
            grand_slope = float(np.float32(np.nanmax(grand_mean) / 32767))
            grand_mean_q = quantise_like(grand_mean, np.int16, grand_slope)
            initial = t1.affine.copy()
            if center_t1:
                def centre(vol):
                    return vol.affine[:3, :3] @ ((np.array(vol.shape[:3]) - 1) / 2) + vol.affine[:3, 3]
                initial[:3, 3] += centre(ref_bold) - centre(t1)
            scale, offset = t1.metadata.slope, t1.metadata.intercept
            anatomical = (
                np.asarray(t1_unscaled, dtype=np.float64)
                if (scale == 1.0 and offset == 0.0)
                else np.asarray(t1_unscaled, dtype=np.float64) * scale + offset
            )
            integer = t1.data_dtype.kind in "iu"
            coreg = estimate_coregistration(
                grand_mean_q * grand_slope, ref_space, anatomical, initial,
                reference_step=grand_slope, source_step=abs(scale) if integer else 0., seed=42,
            )
            io_futures.append(io_pool.submit(
                t1.save_registered, anat_dir / "t1.nii", coreg.source_affine, unscaled=t1_unscaled
            ))
            del t1_unscaled
            elapsed["coregister"] = perf_counter() - tick

            # Stage 4: Shared Unified Segmentation (once per subject)
            tick = perf_counter()
            _, forward, forward_affine = segment_t1(
                anat_dir / "t1.nii", tpm_path, anat_dir,
                _atlas=atlas, _t1_data=anatomical, _t1_affine=coreg.source_affine, _t1_source=t1,
                _io_pool=io_pool, _io_futures=io_futures, _in_place=True, _return_forward=True,
            )
            del anatomical
            elapsed["segment"] = perf_counter() - tick

            # Stage 5: Normalise & Smooth every run reusing the in-memory forward field
            tick = perf_counter()
            for rdir, rfut in rbold_futures:
                rfut.result()
                normalise_and_smooth(
                    rdir / "rbold.nii", anat_dir / "y_t1.nii", rdir / "swrbold.nii",
                    fwhm_mm=fwhm_mm, normalised_path=rdir / "wrbold.nii",
                    _field=forward, _field_affine=forward_affine,
                )
            del forward
            for fut in io_futures:
                fut.result()
            elapsed["normalise_and_smooth"] = perf_counter() - tick

        # Stage 6: Automatic lightweight per-run QC report with EPI-T1 & MNI overlays
        qc_summaries = {}
        if generate_qc:
            from .qc import run_qc
            tick = perf_counter()
            for _, _, rname, _, _, _, _, _ in loaded_bolds:
                rdir = runs_root / rname
                qc_out = run_qc(rdir, anat_dir=anat_dir, tpm_path=tpm_path, fd_threshold=fd_threshold)
                qc_summaries[rname] = json.loads((qc_out / "qc_summary.json").read_text(encoding="utf-8"))
            elapsed["qc"] = perf_counter() - tick

        if cleanup_intermediates:
            for _, _, rname, _, _, _, _, _ in loaded_bolds:
                rdir = runs_root / rname
                for inter in ("abold.nii", "rbold.nii"):
                    cand = rdir / inter
                    if cand.is_file():
                        cand.unlink()

        elapsed["total"] = perf_counter() - start
        report = {
            "status": "completed",
            "t1": str(t1_path),
            "tpm": str(tpm_path),
            "threads": get_num_threads(),
            "center_t1": center_t1,
            "fwhm_mm": list(fwhm_mm),
            "drop_first": int(drop_first),
            "drop_last": int(drop_last),
            "cleanup_intermediates": bool(cleanup_intermediates),
            "runs": [
                {
                    "name": rname,
                    "bold": str(bpath),
                    "metadata": str(mpath) if isinstance(mpath, Path) else ("inherited" if isinstance(mpath, dict) else None),
                    "frames": finfo,
                    "slice_timing": timing,
                    "qc": qc_summaries.get(rname),
                }
                for (bpath, mpath, rname, _, _, _, _, finfo), timing in zip(loaded_bolds, run_timings)
            ],
            "elapsed_seconds": elapsed,
        }
        (work / "subject_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if output.exists():
            raise FileExistsError(output)
        work.rename(output)
    return output
