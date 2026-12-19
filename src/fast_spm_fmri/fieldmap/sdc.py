"""SPM 26.10.01-aligned susceptibility distortion correction (FieldMap VDM creation & application)."""

import heapq
import json
import operator
from pathlib import Path

import numpy as np

from ..io import load_nifti, resolve_frame_window, save_nifti
from ..kernels.bspline import bspline4_coefficients, sample_bspline4
from ..preprocessing.smooth import smooth_volume, spatial_kernels


def parse_pe_direction(pe_direction):
    """Parse BIDS PhaseEncodingDirection ('i', 'i-', 'j', 'j-', 'k', 'k-') -> (axis, polarity)."""
    s = str(pe_direction).strip().lower()
    mapping = {
        "i": (0, 1.0), "i+": (0, 1.0), "i-": (0, -1.0), "x": (0, 1.0), "x-": (0, -1.0),
        "j": (1, 1.0), "j+": (1, 1.0), "j-": (1, -1.0), "y": (1, 1.0), "y-": (1, -1.0),
        "k": (2, 1.0), "k+": (2, 1.0), "k-": (2, -1.0), "z": (2, 1.0), "z-": (2, -1.0),
    }
    if s not in mapping:
        raise ValueError(f"Unsupported PhaseEncodingDirection: {pe_direction!r}")
    return mapping[s]


def phasediff_to_radians(phasediff):
    """Convert raw scanner phasediff volume (e.g. Siemens [0, 4096] or [-4096, 4096]) to [-pi, pi]."""
    arr = np.asarray(phasediff, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr)
    vmin, vmax = float(np.min(finite)), float(np.max(finite))
    # Already in radians [-pi, pi] or [0, 2*pi]
    if vmin >= -np.pi - 0.1 and vmax <= np.pi + 0.1:
        return arr.copy()
    if vmin >= -0.1 and vmax <= 2.0 * np.pi + 0.1:
        return ((arr + np.pi) % (2.0 * np.pi)) - np.pi
    # Siemens unsigned [0, 4096]
    if vmin >= 0.0 and vmax > 100.0:
        scale = 4096.0 if vmax <= 4096.5 else float(vmax)
        return (arr / scale) * (2.0 * np.pi) - np.pi
    # Signed integer [-4096, 4096] or similar symmetric range
    max_abs = max(abs(vmin), abs(vmax))
    return (arr / max_abs) * np.pi


def _morph_erode_3d(mask, iterations=1):
    """3D 6-connected binary erosion in pure NumPy."""
    m = np.asarray(mask, dtype=bool).copy()
    for _ in range(int(iterations)):
        if m.shape[0] < 3 or m.shape[1] < 3 or m.shape[2] < 3:
            break
        out = np.zeros_like(m)
        out[1:-1, 1:-1, 1:-1] = (
            m[1:-1, 1:-1, 1:-1]
            & m[:-2, 1:-1, 1:-1] & m[2:, 1:-1, 1:-1]
            & m[1:-1, :-2, 1:-1] & m[1:-1, 2:, 1:-1]
            & m[1:-1, 1:-1, :-2] & m[1:-1, 1:-1, 2:]
        )
        m = out
    return m


def _morph_dilate_3d(mask, iterations=1):
    """3D 6-connected binary dilation in pure NumPy."""
    m = np.asarray(mask, dtype=bool).copy()
    for _ in range(int(iterations)):
        out = m.copy()
        out[1:, :, :] |= m[:-1, :, :]
        out[:-1, :, :] |= m[1:, :, :]
        out[:, 1:, :] |= m[:, :-1, :]
        out[:, :-1, :] |= m[:, 1:, :]
        out[:, :, 1:] |= m[:, :, :-1]
        out[:, :, :-1] |= m[:, :, 1:]
        m = out
    return m


def _largest_component_3d(mask):
    """Keep only the largest 6-connected component of a 3D boolean mask."""
    from ..stats.clusters import label_connected_components_3d

    labels, n_comp = label_connected_components_3d(mask, connectivity=6)
    if n_comp <= 1:
        return np.asarray(mask, dtype=bool)
    counts = np.bincount(labels.ravel(), minlength=n_comp + 1)
    counts[0] = 0
    return labels == int(np.argmax(counts))


def _fill_holes_3d(mask):
    """Fill internal 3D holes by finding the exterior connected component (SPM pm_brain_mask fill_it)."""
    from ..stats.clusters import label_connected_components_3d

    m = np.asarray(mask, dtype=bool)
    # Pad by 1 False voxel on all sides so the exterior is guaranteed to be a single component
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    labels, _ = label_connected_components_3d(~padded, connectivity=6)
    exterior_id = int(labels[0, 0, 0])
    filled_padded = labels != exterior_id
    return filled_padded[1:-1, 1:-1, 1:-1]


def _otsu_brain_mask(magnitude, affine=None):
    """Estimate a clean 3D intracranial brain mask from a fieldmap magnitude image.

    Follows SPM ``pm_brain_mask.m``: Otsu initial threshold -> morphological opening
    (erode -> largest connected component -> dilate) to strip scalp/neck -> hole filling
    -> 5 mm Gaussian smoothing > 0.5.
    """
    mag = np.asarray(magnitude, dtype=np.float64)
    pos = mag[mag > 0.0]
    if pos.size == 0:
        return np.zeros(mag.shape, dtype=bool)
    hist, edges = np.histogram(pos, bins=256)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1.0)
    m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1.0))[::-1]
    between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    thr = float(centers[int(np.argmax(between))]) * 0.65
    bm = mag > thr

    # Only run morphological scalp stripping on realistic 3D head volumes (>= 16 voxels/axis)
    if min(mag.shape) >= 16:
        eroded = _morph_erode_3d(bm, iterations=2)
        if np.any(eroded):
            bm = _morph_dilate_3d(_largest_component_3d(eroded), iterations=3)
            bm = _fill_holes_3d(bm)
            if affine is not None:
                k = spatial_kernels(np.asarray(affine, dtype=np.float64), (5.0, 5.0, 5.0))
                bm = smooth_volume(bm.astype(np.float64), k) > 0.5
    return bm


def unwrap_phase_3d(phase_rad, quality_weight, *, mask=None):
    """3D edge-reliability quality-guided phase unwrapping (zero external dependencies).

    Starts from the highest-SNR voxel inside ``mask`` and expands 6-connected edges in
    descending order of ``min(mag_u, mag_v) * (1 + cos(wrapped_diff))``, following smooth
    high-SNR paths and avoiding phase-wrap discontinuities.
    """
    phase = np.asarray(phase_rad, dtype=np.float64)
    qual = np.asarray(quality_weight, dtype=np.float64)
    if phase.ndim != 3 or qual.shape != phase.shape:
        raise ValueError("phase_rad and quality_weight must be matching 3D volumes.")

    valid = _otsu_brain_mask(qual) if mask is None else np.asarray(mask, dtype=bool)
    unwrapped = np.zeros_like(phase, dtype=np.float64)
    if not np.any(valid):
        return unwrapped

    nx, ny, nz = phase.shape
    visited = np.zeros((nx, ny, nz), dtype=bool)

    masked_q = np.where(valid, qual, -np.inf)
    seed_flat = int(np.argmax(masked_q))
    sx, sy, sz = np.unravel_index(seed_flat, (nx, ny, nz))
    unwrapped[sx, sy, sz] = phase[sx, sy, sz]
    visited[sx, sy, sz] = True

    two_pi = 2.0 * np.pi
    heap = []

    def push_neighbors(cx, cy, cz):
        mc = float(qual[cx, cy, cz])
        pc = float(phase[cx, cy, cz])
        for dx, dy, dz in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
            xx, yy, zz = cx + dx, cy + dy, cz + dz
            if 0 <= xx < nx and 0 <= yy < ny and 0 <= zz < nz:
                if valid[xx, yy, zz] and not visited[xx, yy, zz]:
                    dp = phase[xx, yy, zz] - pc
                    dp -= two_pi * np.rint(dp / two_pi)
                    edge_q = min(mc, float(qual[xx, yy, zz])) * (1.0 + np.cos(dp))
                    heapq.heappush(heap, (-edge_q, xx, yy, zz, cx, cy, cz))

    push_neighbors(int(sx), int(sy), int(sz))
    while heap:
        _, x, y, z, px, py, pz = heapq.heappop(heap)
        if visited[x, y, z]:
            continue
        ref_val = unwrapped[px, py, pz]
        diff = phase[x, y, z] - ref_val
        diff -= two_pi * np.rint(diff / two_pi)
        unwrapped[x, y, z] = ref_val + diff
        visited[x, y, z] = True
        push_neighbors(x, y, z)

    if np.any(visited):
        unwrapped[visited] -= float(np.median(unwrapped[visited]))
    return unwrapped


def phasediff_to_fieldmap_hz(phasediff, magnitude, delta_te_seconds, affine, *,
                             smooth_fwhm_mm=4.0, mask=None):
    """Convert a dual-echo phasediff + magnitude pair into a smoothed B0 fieldmap in Hz."""
    dte = float(delta_te_seconds)
    if not np.isfinite(dte) or dte <= 0.0:
        raise ValueError("delta_te_seconds must be positive and finite.")
    phase_rad = phasediff_to_radians(phasediff)
    mag = np.asarray(magnitude, dtype=np.float64)
    valid_mask = _otsu_brain_mask(mag, affine=affine) if mask is None else np.asarray(mask, dtype=bool)
    unwrapped = unwrap_phase_3d(phase_rad, mag, mask=valid_mask)
    hz = unwrapped / (2.0 * np.pi * dte)
    if smooth_fwhm_mm and smooth_fwhm_mm > 0.0:
        # Match SPM pm_make_fieldmap.m line 199 & pm_smooth_phasemap.m:
        # numerator masks out exterior voxels, denominator uses full-volume 1/angvar ~ mag^2.
        kernels = spatial_kernels(np.asarray(affine, dtype=np.float64), (smooth_fwhm_mm,) * 3)
        w_full = np.maximum(mag, 1e-3) ** 2
        num = smooth_volume(np.where(valid_mask, hz, 0.0) * w_full, kernels)
        den = smooth_volume(w_full, kernels)
        hz = np.divide(num, den, out=np.zeros_like(hz), where=den > 1e-12)
    return hz


def hz_to_vdm(fieldmap_hz, total_readout_time_seconds, *, pe_direction="j-"):
    """Convert B0 fieldmap (Hz) to Voxel Displacement Map (voxels) matching SPM FieldMap('FM2VDM')."""
    trt = float(total_readout_time_seconds)
    if not np.isfinite(trt) or trt <= 0.0:
        raise ValueError("total_readout_time_seconds must be positive and finite.")
    _, polarity = parse_pe_direction(pe_direction)
    return np.asarray(fieldmap_hz, dtype=np.float64) * trt * polarity


def _sample_volume_bspline4(volume_xyz, tx_xyz, ty_xyz, tz_xyz):
    """Sample a 3D (X, Y, Z) volume at (tx, ty, tz) coordinates using 4th-degree B-splines."""
    vol = np.asarray(volume_xyz, dtype=np.float64)
    sx, sy, sz = vol.shape
    input_zyx = np.ascontiguousarray(np.where(np.isfinite(vol), vol, 0.0).transpose(2, 1, 0))
    coeffs = np.empty_like(input_zyx)
    bspline4_coefficients(input_zyx, coeffs)

    out_shape = tx_xyz.shape
    # sample_bspline4 expects SPM 1-based coordinates in (Z, Y, X) flattened order
    tx_1d = np.ascontiguousarray(tx_xyz.transpose(2, 1, 0), dtype=np.float64).ravel() + 1.0
    ty_1d = np.ascontiguousarray(ty_xyz.transpose(2, 1, 0), dtype=np.float64).ravel() + 1.0
    tz_1d = np.ascontiguousarray(tz_xyz.transpose(2, 1, 0), dtype=np.float64).ravel() + 1.0
    inside = (
        (tx_1d >= 1.0 - 0.05) & (tx_1d <= sx + 0.05)
        & (ty_1d >= 1.0 - 0.05) & (ty_1d <= sy + 0.05)
        & (tz_1d >= 1.0 - 0.05) & (tz_1d <= sz + 0.05)
    )
    tx_c = np.clip(tx_1d, 1.0, float(sx))
    ty_c = np.clip(ty_1d, 1.0, float(sy))
    tz_c = np.clip(tz_1d, 1.0, float(sz))
    sampled = sample_bspline4(coeffs, tx_c, ty_c, tz_c)
    sampled = np.where(inside & np.isfinite(sampled), sampled, 0.0)
    return sampled.reshape(out_shape[::-1]).T


def resample_vdm_to_epi(vdm, vdm_affine, epi_shape, epi_affine):
    """Resample a 3D VDM onto the target EPI voxel grid using 4th-degree B-splines (SPM FieldMap_applyvdm)."""
    vdm_arr = np.asarray(vdm, dtype=np.float64)
    if vdm_arr.shape == tuple(epi_shape) and np.allclose(vdm_affine, epi_affine, atol=1e-4):
        return vdm_arr.copy()
    t_mat = np.linalg.solve(np.asarray(vdm_affine, dtype=np.float64), np.asarray(epi_affine, dtype=np.float64))
    nx, ny, nz = (int(epi_shape[0]), int(epi_shape[1]), int(epi_shape[2]))
    gx, gy, gz = np.meshgrid(
        np.arange(nx, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nz, dtype=np.float64),
        indexing="ij",
    )

    tx = t_mat[0, 0] * gx + t_mat[0, 1] * gy + t_mat[0, 2] * gz + t_mat[0, 3]
    ty = t_mat[1, 0] * gx + t_mat[1, 1] * gy + t_mat[1, 2] * gz + t_mat[1, 3]
    tz = t_mat[2, 0] * gx + t_mat[2, 1] * gy + t_mat[2, 2] * gz + t_mat[2, 3]

    return _sample_volume_bspline4(vdm_arr, tx, ty, tz)


def apply_vdm(bold_data, vdm, *, pe_direction="j-", jacobian_modulation=True,
              frame_affines=None, reference_affine=None):
    """Apply a Voxel Displacement Map to a 3D or 4D EPI using 4th-degree B-splines.

    Matches SPM ``FieldMap_applyvdm.m``: shifts sampling coordinates along the phase-encoding
    axis by ``+vdm`` (optionally composed with per-frame rigid motion affines) and multiplies
    by the Jacobian determinant ``max(1 + d(vdm)/d(pe), 0)`` when ``jacobian_modulation=True``.
    """
    arr = np.asarray(bold_data, dtype=np.float64)
    is_3d = arr.ndim == 3
    if is_3d:
        arr = arr[..., None]
    if arr.ndim != 4:
        raise ValueError(f"Expected 3D or 4D EPI array, got shape {arr.shape}")

    nx, ny, nz, n_frames = arr.shape
    vdm_arr = np.asarray(vdm, dtype=np.float64)
    if vdm_arr.shape != (nx, ny, nz):
        raise ValueError(f"VDM shape {vdm_arr.shape} must match EPI spatial shape {(nx, ny, nz)}")

    pe_axis, _ = parse_pe_direction(pe_direction)
    gx, gy, gz = np.meshgrid(
        np.arange(nx, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nz, dtype=np.float64),
        indexing="ij",
    )

    jac = None
    if jacobian_modulation:
        dv = np.gradient(vdm_arr, axis=pe_axis)
        jac = np.maximum(1.0 + dv, 0.0)

    out = np.empty_like(arr, dtype=np.float64)
    use_affines = frame_affines is not None
    ref_aff = np.asarray(reference_affine, dtype=np.float64) if reference_affine is not None else (
        np.asarray(frame_affines[0], dtype=np.float64) if use_affines else None
    )

    if not use_affines:
        # Precompute shared SPM 1-based sampling grid once across all frames
        tx, ty, tz = gx.copy(), gy.copy(), gz.copy()
        if pe_axis == 0:
            tx = tx + vdm_arr
        elif pe_axis == 1:
            ty = ty + vdm_arr
        else:
            tz = tz + vdm_arr
        tx_1d = np.ascontiguousarray(tx.transpose(2, 1, 0), dtype=np.float64).ravel() + 1.0
        ty_1d = np.ascontiguousarray(ty.transpose(2, 1, 0), dtype=np.float64).ravel() + 1.0
        tz_1d = np.ascontiguousarray(tz.transpose(2, 1, 0), dtype=np.float64).ravel() + 1.0
        inside = (
            (tx_1d >= 0.95) & (tx_1d <= nx + 0.05)
            & (ty_1d >= 0.95) & (ty_1d <= ny + 0.05)
            & (tz_1d >= 0.95) & (tz_1d <= nz + 0.05)
        )
        tx_c = np.clip(tx_1d, 1.0, float(nx))
        ty_c = np.clip(ty_1d, 1.0, float(ny))
        tz_c = np.clip(tz_1d, 1.0, float(nz))
        out_shape_zyx = (nz, ny, nx)
        coeffs = np.empty(out_shape_zyx, dtype=np.float64)
        for t_idx in range(n_frames):
            vol = arr[..., t_idx]
            input_zyx = np.ascontiguousarray(np.where(np.isfinite(vol), vol, 0.0).transpose(2, 1, 0))
            bspline4_coefficients(input_zyx, coeffs)
            sampled = sample_bspline4(coeffs, tx_c, ty_c, tz_c)
            warped = np.where(inside & np.isfinite(sampled), sampled, 0.0).reshape(out_shape_zyx).T
            if jac is not None:
                warped *= jac
            out[..., t_idx] = warped
    else:
        for t in range(n_frames):
            t_mat = np.linalg.solve(np.asarray(frame_affines[t], dtype=np.float64), ref_aff)
            tx = t_mat[0, 0] * gx + t_mat[0, 1] * gy + t_mat[0, 2] * gz + t_mat[0, 3]
            ty = t_mat[1, 0] * gx + t_mat[1, 1] * gy + t_mat[1, 2] * gz + t_mat[1, 3]
            tz = t_mat[2, 0] * gx + t_mat[2, 1] * gy + t_mat[2, 2] * gz + t_mat[2, 3]
            if pe_axis == 0:
                tx = tx + vdm_arr
            elif pe_axis == 1:
                ty = ty + vdm_arr
            else:
                tz = tz + vdm_arr
            warped = _sample_volume_bspline4(arr[..., t], tx, ty, tz)
            if jac is not None:
                warped *= jac
            out[..., t] = warped

    return out[..., 0] if is_3d else out


def run_fieldmap(bold_path, output_dir, *, vdm_path=None, phasediff_path=None, magnitude_path=None,
                 delta_te_seconds=None, total_readout_time_seconds=None, pe_direction="j-",
                 smooth_fwhm_mm=4.0, jacobian_modulation=True, drop_first=0, drop_last=0):
    """Run SPM-aligned susceptibility distortion correction from a VDM or dual-echo fieldmap."""
    drop_first = operator.index(drop_first)
    drop_last = operator.index(drop_last)
    if drop_first < 0 or drop_last < 0:
        raise ValueError(f"drop_first ({drop_first}) and drop_last ({drop_last}) must be non-negative integers.")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    bold_img = load_nifti(bold_path)
    if len(bold_img.shape) == 4:
        start_frame, stop_frame = resolve_frame_window(
            bold_img.shape[3], drop_first=drop_first, drop_last=drop_last, min_frames=1
        )
        frames_info = {
            "original": int(bold_img.shape[3]),
            "drop_first": int(start_frame),
            "drop_last": int(bold_img.shape[3] - stop_frame),
            "kept": int(stop_frame - start_frame),
        }
        bold_data = bold_img.frames(start_frame, stop_frame, dtype=np.float64)
    else:
        if drop_first > 0 or drop_last > 0:
            raise ValueError("drop_first and drop_last require a 4D EPI input.")
        frames_info = {"original": 1, "drop_first": 0, "drop_last": 0, "kept": 1}
        bold_data = bold_img.frame(dtype=np.float64)
    epi_shape = bold_img.shape[:3]

    if vdm_path is not None:
        vdm_img = load_nifti(vdm_path)
        vdm_epi = resample_vdm_to_epi(vdm_img.frame(dtype=np.float64), vdm_img.affine, epi_shape, bold_img.affine)
        source_mode = "vdm"
    elif phasediff_path is not None and magnitude_path is not None:
        if delta_te_seconds is None or total_readout_time_seconds is None:
            raise ValueError("Dual-echo fieldmap mode requires delta_te_seconds and total_readout_time_seconds.")
        pd_img = load_nifti(phasediff_path)
        mag_img = load_nifti(magnitude_path)
        hz = phasediff_to_fieldmap_hz(
            pd_img.frame(dtype=np.float64), mag_img.frame(dtype=np.float64),
            delta_te_seconds, pd_img.affine, smooth_fwhm_mm=smooth_fwhm_mm,
        )
        vdm_fmap = hz_to_vdm(hz, total_readout_time_seconds, pe_direction=pe_direction)
        save_nifti(out / "fieldmap_hz.nii", hz, affine=pd_img.affine, like=pd_img, dtype=np.float32, space_code=1)
        save_nifti(out / "vdm_fmap.nii", vdm_fmap, affine=pd_img.affine, like=pd_img, dtype=np.float32, space_code=1)
        vdm_epi = resample_vdm_to_epi(vdm_fmap, pd_img.affine, epi_shape, bold_img.affine)
        source_mode = "phasediff"
    else:
        raise ValueError("Provide either vdm_path, or both phasediff_path and magnitude_path.")

    save_nifti(out / "vdm_epi.nii", vdm_epi, affine=bold_img.affine, like=bold_img, dtype=np.float32, space_code=2)
    unwarped = apply_vdm(
        bold_data, vdm_epi, pe_direction=pe_direction, jacobian_modulation=jacobian_modulation,
    )
    unwarped_path = out / f"u{Path(bold_path).stem.replace('.nii', '')}.nii"
    save_nifti(unwarped_path, unwarped, affine=bold_img.affine, like=bold_img, dtype=np.float32, space_code=2)

    summary = {
        "source_mode": source_mode,
        "bold": str(bold_path),
        "unwarped_bold": str(unwarped_path),
        "frames": frames_info,
        "pe_direction": pe_direction,
        "jacobian_modulation": bool(jacobian_modulation),
        "vdm_min_vox": float(np.min(vdm_epi)),
        "vdm_max_vox": float(np.max(vdm_epi)),
    }
    (out / "fieldmap_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return out
