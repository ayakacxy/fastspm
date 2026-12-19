"""Pure-NumPy resting-state local metrics: ALFF, fALFF, ReHo (Kendall's W), and Degree Centrality."""

import json
from pathlib import Path

import numpy as np

from ..connectivity.fc import brain_mask_from_tpm
from ..io import load_nifti, save_nifti
from ..kernels.resting import (
    _compute_ranks_and_scatter,
    _reho_general_parallel,
    _reho_separable27_parallel,
)


def _standardize_within_mask(values_1d):
    """Return mean-normalized (m*) and z-scored (z*) 1D arrays over valid voxels."""
    vals = np.asarray(values_1d, dtype=np.float64)
    if vals.size == 0:
        return vals.copy(), vals.copy()
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    m_vals = vals / mean if abs(mean) > 1e-12 else np.zeros_like(vals)
    z_vals = (vals - mean) / std if std > 1e-12 else np.zeros_like(vals)
    return m_vals, z_vals


def _scatter_3d(shape, mask, values_1d, dtype=np.float32):
    out = np.zeros(shape, dtype=dtype)
    out[mask] = np.asarray(values_1d, dtype=dtype)
    return out


def _linear_detrend(y):
    """Remove mean and linear trend along axis=1 for a 2D (V, T) array."""
    t = y.shape[1]
    centered = y - np.mean(y, axis=1, keepdims=True)
    if t < 3:
        return centered
    x = np.linspace(-1.0, 1.0, t, dtype=np.float64)
    x /= np.linalg.norm(x)
    slope = centered @ x
    return centered - np.outer(slope, x)


def compute_alff_falff(bold_data, tr_seconds, *, low_hz=0.01, high_hz=0.08,
                       detrend=True, mask=None):
    """Compute voxelwise ALFF, fALFF, and their mean-normalized / z-scored maps.

    Note: fALFF requires the full frequency spectrum as its denominator, so it should
    ideally be computed on BOLD data before bandpass filtering.
    """
    bold = np.asarray(bold_data, dtype=np.float64)
    if bold.ndim != 4 or bold.shape[3] < 4:
        raise ValueError(f"Expected 4D BOLD with >=4 frames, got shape {bold.shape}")
    tr = float(tr_seconds)
    if not np.isfinite(tr) or tr <= 0.0:
        raise ValueError("tr_seconds must be positive and finite.")
    if not (0.0 < low_hz < high_hz):
        raise ValueError("Require 0 < low_hz < high_hz.")

    shape3 = bold.shape[:3]
    if mask is not None:
        brain_mask = np.asarray(mask, dtype=bool)
        if brain_mask.shape != shape3:
            raise ValueError(f"Mask shape {brain_mask.shape} does not match BOLD shape {shape3}")
    else:
        brain_mask = np.any(bold != 0.0, axis=3)

    vox = bold[brain_mask]  # (V, T)
    if detrend:
        vox = _linear_detrend(vox)
    else:
        vox = vox - np.mean(vox, axis=1, keepdims=True)

    t = vox.shape[1]
    freqs = np.fft.rfftfreq(t, d=tr)
    band = (freqs >= low_hz) & (freqs <= high_hz)
    pos_freq = freqs > 0.0
    if not np.any(band):
        raise ValueError(f"No FFT frequency bins fall within [{low_hz}, {high_hz}] Hz for T={t}, TR={tr}.")

    # Single-sided amplitude spectrum
    amp = np.abs(np.fft.rfft(vox, axis=1)) * (2.0 / t)
    alff_1d = np.mean(amp[:, band], axis=1)
    band_sum = np.sum(amp[:, band], axis=1)
    total_sum = np.sum(amp[:, pos_freq], axis=1)
    falff_1d = np.divide(band_sum, total_sum, out=np.zeros_like(band_sum), where=total_sum > 1e-12)

    malff_1d, zalff_1d = _standardize_within_mask(alff_1d)
    mfalff_1d, zfalff_1d = _standardize_within_mask(falff_1d)

    return {
        "alff": _scatter_3d(shape3, brain_mask, alff_1d),
        "malff": _scatter_3d(shape3, brain_mask, malff_1d),
        "zalff": _scatter_3d(shape3, brain_mask, zalff_1d),
        "falff": _scatter_3d(shape3, brain_mask, falff_1d),
        "mfalff": _scatter_3d(shape3, brain_mask, mfalff_1d),
        "zfalff": _scatter_3d(shape3, brain_mask, zfalff_1d),
        "n_voxels": int(np.count_nonzero(brain_mask)),
        "band_bins": int(np.count_nonzero(band)),
    }


def _neighbor_offsets(neighbors):
    if neighbors not in (7, 19, 27):
        raise ValueError("neighbors must be 7, 19, or 27.")
    max_sq = {7: 1, 19: 2, 27: 3}[neighbors]
    return [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if dx * dx + dy * dy + dz * dz <= max_sq
    ]


def compute_reho(bold_data, *, neighbors=27, mask=None):
    """Compute Regional Homogeneity (Kendall's W, Zang et al. 2004) in parallel."""
    bold = np.ascontiguousarray(bold_data, dtype=np.float64)
    if bold.ndim != 4 or bold.shape[3] < 3:
        raise ValueError(f"Expected 4D BOLD with >=3 frames, got shape {bold.shape}")
    shape3 = bold.shape[:3]

    if mask is not None:
        brain_mask = np.ascontiguousarray(mask, dtype=bool)
        if brain_mask.shape != shape3:
            raise ValueError(f"Mask shape {brain_mask.shape} does not match BOLD shape {shape3}")
    else:
        brain_mask = np.any(bold != 0.0, axis=3)

    padded, valid = _compute_ranks_and_scatter(bold, brain_mask)
    if neighbors == 27:
        reho_3d = _reho_separable27_parallel(padded, valid)
    else:
        offsets = np.asarray(_neighbor_offsets(neighbors), dtype=np.int32)
        reho_3d = _reho_general_parallel(padded, valid, offsets)

    active = reho_3d > 0.0
    mreho_1d, zreho_1d = _standardize_within_mask(reho_3d[active])
    return {
        "reho": reho_3d,
        "mreho": _scatter_3d(shape3, active, mreho_1d),
        "zreho": _scatter_3d(shape3, active, zreho_1d),
        "n_voxels": int(np.count_nonzero(active)),
        "neighbors": int(neighbors),
    }


def compute_degree_centrality(bold_data, *, r_threshold=0.25, mask=None, block_size=2048):
    """Compute voxelwise binary and weighted positive Degree Centrality in blocked BLAS."""
    bold = np.asarray(bold_data, dtype=np.float64)
    if bold.ndim != 4 or bold.shape[3] < 3:
        raise ValueError(f"Expected 4D BOLD with >=3 frames, got shape {bold.shape}")
    shape3 = bold.shape[:3]

    if mask is not None:
        brain_mask = np.asarray(mask, dtype=bool)
        if brain_mask.shape != shape3:
            raise ValueError(f"Mask shape {brain_mask.shape} does not match BOLD shape {shape3}")
    else:
        brain_mask = np.any(bold != 0.0, axis=3)

    vox = bold[brain_mask]
    centered = vox - np.mean(vox, axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    valid_rel = norms > 1e-12

    unit = np.zeros_like(centered)
    unit[valid_rel] = centered[valid_rel] / norms[valid_rel, None]
    v_count = unit.shape[0]
    thr = float(r_threshold)

    dc_bin = np.zeros(v_count, dtype=np.float64)
    dc_w = np.zeros(v_count, dtype=np.float64)

    for start in range(0, v_count, int(block_size)):
        end = min(start + int(block_size), v_count)
        corr = unit[start:end] @ unit.T  # (B, V)
        # Exclude self-correlation along the diagonal
        idx = np.arange(end - start)
        corr[idx, start + idx] = 0.0
        above = corr > thr
        dc_bin[start:end] = np.sum(above, axis=1)
        dc_w[start:end] = np.sum(np.where(above, corr, 0.0), axis=1)

    dc_bin[~valid_rel] = 0.0
    dc_w[~valid_rel] = 0.0
    _, zdc_bin = _standardize_within_mask(dc_bin[valid_rel])
    _, zdc_w = _standardize_within_mask(dc_w[valid_rel])

    valid_mask = np.zeros(shape3, dtype=bool)
    valid_mask[brain_mask] = valid_rel

    return {
        "dc_binary": _scatter_3d(shape3, brain_mask, dc_bin),
        "dc_weighted": _scatter_3d(shape3, brain_mask, dc_w),
        "zdc_binary": _scatter_3d(shape3, valid_mask, zdc_bin),
        "zdc_weighted": _scatter_3d(shape3, valid_mask, zdc_w),
        "n_voxels": int(np.count_nonzero(valid_mask)),
        "r_threshold": thr,
    }


def run_resting(bold_path, output_dir, *, tr_seconds=None, low_hz=0.01, high_hz=0.08,
                neighbors=27, compute_dc=False, dc_threshold=0.25,
                mask_path=None, tpm_path=None):
    """Compute ALFF, fALFF, ReHo, and optional Degree Centrality maps and save NIfTI outputs."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    bold_img = load_nifti(bold_path)
    bold_data = bold_img.frames(dtype=np.float64)
    tr = float(tr_seconds) if tr_seconds is not None else bold_img.tr_seconds
    if tr is None or tr <= 0:
        raise ValueError("Provide --tr or ensure the NIfTI header stores a positive TR.")

    mask = None
    if mask_path is not None:
        mask = load_nifti(mask_path).frame() > 0
    elif tpm_path is not None:
        mask = brain_mask_from_tpm(tpm_path, bold_data.shape[:3], bold_img.affine)

    alff_res = compute_alff_falff(bold_data, tr, low_hz=low_hz, high_hz=high_hz, mask=mask)
    reho_res = compute_reho(bold_data, neighbors=neighbors, mask=mask)

    for key in ("alff", "malff", "zalff", "falff", "mfalff", "zfalff"):
        save_nifti(out / f"{key}.nii", alff_res[key], affine=bold_img.affine, like=bold_img,
                   dtype=np.float32, space_code=2)
    for key in ("reho", "mreho", "zreho"):
        save_nifti(out / f"{key}.nii", reho_res[key], affine=bold_img.affine, like=bold_img,
                   dtype=np.float32, space_code=2)

    summary = {
        "bold": str(bold_path),
        "tr_seconds": tr,
        "band_hz": [float(low_hz), float(high_hz)],
        "neighbors": int(neighbors),
        "n_voxels_alff": alff_res["n_voxels"],
        "n_voxels_reho": reho_res["n_voxels"],
    }

    if compute_dc:
        dc_res = compute_degree_centrality(bold_data, r_threshold=dc_threshold, mask=mask)
        for key in ("dc_binary", "dc_weighted", "zdc_binary", "zdc_weighted"):
            save_nifti(out / f"{key}.nii", dc_res[key], affine=bold_img.affine, like=bold_img,
                       dtype=np.float32, space_code=2)
        summary["dc_threshold"] = float(dc_threshold)
        summary["n_voxels_dc"] = dc_res["n_voxels"]

    (out / "resting_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return out
