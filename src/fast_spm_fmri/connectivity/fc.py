"""Pure-NumPy functional connectivity: ROI-to-ROI connectome and seed-to-voxel maps."""

import base64
from html import escape
import json
from pathlib import Path
import struct
import zlib

import numpy as np

from ..io import load_deformation, load_nifti, save_nifti


def resample_atlas_nearest(atlas_vol, atlas_affine, target_shape, target_affine):
    """Resample a 3D integer-label atlas onto a target grid using nearest-neighbor lookup."""
    atlas = np.asarray(atlas_vol)
    if atlas.ndim != 3:
        raise ValueError(f"Expected 3D atlas volume, got shape {atlas.shape}")
    if tuple(atlas.shape) == tuple(target_shape) and np.allclose(atlas_affine, target_affine, atol=1e-4):
        return np.rint(atlas).astype(np.int32)

    m = np.linalg.solve(np.asarray(atlas_affine, dtype=np.float64), np.asarray(target_affine, dtype=np.float64))
    nx, ny, nz = (int(target_shape[0]), int(target_shape[1]), int(target_shape[2]))
    gx = np.arange(nx, dtype=np.float64)[:, None, None]
    gy = np.arange(ny, dtype=np.float64)[None, :, None]
    gz = np.arange(nz, dtype=np.float64)[None, None, :]

    sx = np.rint(m[0, 0] * gx + m[0, 1] * gy + m[0, 2] * gz + m[0, 3]).astype(np.int64)
    sy = np.rint(m[1, 0] * gx + m[1, 1] * gy + m[1, 2] * gz + m[1, 3]).astype(np.int64)
    sz = np.rint(m[2, 0] * gx + m[2, 1] * gy + m[2, 2] * gz + m[2, 3]).astype(np.int64)

    ax, ay, az = atlas.shape
    inside = (sx >= 0) & (sx < ax) & (sy >= 0) & (sy < ay) & (sz >= 0) & (sz < az)
    out = np.zeros((nx, ny, nz), dtype=np.int32)
    out[inside] = np.rint(atlas[sx[inside], sy[inside], sz[inside]]).astype(np.int32)
    return out


def warp_atlas_with_deformation(atlas_vol, atlas_affine, deformation_field, deformation_affine,
                                target_shape, target_affine):
    """Warp a 3D integer-label MNI atlas into a target native grid via an SPM iy_ deformation field.

    ``deformation_field`` has shape ``(X, Y, Z, 3)`` storing MNI world coordinates (mm) for each
    voxel in ``deformation_affine`` space (i.e. SPM's ``iy_*.nii``). For each voxel on the target
    BOLD grid, its MNI world coordinate is sampled trilinearly from ``deformation_field`` and then
    looked up in ``atlas_vol`` with nearest-neighbor interpolation to preserve integer ROI labels.
    """
    atlas = np.asarray(atlas_vol)
    field = np.asarray(deformation_field, dtype=np.float64)
    if atlas.ndim != 3:
        raise ValueError(f"Expected 3D atlas volume, got shape {atlas.shape}")
    if field.ndim != 4 or field.shape[3] != 3:
        raise ValueError(f"Expected (X, Y, Z, 3) deformation field, got shape {field.shape}")

    # Map target BOLD voxels -> deformation field voxel coordinates.
    m_def = np.linalg.solve(np.asarray(deformation_affine, dtype=np.float64),
                            np.asarray(target_affine, dtype=np.float64))
    nx, ny, nz = (int(target_shape[0]), int(target_shape[1]), int(target_shape[2]))
    gx = np.arange(nx, dtype=np.float64)[:, None, None]
    gy = np.arange(ny, dtype=np.float64)[None, :, None]
    gz = np.arange(nz, dtype=np.float64)[None, None, :]

    ux = m_def[0, 0] * gx + m_def[0, 1] * gy + m_def[0, 2] * gz + m_def[0, 3]
    uy = m_def[1, 0] * gx + m_def[1, 1] * gy + m_def[1, 2] * gz + m_def[1, 3]
    uz = m_def[2, 0] * gx + m_def[2, 1] * gy + m_def[2, 2] * gz + m_def[2, 3]

    fx, fy, fz = field.shape[:3]
    valid_def = (
        (ux >= 0.0) & (ux <= fx - 1.0)
        & (uy >= 0.0) & (uy <= fy - 1.0)
        & (uz >= 0.0) & (uz <= fz - 1.0)
    )
    out = np.zeros((nx, ny, nz), dtype=np.int32)
    if not np.any(valid_def):
        return out

    vx = ux[valid_def]
    vy = uy[valid_def]
    vz = uz[valid_def]

    i0 = np.floor(vx).astype(np.int64)
    j0 = np.floor(vy).astype(np.int64)
    k0 = np.floor(vz).astype(np.int64)
    i1 = np.minimum(i0 + 1, fx - 1)
    j1 = np.minimum(j0 + 1, fy - 1)
    k1 = np.minimum(k0 + 1, fz - 1)
    dx = (vx - i0)[:, None]
    dy = (vy - j0)[:, None]
    dz = (vz - k0)[:, None]

    # Trilinear interpolation of MNI world coordinates (N_valid, 3).
    c000 = field[i0, j0, k0]
    c100 = field[i1, j0, k0]
    c010 = field[i0, j1, k0]
    c110 = field[i1, j1, k0]
    c001 = field[i0, j0, k1]
    c101 = field[i1, j0, k1]
    c011 = field[i0, j1, k1]
    c111 = field[i1, j1, k1]
    c00 = c000 * (1.0 - dx) + c100 * dx
    c10 = c010 * (1.0 - dx) + c110 * dx
    c01 = c001 * (1.0 - dx) + c101 * dx
    c11 = c011 * (1.0 - dx) + c111 * dx
    c0 = c00 * (1.0 - dy) + c10 * dy
    c1 = c01 * (1.0 - dy) + c11 * dy
    mni_mm = c0 * (1.0 - dz) + c1 * dz

    # Map MNI world coordinates -> atlas voxel coordinates (nearest-neighbor).
    inv_atlas = np.linalg.inv(np.asarray(atlas_affine, dtype=np.float64))
    finite = np.all(np.isfinite(mni_mm), axis=1)
    atlas_ijk = np.full(mni_mm.shape, -1, dtype=np.int64)
    if np.any(finite):
        pts = mni_mm[finite] @ inv_atlas[:3, :3].T + inv_atlas[:3, 3]
        atlas_ijk[finite] = np.rint(pts).astype(np.int64)

    ax, ay, az = atlas.shape
    in_atlas = (
        finite
        & (atlas_ijk[:, 0] >= 0) & (atlas_ijk[:, 0] < ax)
        & (atlas_ijk[:, 1] >= 0) & (atlas_ijk[:, 1] < ay)
        & (atlas_ijk[:, 2] >= 0) & (atlas_ijk[:, 2] < az)
    )
    sampled = np.zeros(vx.shape[0], dtype=np.int32)
    if np.any(in_atlas):
        ijk = atlas_ijk[in_atlas]
        sampled[in_atlas] = np.rint(atlas[ijk[:, 0], ijk[:, 1], ijk[:, 2]]).astype(np.int32)
    out[valid_def] = sampled
    return out


def extract_roi_timeseries(bold_data, atlas_labels, *, labels=None, mask=None, drop_empty=True):
    """Extract mean BOLD time series for each integer ROI label in a single vectorized pass."""
    bold = np.asarray(bold_data, dtype=np.float64)
    if bold.ndim != 4:
        raise ValueError(f"Expected 4D BOLD array, got shape {bold.shape}")
    atlas = np.asarray(atlas_labels, dtype=np.int32)
    if atlas.shape != bold.shape[:3]:
        raise ValueError(f"Atlas shape {atlas.shape} does not match BOLD spatial shape {bold.shape[:3]}")

    if mask is not None:
        valid_mask = np.asarray(mask, dtype=bool)
        if valid_mask.shape != bold.shape[:3]:
            raise ValueError(f"Mask shape {valid_mask.shape} does not match BOLD spatial shape {bold.shape[:3]}")
        atlas = np.where(valid_mask, atlas, 0)

    if labels is None:
        unique_labels = np.unique(atlas)
        target_labels = unique_labels[unique_labels > 0]
    else:
        target_labels = np.asarray(labels, dtype=np.int32)

    t = bold.shape[3]
    if target_labels.size == 0:
        return np.empty((0, t), dtype=np.float64), target_labels, np.empty(0, dtype=np.int64)

    flat_atlas = atlas.reshape(-1)
    flat_bold = bold.reshape(-1, t)

    # Map each voxel's label to an index in [0, R) via sorted search.
    order = np.argsort(target_labels)
    sorted_labels = target_labels[order]
    pos = np.searchsorted(sorted_labels, flat_atlas)
    in_bounds = pos < sorted_labels.size
    matched = np.zeros(flat_atlas.shape, dtype=bool)
    matched[in_bounds] = sorted_labels[pos[in_bounds]] == flat_atlas[in_bounds]

    vox_idx = np.flatnonzero(matched)
    roi_idx = order[pos[vox_idx]]

    r_count = target_labels.size
    counts = np.bincount(roi_idx, minlength=r_count).astype(np.int64)
    sums = np.zeros((r_count, t), dtype=np.float64)
    np.add.at(sums, roi_idx, flat_bold[vox_idx])

    if drop_empty:
        keep = counts > 0
        target_labels = target_labels[keep]
        counts = counts[keep]
        sums = sums[keep]
        timeseries = sums / counts[:, None]
    else:
        timeseries = np.full((r_count, t), np.nan, dtype=np.float64)
        nonzero = counts > 0
        timeseries[nonzero] = sums[nonzero] / counts[nonzero, None]

    return timeseries, target_labels, counts


def pearson_correlation_matrix(timeseries):
    """Compute the symmetric (R, R) Pearson correlation matrix for (R, T) time series."""
    ts = np.asarray(timeseries, dtype=np.float64)
    if ts.ndim != 2:
        raise ValueError(f"Expected 2D (R, T) time series array, got shape {ts.shape}")
    r_count = ts.shape[0]
    if r_count == 0:
        return np.empty((0, 0), dtype=np.float64)

    centered = ts - np.mean(ts, axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    valid = np.isfinite(norms) & (norms > 0.0)
    unit = np.zeros_like(centered)
    unit[valid] = centered[valid] / norms[valid, None]

    corr = unit @ unit.T
    corr = np.clip(corr, -1.0, 1.0)
    # Zero rows/cols for constant or invalid ROIs, set valid diagonal to exact 1.0.
    corr[~valid, :] = 0.0
    corr[:, ~valid] = 0.0
    idx = np.flatnonzero(valid)
    corr[idx, idx] = 1.0
    return corr


def fisher_z(r, *, clip=0.999999, zero_diagonal=True):
    """Apply Fisher r-to-z transform: z = arctanh(r)."""
    r_arr = np.asarray(r, dtype=np.float64)
    z = np.arctanh(np.clip(r_arr, -clip, clip))
    if zero_diagonal and z.ndim == 2 and z.shape[0] == z.shape[1]:
        np.fill_diagonal(z, 0.0)
    return z


def roi_connectivity(bold_data, atlas_labels, *, labels=None, mask=None, drop_empty=True):
    """Compute ROI mean time series, Pearson r matrix, and Fisher z matrix."""
    timeseries, valid_labels, counts = extract_roi_timeseries(
        bold_data, atlas_labels, labels=labels, mask=mask, drop_empty=drop_empty
    )
    r_mat = pearson_correlation_matrix(timeseries)
    z_mat = fisher_z(r_mat, zero_diagonal=True)
    return {
        "labels": valid_labels,
        "voxel_counts": counts,
        "timeseries": timeseries,
        "r": r_mat,
        "z": z_mat,
    }


def sphere_mask(shape, affine, center_mm, radius_mm=6.0):
    """Create a 3D boolean spherical mask centered at world coordinates (x, y, z) in mm."""
    nx, ny, nz = (int(shape[0]), int(shape[1]), int(shape[2]))
    aff = np.asarray(affine, dtype=np.float64)
    cx, cy, cz = (float(center_mm[0]), float(center_mm[1]), float(center_mm[2]))

    gx = np.arange(nx, dtype=np.float64)[:, None, None]
    gy = np.arange(ny, dtype=np.float64)[None, :, None]
    gz = np.arange(nz, dtype=np.float64)[None, None, :]

    wx = aff[0, 0] * gx + aff[0, 1] * gy + aff[0, 2] * gz + aff[0, 3]
    wy = aff[1, 0] * gx + aff[1, 1] * gy + aff[1, 2] * gz + aff[1, 3]
    wz = aff[2, 0] * gx + aff[2, 1] * gy + aff[2, 2] * gz + aff[2, 3]

    dist_sq = (wx - cx) ** 2 + (wy - cy) ** 2 + (wz - cz) ** 2
    return dist_sq <= float(radius_mm) ** 2


def seed_to_voxel(bold_data, seed_mask, *, mask=None):
    """Compute whole-brain seed-to-voxel Pearson r and Fisher z 3D maps."""
    bold = np.asarray(bold_data, dtype=np.float64)
    if bold.ndim != 4:
        raise ValueError(f"Expected 4D BOLD array, got shape {bold.shape}")
    seed = np.asarray(seed_mask, dtype=bool)
    if seed.shape != bold.shape[:3]:
        raise ValueError(f"Seed mask shape {seed.shape} does not match BOLD spatial shape {bold.shape[:3]}")
    if not np.any(seed):
        raise ValueError("Seed mask contains zero voxels.")

    seed_ts = np.mean(bold[seed], axis=0)
    seed_centered = seed_ts - np.mean(seed_ts)
    seed_norm = float(np.linalg.norm(seed_centered))
    if seed_norm == 0.0:
        zeros = np.zeros(bold.shape[:3], dtype=np.float32)
        return {"seed_timeseries": seed_ts, "r": zeros, "z": zeros.copy()}
    seed_unit = seed_centered / seed_norm

    if mask is not None:
        brain_mask = np.asarray(mask, dtype=bool)
        if brain_mask.shape != bold.shape[:3]:
            raise ValueError(f"Mask shape {brain_mask.shape} does not match BOLD spatial shape {bold.shape[:3]}")
    else:
        brain_mask = np.any(bold != 0.0, axis=3)

    vox = bold[brain_mask]  # (V, T)
    vox_centered = vox - np.mean(vox, axis=1, keepdims=True)
    vox_norms = np.linalg.norm(vox_centered, axis=1)
    valid = vox_norms > 0.0

    r_vals = np.zeros(vox.shape[0], dtype=np.float64)
    r_vals[valid] = (vox_centered[valid] @ seed_unit) / vox_norms[valid]
    r_vals = np.clip(r_vals, -1.0, 1.0)
    z_vals = fisher_z(r_vals, zero_diagonal=False)

    r_map = np.zeros(bold.shape[:3], dtype=np.float32)
    z_map = np.zeros(bold.shape[:3], dtype=np.float32)
    r_map[brain_mask] = r_vals.astype(np.float32)
    z_map[brain_mask] = z_vals.astype(np.float32)
    return {
        "seed_timeseries": seed_ts,
        "r": r_map,
        "z": z_map,
    }


def _diverging_rgb(r_matrix, vmin=-1.0, vmax=1.0):
    """Map a 2D correlation matrix to an (H, W, 3) uint8 blue-white-red RGB image."""
    x = np.clip((np.asarray(r_matrix, dtype=np.float64) - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    # 0.0 -> (37, 99, 235), 0.5 -> (255, 255, 255), 1.0 -> (220, 38, 38)
    rgb = np.empty(x.shape + (3,), dtype=np.uint8)
    neg = x < 0.5
    t_neg = np.where(neg, x * 2.0, 0.0)
    t_pos = np.where(~neg, (x - 0.5) * 2.0, 0.0)

    rgb[..., 0] = np.where(neg, 37.0 + t_neg * (255.0 - 37.0), 255.0 + t_pos * (220.0 - 255.0)).astype(np.uint8)
    rgb[..., 1] = np.where(neg, 99.0 + t_neg * (255.0 - 99.0), 255.0 + t_pos * (38.0 - 255.0)).astype(np.uint8)
    rgb[..., 2] = np.where(neg, 235.0 + t_neg * (255.0 - 235.0), 255.0 + t_pos * (38.0 - 255.0)).astype(np.uint8)
    return rgb


def _encode_png_rgb(rgb):
    """Encode an (H, W, 3) uint8 RGB array as PNG bytes using only the Python standard library."""
    h, w, _ = rgb.shape
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def render_fc_html(r_matrix, labels, *, label_names=None, title="ROI-to-ROI Functional Connectivity"):
    """Render a standalone offline HTML report with an embedded heatmap and summary cards."""
    r_mat = np.asarray(r_matrix, dtype=np.float64)
    n = r_mat.shape[0]
    triu = r_mat[np.triu_indices(n, k=1)] if n > 1 else np.array([0.0])
    mean_r = float(np.mean(triu))
    median_r = float(np.median(triu))
    max_r = float(np.max(triu))
    min_r = float(np.min(triu))

    rgb = _diverging_rgb(r_mat, vmin=-1.0, vmax=1.0)
    png_b64 = base64.b64encode(_encode_png_rgb(rgb)).decode("ascii")

    cards = [
        ("ROIs", str(n)),
        ("Edges", str(n * (n - 1) // 2)),
        ("Mean r", f"{mean_r:.3f}"),
        ("Median r", f"{median_r:.3f}"),
        ("Min / Max r", f"{min_r:.3f} / {max_r:.3f}"),
    ]
    card_html = "\n".join(
        f'<div class="card"><div class="label">{escape(k)}</div><div class="val">{escape(v)}</div></div>'
        for k, v in cards
    )

    display_names = [
        str(label_names.get(int(lbl), int(lbl))) if label_names else str(int(lbl))
        for lbl in labels
    ]
    tick_step = max(1, n // 10)
    tick_items = []
    for idx in range(0, n, tick_step):
        pct = (idx + 0.5) / max(n, 1) * 100.0
        tick_items.append(f'<span style="left:{pct:.2f}%">{escape(display_names[idx][:10])}</span>')
    ticks_html = "".join(tick_items)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #f3f4f6; color: #111827; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 820px; margin: 0 auto; }}
  h1 {{ font-size: 20px; margin: 0 0 16px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .card {{ background: #fff; border-radius: 8px; padding: 12px 14px; box-shadow: 0 1px 2px rgba(0,0,0,.06); }}
  .card .label {{ font-size: 11px; color: #6b7280; text-transform: uppercase; letter-spacing: .04em; }}
  .card .val {{ font-size: 17px; font-weight: 600; margin-top: 4px; }}
  .panel {{ background: #fff; border-radius: 8px; padding: 20px; box-shadow: 0 1px 2px rgba(0,0,0,.06); }}
  .heatmap-row {{ display: flex; align-items: stretch; gap: 16px; justify-content: center; }}
  .heatmap-box {{ position: relative; width: 560px; max-width: 100%; }}
  .heatmap-box img {{ width: 100%; aspect-ratio: 1 / 1; image-rendering: pixelated; border: 1px solid #d1d5db; display: block; }}
  .ticks {{ position: relative; height: 22px; margin-top: 4px; font-size: 10px; color: #6b7280; }}
  .ticks span {{ position: absolute; transform: translateX(-50%); white-space: nowrap; }}
  .colorbar {{ width: 18px; background: linear-gradient(to bottom, #dc2626, #ffffff, #2563eb); border: 1px solid #d1d5db; border-radius: 3px; }}
  .cb-labels {{ display: flex; flex-direction: column; justify-content: space-between; font-size: 11px; color: #4b5563; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{escape(title)}</h1>
  <div class="cards">{card_html}</div>
  <div class="panel">
    <div class="heatmap-row">
      <div class="heatmap-box">
        <img src="data:image/png;base64,{png_b64}" alt="ROI-to-ROI Pearson r matrix"/>
        <div class="ticks">{ticks_html}</div>
      </div>
      <div class="colorbar"></div>
      <div class="cb-labels"><span>+1.0</span><span>0.0</span><span>-1.0</span></div>
    </div>
  </div>
</div>
</body>
</html>
"""


def _write_matrix_csv(path, matrix, labels):
    header = ",".join(["roi"] + [str(int(lbl)) for lbl in labels])
    lines = [header]
    for i, lbl in enumerate(labels):
        row = ",".join([str(int(lbl))] + [f"{float(v):.6f}" for v in matrix[i]])
        lines.append(row)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_timeseries_tsv(path, timeseries, labels):
    header = "\t".join(["frame"] + [f"roi_{int(lbl)}" for lbl in labels])
    lines = [header]
    for t in range(timeseries.shape[1]):
        row = "\t".join([str(t)] + [f"{float(timeseries[r, t]):.6f}" for r in range(timeseries.shape[0])])
        lines.append(row)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def brain_mask_from_tpm(tpm_path, target_shape, target_affine, *, threshold=0.2):
    """Build a 3D MNI brain mask (GM + WM + CSF > threshold) resampled to the target BOLD grid."""
    from ..qc.report import _resample_trilinear_3d

    tpm_img = load_nifti(tpm_path)
    tpm = tpm_img.frames(dtype=np.float64)
    if tpm.ndim != 4 or tpm.shape[3] < 3:
        raise ValueError(f"Expected 4D SPM TPM with >=3 tissue classes, got shape {tpm.shape}")
    brain_prob = tpm[..., 0] + tpm[..., 1] + tpm[..., 2]
    resampled = _resample_trilinear_3d(brain_prob, tpm_img.affine, target_shape, target_affine)
    return resampled > float(threshold)


def run_fc(bold_path, output_dir, *, atlas_path=None, inverse_deformation_path=None,
           seed_mm=None, radius_mm=6.0, seed_mask_path=None, mask_path=None, tpm_path=None):
    """Run ROI-to-ROI and/or seed-to-voxel functional connectivity and save outputs.

    When ``bold_path`` is already in MNI space (e.g. ``swrbold.nii`` / ``wrbold.nii``), omit
    ``inverse_deformation_path`` and the MNI atlas is aligned by nearest-neighbor grid resampling.
    When ``bold_path`` is in native subject space (e.g. ``rbold.nii``), pass SPM's ``iy_t1.nii``
    via ``inverse_deformation_path`` to nonlinearly warp the MNI atlas into native BOLD space.
    Pass ``mask_path`` (or ``tpm_path`` in MNI space) to restrict seed-to-voxel maps strictly
    inside the brain and avoid spurious background correlations.
    """
    if atlas_path is None and seed_mm is None and seed_mask_path is None:
        raise ValueError("Provide at least one of atlas_path, seed_mm, or seed_mask_path.")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    bold_img = load_nifti(bold_path)
    bold_data = bold_img.frames(dtype=np.float64)
    mask = None
    if mask_path is not None:
        mask = load_nifti(mask_path).frame() > 0
    elif tpm_path is not None:
        mask = brain_mask_from_tpm(tpm_path, bold_data.shape[:3], bold_img.affine)

    summary = {"bold": str(bold_path), "shape": list(bold_data.shape)}

    if atlas_path is not None:
        atlas_img = load_nifti(atlas_path)
        if inverse_deformation_path is not None:
            def_field, def_affine = load_deformation(inverse_deformation_path)
            atlas_resampled = warp_atlas_with_deformation(
                atlas_img.frame(dtype=np.float64), atlas_img.affine,
                def_field, def_affine, bold_data.shape[:3], bold_img.affine,
            )
            save_nifti(out / "warped_atlas.nii", atlas_resampled, affine=bold_img.affine,
                       like=bold_img, dtype=np.int16, space_code=1)
            summary["inverse_deformation"] = str(inverse_deformation_path)
        else:
            atlas_resampled = resample_atlas_nearest(
                atlas_img.frame(dtype=np.float64), atlas_img.affine, bold_data.shape[:3], bold_img.affine
            )
        res = roi_connectivity(bold_data, atlas_resampled, mask=mask)
        _write_timeseries_tsv(out / "roi_timeseries.tsv", res["timeseries"], res["labels"])
        _write_matrix_csv(out / "fc_r.csv", res["r"], res["labels"])
        _write_matrix_csv(out / "fc_z.csv", res["z"], res["labels"])
        html = render_fc_html(res["r"], res["labels"], title=f"Functional Connectivity — {Path(bold_path).stem}")
        (out / "fc_report.html").write_text(html, encoding="utf-8")
        summary["roi_count"] = int(res["labels"].size)

    if seed_mm is not None or seed_mask_path is not None:
        if seed_mask_path is not None:
            seed_mask = load_nifti(seed_mask_path).frame() > 0
            summary["seed_mask"] = str(seed_mask_path)
        else:
            seed_mask = sphere_mask(bold_data.shape[:3], bold_img.affine, seed_mm, radius_mm=radius_mm)
            summary["seed_mm"] = [float(c) for c in seed_mm]
            summary["radius_mm"] = float(radius_mm)
        sres = seed_to_voxel(bold_data, seed_mask, mask=mask)
        save_nifti(out / "seed_fc_r.nii", sres["r"], affine=bold_img.affine, like=bold_img,
                   dtype=np.float32, space_code=2)
        save_nifti(out / "seed_fc_z.nii", sres["z"], affine=bold_img.affine, like=bold_img,
                   dtype=np.float32, space_code=2)
        ts_lines = ["frame\tseed"] + [f"{i}\t{float(v):.6f}" for i, v in enumerate(sres["seed_timeseries"])]
        (out / "seed_timeseries.tsv").write_text("\n".join(ts_lines) + "\n", encoding="utf-8")
        summary["seed_voxels"] = int(np.count_nonzero(seed_mask))

    (out / "fc_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return out
