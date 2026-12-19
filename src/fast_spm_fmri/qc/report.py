"""Zero-dependency offline HTML/SVG motion QC report with registration overlay slices."""

import base64
from html import escape
import json
from pathlib import Path
import struct
import zlib

import numpy as np

from ..io import load_nifti, save_nifti
from .motion import (
    compute_dvars,
    compute_tsnr,
    framewise_displacement,
    load_motion_parameters,
    summarize_qc,
)


def write_motion_tsv(path, motion, fd, *, dvars=None, fd_threshold=0.5):
    """Write BIDS-compatible per-frame motion metrics TSV."""
    motion = np.asarray(motion, dtype=np.float64)
    fd = np.asarray(fd, dtype=np.float64)
    rot_deg = np.rad2deg(motion[:, 3:])
    cols = [
        "frame", "trans_x_mm", "trans_y_mm", "trans_z_mm",
        "rot_x_deg", "rot_y_deg", "rot_z_deg", "fd_mm", "scrub_flag",
    ]
    if dvars is not None:
        cols.append("dvars")
    lines = ["\t".join(cols)]
    for i in range(motion.shape[0]):
        row = [
            str(i),
            f"{motion[i, 0]:.6f}", f"{motion[i, 1]:.6f}", f"{motion[i, 2]:.6f}",
            f"{rot_deg[i, 0]:.6f}", f"{rot_deg[i, 1]:.6f}", f"{rot_deg[i, 2]:.6f}",
            f"{fd[i]:.6f}",
            "1" if fd[i] > fd_threshold else "0",
        ]
        if dvars is not None:
            row.append(f"{float(dvars[i]):.6f}")
        lines.append("\t".join(row))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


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


def _resample_trilinear_3d(vol, src_affine, target_shape, target_affine):
    """Pure-NumPy trilinear resampling of a 3D volume onto a target grid."""
    src = np.asarray(vol, dtype=np.float64)
    if src.shape == tuple(target_shape) and np.allclose(src_affine, target_affine, atol=1e-4):
        return src
    m = np.linalg.solve(np.asarray(src_affine, dtype=np.float64), np.asarray(target_affine, dtype=np.float64))
    nx, ny, nz = (int(target_shape[0]), int(target_shape[1]), int(target_shape[2]))
    gx = np.arange(nx, dtype=np.float64)[:, None, None]
    gy = np.arange(ny, dtype=np.float64)[None, :, None]
    gz = np.arange(nz, dtype=np.float64)[None, None, :]

    ux = m[0, 0] * gx + m[0, 1] * gy + m[0, 2] * gz + m[0, 3]
    uy = m[1, 0] * gx + m[1, 1] * gy + m[1, 2] * gz + m[1, 3]
    uz = m[2, 0] * gx + m[2, 1] * gy + m[2, 2] * gz + m[2, 3]

    sx, sy, sz = src.shape
    inside = (ux >= 0) & (ux <= sx - 1) & (uy >= 0) & (uy <= sy - 1) & (uz >= 0) & (uz <= sz - 1)
    out = np.zeros((nx, ny, nz), dtype=np.float64)
    if not np.any(inside):
        return out

    vx, vy, vz = ux[inside], uy[inside], uz[inside]
    i0, j0, k0 = np.floor(vx).astype(np.int64), np.floor(vy).astype(np.int64), np.floor(vz).astype(np.int64)
    i1, j1, k1 = np.minimum(i0 + 1, sx - 1), np.minimum(j0 + 1, sy - 1), np.minimum(k0 + 1, sz - 1)
    dx, dy, dz = vx - i0, vy - j0, vz - k0

    c00 = src[i0, j0, k0] * (1.0 - dx) + src[i1, j0, k0] * dx
    c10 = src[i0, j1, k0] * (1.0 - dx) + src[i1, j1, k0] * dx
    c01 = src[i0, j0, k1] * (1.0 - dx) + src[i1, j0, k1] * dx
    c11 = src[i0, j1, k1] * (1.0 - dx) + src[i1, j1, k1] * dx
    c0 = c00 * (1.0 - dy) + c10 * dy
    c1 = c01 * (1.0 - dy) + c11 * dy
    out[inside] = c0 * (1.0 - dz) + c1 * dz
    return out


def _edge_2d(mask_2d):
    """Extract 1-pixel morphological boundary from a 2D boolean mask."""
    m = np.asarray(mask_2d, dtype=bool)
    if m.shape[0] < 3 or m.shape[1] < 3:
        return m
    eroded = m.copy()
    eroded[1:-1, 1:-1] = (
        m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    )
    eroded[0, :] = False
    eroded[-1, :] = False
    eroded[:, 0] = False
    eroded[:, -1] = False
    return m & ~eroded


def _upsample_nearest_rgb(rgb, target_h):
    """Upsample an (H, W, 3) uint8 image to target height preserving aspect ratio."""
    h, w, _ = rgb.shape
    scale = max(1, int(round(target_h / max(h, 1))))
    return np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)


def render_ortho_overlay_b64(bg_vol, overlay_vol, *, threshold=0.3, edge_rgb=(34, 197, 94), target_h=180):
    """Render Sagittal / Coronal / Axial grayscale slices with contour overlay as base64 PNG."""
    bg = np.nan_to_num(np.asarray(bg_vol, dtype=np.float64), nan=0.0)
    ov = np.nan_to_num(np.asarray(overlay_vol, dtype=np.float64), nan=0.0)
    pos = bg[bg > 0]
    vmax = float(np.percentile(pos, 98.5)) if pos.size else 1.0
    vmax = max(vmax, 1e-6)

    # Center slices on the overlay's center of mass if available, else volume center.
    ov_mask = ov > threshold
    if np.any(ov_mask):
        coords = np.argwhere(ov_mask)
        cx, cy, cz = (int(round(c)) for c in coords.mean(axis=0))
    else:
        cx, cy, cz = bg.shape[0] // 2, bg.shape[1] // 2, bg.shape[2] // 2
    cx = min(max(cx, 0), bg.shape[0] - 1)
    cy = min(max(cy, 0), bg.shape[1] - 1)
    cz = min(max(cz, 0), bg.shape[2] - 1)

    raw_slices = [
        (np.rot90(bg[cx, :, :]), np.rot90(ov_mask[cx, :, :])),
        (np.rot90(bg[:, cy, :]), np.rot90(ov_mask[:, cy, :])),
        (np.rot90(bg[:, :, cz]), np.rot90(ov_mask[:, :, cz])),
    ]

    panels = []
    for sl_bg, sl_ov in raw_slices:
        gray = np.clip(sl_bg / vmax, 0.0, 1.0)
        rgb = np.stack([gray, gray, gray], axis=-1)
        rgb_u8 = (rgb * 255.0).astype(np.uint8)
        edges = _edge_2d(sl_ov)
        rgb_u8[edges] = np.array(edge_rgb, dtype=np.uint8)
        panels.append(_upsample_nearest_rgb(rgb_u8, target_h))

    max_h = max(p.shape[0] for p in panels)
    pad_w = 8
    padded = []
    for p in panels:
        dh = max_h - p.shape[0]
        top = dh // 2
        bot = dh - top
        if dh > 0:
            p = np.pad(p, ((top, bot), (0, 0), (0, 0)), mode="constant", constant_values=17)
        padded.append(p)
        padded.append(np.full((max_h, pad_w, 3), 17, dtype=np.uint8))
    canvas = np.concatenate(padded[:-1], axis=1)
    return base64.b64encode(_encode_png_rgb(canvas)).decode("ascii")


def _svg_panel(title, ylabel, series_list, *, width=860, height=190, thresholds=None, zero_line=False):
    """Render a clean vector SVG line chart with no external plotting dependency."""
    ml, mr, mt, mb = 64, 24, 30, 30
    pw, ph = width - ml - mr, height - mt - mb
    all_vals = np.concatenate([np.asarray(y, dtype=np.float64) for _, _, y in series_list])
    if thresholds:
        all_vals = np.concatenate([all_vals, np.array([v for v, _, _ in thresholds], dtype=np.float64)])
    ymin, ymax = float(np.min(all_vals)), float(np.max(all_vals))
    if zero_line:
        ymin, ymax = min(ymin, 0.0), max(ymax, 0.0)
    if ymax - ymin < 1e-6:
        ymin -= 0.5
        ymax += 0.5
    else:
        pad = 0.08 * (ymax - ymin)
        ymin -= pad
        ymax += pad
    n = len(series_list[0][2])
    denom_x = max(n - 1, 1)

    def sx(i):
        return ml + (i / denom_x) * pw

    def sy(v):
        return mt + (1.0 - (v - ymin) / (ymax - ymin)) * ph

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{escape(title)}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="6"/>',
        f'<text x="{ml}" y="20" font-size="13" font-weight="600" fill="#1f2937">{escape(title)}</text>',
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        val = ymin + frac * (ymax - ymin)
        yy = sy(val)
        parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{width - mr}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{ml - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{val:.2f}</text>')
    if zero_line and ymin < 0.0 < ymax:
        y0 = sy(0.0)
        parts.append(f'<line x1="{ml}" y1="{y0:.1f}" x2="{width - mr}" y2="{y0:.1f}" stroke="#9ca3af" stroke-width="1"/>')
    if thresholds:
        for val, color, label in thresholds:
            yt = sy(val)
            parts.append(
                f'<line x1="{ml}" y1="{yt:.1f}" x2="{width - mr}" y2="{yt:.1f}" '
                f'stroke="{color}" stroke-width="1.2" stroke-dasharray="5,4"/>'
            )
            parts.append(
                f'<text x="{width - mr - 4}" y="{yt - 4:.1f}" text-anchor="end" '
                f'font-size="10" fill="{color}">{escape(label)}</text>'
            )
    for label, color, y in series_list:
        pts = " ".join(f"{sx(i):.1f},{sy(float(v)):.1f}" for i, v in enumerate(y))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.5" points="{pts}"/>')
    lx = width - mr
    for label, color, _ in reversed(series_list):
        lx -= len(label) * 7 + 26
        parts.append(f'<line x1="{lx}" y1="16" x2="{lx + 14}" y2="16" stroke="{color}" stroke-width="2.2"/>')
        parts.append(f'<text x="{lx + 18}" y="20" font-size="11" fill="#374151">{escape(label)}</text>')
    step = max(1, n // 6)
    for idx in range(0, n, step):
        xx = sx(idx)
        parts.append(f'<text x="{xx:.1f}" y="{height - 8}" text-anchor="middle" font-size="10" fill="#6b7280">{idx}</text>')
    parts.append(
        f'<text x="14" y="{mt + ph / 2:.1f}" transform="rotate(-90 14 {mt + ph / 2:.1f})" '
        f'text-anchor="middle" font-size="11" fill="#4b5563">{escape(ylabel)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_qc_html(motion, fd, summary, *, dvars=None, overlays=None,
                   title="fMRI Head Motion & Signal QC Report"):
    """Render a standalone offline HTML report with motion curves and registration overlays."""
    motion = np.asarray(motion, dtype=np.float64)
    rot_deg = np.rad2deg(motion[:, 3:])
    svg_trans = _svg_panel(
        "Translation (SPM convention)", "mm",
        [("x", "#2563eb", motion[:, 0]), ("y", "#16a34a", motion[:, 1]), ("z", "#dc2626", motion[:, 2])],
        zero_line=True,
    )
    svg_rot = _svg_panel(
        "Rotation (SPM convention)", "degrees",
        [("pitch", "#2563eb", rot_deg[:, 0]), ("roll", "#16a34a", rot_deg[:, 1]), ("yaw", "#dc2626", rot_deg[:, 2])],
        zero_line=True,
    )
    thr = summary.get("fd_threshold_mm", 0.5)
    svg_fd = _svg_panel(
        "Framewise Displacement (Power FD, r = 50 mm)", "mm",
        [("FD", "#111827", fd)],
        thresholds=[(0.2, "#d97706", "0.2 mm"), (thr, "#dc2626", f"{thr:.2f} mm")],
    )
    panels = [svg_trans, svg_rot, svg_fd]
    if dvars is not None:
        panels.append(_svg_panel("DVARS (Frame-to-Frame Signal RMS)", "signal", [("DVARS", "#7c3aed", dvars)]))

    cards = [
        ("Frames", f"{summary['n_frames']}"),
        ("Max Translation", f"{summary['max_abs_translation_mm']:.3f} mm"),
        ("Max Rotation", f"{summary['max_abs_rotation_deg']:.3f}°"),
        ("Mean / Max FD", f"{summary['fd_mean_mm']:.3f} / {summary['fd_max_mm']:.3f} mm"),
        (f"Frames > {thr:.2f} mm", f"{summary['frames_over_threshold']} ({summary['fraction_over_threshold']*100:.1f}%)"),
    ]
    if "tsnr_median" in summary:
        cards.append(("Median tSNR", f"{summary['tsnr_median']:.1f}"))
    card_html = "\n".join(
        f'<div class="card"><div class="label">{escape(k)}</div><div class="val">{escape(v)}</div></div>'
        for k, v in cards
    )
    panels_html = "\n".join(f'<div class="panel">{p}</div>' for p in panels)

    overlay_blocks = []
    for ov in (overlays or ()):
        overlay_blocks.append(
            f'<div class="overlay-card">'
            f'<div class="ov-head"><strong>{escape(ov["title"])}</strong>'
            f'<span class="ov-sub">{escape(ov["subtitle"])}</span></div>'
            f'<img src="data:image/png;base64,{ov["png_b64"]}" alt="{escape(ov["title"])}"/>'
            f'<div class="ov-axes"><span>Sagittal</span><span>Coronal</span><span>Axial</span></div>'
            f'</div>'
        )
    overlays_html = "\n".join(overlay_blocks)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #f3f4f6; color: #111827; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 920px; margin: 0 auto; }}
  h1 {{ font-size: 20px; margin: 0 0 16px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .card {{ background: #fff; border-radius: 8px; padding: 12px 14px; box-shadow: 0 1px 2px rgba(0,0,0,.06); }}
  .card .label {{ font-size: 11px; color: #6b7280; text-transform: uppercase; letter-spacing: .04em; }}
  .card .val {{ font-size: 17px; font-weight: 600; margin-top: 4px; }}
  .panel {{ margin-bottom: 14px; box-shadow: 0 1px 2px rgba(0,0,0,.06); border-radius: 6px; overflow: hidden; }}
  .overlay-card {{ background: #111827; color: #f9fafb; border-radius: 8px; padding: 14px 16px; margin-bottom: 14px;
                   box-shadow: 0 1px 3px rgba(0,0,0,.15); }}
  .ov-head {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 10px; gap: 12px; }}
  .ov-sub {{ font-size: 12px; color: #9ca3af; }}
  .overlay-card img {{ width: 100%; height: auto; display: block; border-radius: 4px; image-rendering: pixelated; }}
  .ov-axes {{ display: grid; grid-template-columns: repeat(3, 1fr); text-align: center; font-size: 11px;
              color: #9ca3af; margin-top: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{escape(title)}</h1>
  <div class="cards">{card_html}</div>
  {overlays_html}
  {panels_html}
</div>
</body>
</html>
"""


def _build_registration_overlays(run_dir, *, anat_dir=None, tpm_path=None):
    """Automatically build EPI-to-T1 and BOLD-to-MNI ortho contour overlays when files exist."""
    overlays = []
    anat_root = Path(anat_dir) if anat_dir is not None else run_dir

    # 1. EPI-to-T1 Coregistration overlay (meanbold + c1t1 GM contour or t1 contour)
    mean_path = run_dir / "meanbold.nii"
    c1_path = anat_root / "c1t1.nii"
    t1_path = anat_root / "t1.nii"
    if mean_path.is_file() and (c1_path.is_file() or t1_path.is_file()):
        mean_img = load_nifti(mean_path)
        mean_vol = mean_img.frame(dtype=np.float64)
        if c1_path.is_file():
            ref_img = load_nifti(c1_path)
            ref_res = _resample_trilinear_3d(ref_img.frame(dtype=np.float64), ref_img.affine,
                                             mean_vol.shape, mean_img.affine)
            thr = 0.35
            sub = "Grayscale: meanbold.nii | Green contour: c1t1.nii GM (p > 0.35)"
        else:
            ref_img = load_nifti(t1_path)
            ref_res = _resample_trilinear_3d(ref_img.frame(dtype=np.float64), ref_img.affine,
                                             mean_vol.shape, mean_img.affine)
            pos = ref_res[ref_res > 0]
            thr = float(np.percentile(pos, 50.0)) if pos.size else 1.0
            sub = "Grayscale: meanbold.nii | Green contour: coregistered t1.nii"
        overlays.append({
            "title": "EPI-to-T1 Coregistration Check (Native Space)",
            "subtitle": sub,
            "png_b64": render_ortho_overlay_b64(mean_vol, ref_res, threshold=thr, edge_rgb=(34, 197, 94)),
        })

    # 2. BOLD-to-MNI Normalisation overlay (mean wrbold/swrbold + MNI TPM GM contour)
    mni_bold_path = None
    for cand in ("wrbold.nii", "swrbold.nii"):
        if (run_dir / cand).is_file():
            mni_bold_path = run_dir / cand
            break
    resolved_tpm = Path(tpm_path) if tpm_path is not None else None
    if resolved_tpm is None:
        for cand in (run_dir / "TPM.nii", anat_root / "TPM.nii"):
            if cand.is_file():
                resolved_tpm = cand
                break
    if mni_bold_path is not None and resolved_tpm is not None and resolved_tpm.is_file():
        mni_img = load_nifti(mni_bold_path)
        mni_mean = np.mean(mni_img.frames(dtype=np.float32), axis=3)
        tpm_img = load_nifti(resolved_tpm)
        gm_prior = tpm_img.frame(0, dtype=np.float64) if len(tpm_img.shape) == 4 else tpm_img.frame(dtype=np.float64)
        gm_res = _resample_trilinear_3d(gm_prior, tpm_img.affine, mni_mean.shape, mni_img.affine)
        overlays.append({
            "title": "BOLD-to-MNI Normalisation Check (MNI Space)",
            "subtitle": f"Grayscale: mean {mni_bold_path.name} | Red contour: MNI TPM GM prior (p > 0.35)",
            "png_b64": render_ortho_overlay_b64(mni_mean, gm_res, threshold=0.35, edge_rgb=(239, 68, 68)),
        })

    return overlays


def run_qc(run_dir, *, output_dir=None, motion_path=None, bold_path=None, mask_path=None,
           anat_dir=None, tpm_path=None, radius_mm=50.0, fd_threshold=0.5):
    """Run motion & signal QC on a preprocessed directory and write TSV, JSON, tSNR and HTML report."""
    run_dir = Path(run_dir)
    out = Path(output_dir) if output_dir is not None else run_dir / "qc"
    out.mkdir(parents=True, exist_ok=True)

    rp_file = Path(motion_path) if motion_path is not None else run_dir / "rp_bold.txt"
    motion = load_motion_parameters(rp_file)
    fd = framewise_displacement(motion, radius_mm=radius_mm)

    if bold_path is None:
        for candidate in ("rbold.nii", "swrbold.nii", "wrbold.nii"):
            if (run_dir / candidate).is_file():
                bold_path = run_dir / candidate
                break

    dvars = None
    tsnr = None
    mask = None
    if bold_path is not None:
        bold_img = load_nifti(bold_path)
        bold_data = bold_img.frames(dtype=np.float64)
        if mask_path is None and (run_dir / "mask_bold.nii").is_file():
            mask_img = load_nifti(run_dir / "mask_bold.nii")
            if mask_img.shape[:3] == bold_img.shape[:3]:
                mask = mask_img.frame() > 0
        elif mask_path is not None:
            mask = load_nifti(mask_path).frame() > 0
        dvars = compute_dvars(bold_data, mask=mask)
        tsnr = compute_tsnr(bold_data, mask=mask)
        save_nifti(out / "tsnr.nii", tsnr, affine=bold_img.affine, like=bold_img,
                   dtype=np.float32, space_code=2)

    overlays = _build_registration_overlays(run_dir, anat_dir=anat_dir, tpm_path=tpm_path)
    summary = summarize_qc(motion, fd, dvars=dvars, tsnr=tsnr, mask=mask, fd_threshold=fd_threshold)
    summary["overlays"] = [ov["title"] for ov in overlays]
    write_motion_tsv(out / "motion_metrics.tsv", motion, fd, dvars=dvars, fd_threshold=fd_threshold)
    (out / "qc_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    html = render_qc_html(motion, fd, summary, dvars=dvars, overlays=overlays,
                          title=f"fMRI QC Report — {run_dir.name}")
    (out / "qc_report.html").write_text(html, encoding="utf-8")
    return out
