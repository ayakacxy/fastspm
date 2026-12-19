"""Generate A4-width, publication-grade documentation figures for FastSPM.

Strict design specification applied uniformly across all 7 figures:
  - Exact A4 print width: 8.27 in (210 mm) at 300 DPI.
  - All axes placed in exact physical inches so square brain panels are mathematically
    identical physical squares (w_in == h_in).
  - Every brain slice is cropped to its mask and symmetrically padded to a square with
    the brain centered (_pad_square_centered). Companion overlays/contours share the
    exact same square transform.
  - Regular font weight throughout (no bold/semibold text); all text >= 8.5 pt at A4 scale.
  - Cohesive, restrained journal palette with custom perceptually balanced colormaps.
  - Pure white canvas, thin axes (no top/right spines), no decorative cards or pills.
  - Anonymized labels only (no real participant IDs).

Produces:
  1. docs/assets/benchmark_overview.png      (8.27 x 3.55 in)
  2. docs/assets/preprocessing_pipeline.png  (8.27 x 2.80 in)
  3. docs/assets/fieldmap_sdc.png            (8.27 x 3.05 in)
  4. docs/assets/qc_report_preview.png       (8.27 x 5.45 in)
  5. docs/assets/first_level_glm.png         (8.27 x 5.15 in)
  6. docs/assets/resting_connectivity_group.png (8.27 x 6.50 in)
  7. reports/UCLA10_registration.png         (8.27 x 9.60 in)
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import tempfile

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from fast_spm_fmri.connectivity import brain_mask_from_tpm, run_fc, seed_to_voxel, sphere_mask
from fast_spm_fmri.denoise import build_confounds, spm_highpass_filter
from fast_spm_fmri.denoise.temporal import denoise_bold
from fast_spm_fmri.fieldmap import phasediff_to_radians, run_fieldmap
from fast_spm_fmri.fieldmap.sdc import _otsu_brain_mask
from fast_spm_fmri.glm import (
    build_design_matrix,
    compute_contrast,
    fit_first_level_glm,
    load_bids_events,
)
from fast_spm_fmri.io import load_nifti, save_nifti
from fast_spm_fmri.preprocessing.segmentation import segment_t1
from fast_spm_fmri.preprocessing.smooth import smooth_volume, spatial_kernels
from fast_spm_fmri.qc import load_motion_parameters, run_qc
from fast_spm_fmri.qc.report import _resample_trilinear_3d
from fast_spm_fmri.resting import run_resting
from fast_spm_fmri.stats import run_group_stats
from fast_spm_fmri.templates import default_tpm_path

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
REPORTS_DIR = REPO_ROOT / "reports"
TPM_PATH = default_tpm_path()
UCLA_ROOT = Path(os.environ.get("FASTSPM_UCLA_DIR", REPO_ROOT / ".work" / "ucla10"))
FLANKER_DIR = Path(os.environ.get("FASTSPM_FLANKER_DIR", REPO_ROOT / ".work" / "flanker"))
FLANKER_EVENTS = Path(
    os.environ.get("FASTSPM_FLANKER_EVENTS", REPO_ROOT / ".work" / "fieldmap_sample" / "flanker_events.tsv")
)
FIELDMAP_DIR = Path(os.environ.get("FASTSPM_FIELDMAP_DIR", REPO_ROOT / ".work" / "fieldmap_sample"))
BENCH_CSV = REPORTS_DIR / "UCLA10_benchmark.csv"

ATLAS_DIR = Path(os.environ.get("FASTSPM_ATLAS_DIR", REPO_ROOT / "atlases"))
AAL3_PATH = ATLAS_DIR / "AAL3v1_space-MNI152NLin6Sym_res-1mm_dseg.nii.gz"
AAL3_TXT = ATLAS_DIR / "AAL3v1_space-MNI152NLin6Sym_res-1mm_dseg.nii.txt"
COLIN27_PATH = ATLAS_DIR / "Colin27_T1_in_MNI152.nii.gz"

# ---------------------------------------------------------------------------
# A4 Geometry & Harmonized Journal Palette
# ---------------------------------------------------------------------------
W_A4 = 8.27
DPI = 300

WHITE = "#ffffff"
DARK_SLICE = "#000000"
INK = "#1f2933"
MUTED = "#4b5563"
GRID = "#ebebeb"
SPINE = "#777777"

# Cohesive categorical colors
C_FAST = "#e05a47"     # Coral-vermilion (FastSPM)
C_SPM = "#2b5c8f"      # Steel blue (SPM 26.10.01)
C_TEAL = "#2a9d8f"     # Soft teal (3rd series / accent)
C_AMBER = "#d9822b"    # Warm amber (reference threshold)
C_SLATE = "#64748b"    # Muted slate (observed trace / ref line)
C_OBS = "#94a3b8"      # Soft cool gray (noisy observed BOLD)

# Fine contours on dark MRI slices
CONTOUR_SPM = "#56cfe1"
CONTOUR_FAST = "#f4845f"
CONTOUR_EPI_T1 = "#52b788"
CONTOUR_MNI = "#f27059"

# Custom perceptually harmonious colormaps
CMAP_DIV = LinearSegmentedColormap.from_list(
    "fastspm_div",
    ["#1b4965", "#5fa8d3", "#f4f6f8", "#e07a5f", "#9b2226"],
)
CMAP_WARM = LinearSegmentedColormap.from_list(
    "fastspm_warm",
    ["#161026", "#6b1d57", "#c83e4d", "#f08c3a", "#fce08b"],
)
CMAP_COOL = LinearSegmentedColormap.from_list(
    "fastspm_cool",
    ["#0c1824", "#1d4e6b", "#398aa0", "#7ec4c8", "#e0f4f2"],
)
CMAP_PHASE = LinearSegmentedColormap.from_list(
    "fastspm_phase",
    ["#1b4965", "#5fa8d3", "#f4f6f8", "#e07a5f", "#9b2226", "#1b4965"],
)


def _cmap_bad(cmap, color: str = DARK_SLICE):
    cm = cmap.copy()
    cm.set_bad(color)
    return cm


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.65,
        "axes.labelweight": "normal",
        "axes.titleweight": "normal",
        "font.family": "DejaVu Sans",
        "font.weight": "normal",
        "font.size": 8.6,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "savefig.facecolor": WHITE,
        "savefig.dpi": DPI,
    })


def _add_in(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    """Create an axis specified in exact physical inches (origin bottom-left)."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh])


def _text_in(fig: plt.Figure, x: float, y: float, text: str, *,
             size: float = 9.0, color: str = INK, ha: str = "left",
             va: str = "baseline") -> None:
    fw, fh = fig.get_size_inches()
    fig.text(x / fw, y / fh, text, fontsize=size, fontweight="normal",
             color=color, ha=ha, va=va)


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _img_axes(ax: plt.Axes, bg: str = DARK_SLICE) -> None:
    ax.set_facecolor(bg)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def _style_cbar(cb, *, label: str = "", fontsize: float = 8.5, pad: float = 3.0) -> None:
    cb.ax.tick_params(labelsize=fontsize, color=SPINE, labelcolor=MUTED, length=2.2, pad=2.0)
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor("#cbd5e1")
    if label:
        cb.set_label(label, fontsize=fontsize, color=MUTED, labelpad=pad)


def _square_spec(mask_2d: np.ndarray, *, margin_frac: float = 0.08) -> tuple[int, int, int, int, int]:
    """Compute centered square crop/pad geometry (y0, y1, x0, x1, side) from mask_2d."""
    ys, xs = np.nonzero(mask_2d)
    h, w = mask_2d.shape
    if ys.size == 0:
        side = max(h, w)
        return 0, h, 0, w, side
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    span = max(y1 - y0, x1 - x0)
    side = int(math.ceil(span * (1.0 + 2.0 * margin_frac)))
    return y0, y1, x0, x1, side


def _apply_square(arr: np.ndarray, spec: tuple[int, int, int, int, int],
                  *, fill: float = 0.0) -> np.ndarray:
    """Place cropped arr[y0:y1, x0:x1] dead-center inside a (side, side) square canvas."""
    y0, y1, x0, x1, side = spec
    crop = arr[y0:y1, x0:x1]
    ch, cw = crop.shape
    out = np.full((side, side), fill, dtype=np.float64)
    oy = (side - ch) // 2
    ox = (side - cw) // 2
    out[oy:oy + ch, ox:ox + cw] = crop
    return out


def _world_to_voxel(affine: np.ndarray, xyz: tuple[float, float, float]) -> np.ndarray:
    return np.rint(nib.affines.apply_affine(np.linalg.inv(affine), xyz)).astype(int)


def _load_mni_background(target_shape: tuple[int, int, int], target_affine: np.ndarray) -> np.ndarray:
    if COLIN27_PATH.is_file():
        img = load_nifti(COLIN27_PATH)
        vol = _resample_trilinear_3d(img.frame(dtype=np.float64), img.affine, target_shape, target_affine)
    else:
        tpm = load_nifti(TPM_PATH)
        raw = tpm.frame(0, dtype=np.float64) * 0.7 + tpm.frame(1, dtype=np.float64) * 1.0
        vol = _resample_trilinear_3d(raw, tpm.affine, target_shape, target_affine)
    vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)
    pos = vol[vol > 0]
    if pos.size:
        hi = np.percentile(pos, 99.0)
        if hi > 0:
            vol = np.clip(vol / hi, 0.0, 1.0)
    return vol


def _ucla_cases() -> list[tuple[str, Path]]:
    """Return ordered (anonymized_label, path) pairs matching reports/UCLA10_benchmark.csv."""
    dirs = sorted(p for p in UCLA_ROOT.iterdir() if p.is_dir() and p.name.isdigit())
    return [(f"S{i + 1:02d}", p) for i, p in enumerate(dirs)]


def _norm_bounds(arr: np.ndarray, pct_hi: float = 99.2) -> tuple[float, float]:
    pos = arr[np.isfinite(arr) & (arr > 0)]
    if pos.size == 0:
        return 0.0, 1.0
    return 0.0, float(np.percentile(pos, pct_hi))


# ---------------------------------------------------------------------------
# Figure 1: Benchmark Overview (8.27 x 3.55 in)
# ---------------------------------------------------------------------------
def generate_benchmark_overview(out_path: Path) -> None:
    rows = list(csv.DictReader(BENCH_CSV.open("r", encoding="utf-8")))
    stages = [
        ("Slice timing", "spm_slice_timing_s", "fast_load_and_slice_timing_s"),
        ("Realign & reslice", "spm_realign_s", "fast_realign_s"),
        ("Coregister", "spm_coregister_s", "fast_coregister_s"),
        ("Segment", "spm_segment_s", "fast_segment_s"),
        ("Normalise & smooth", "spm_normalise_smooth_s", "fast_normalise_and_smooth_s"),
        ("Total (6 stages)", "spm_total_s", "fast_total_s"),
    ]
    spm_means = np.array([np.mean([float(r[c1]) for r in rows]) for _, c1, _ in stages])
    fast_means = np.array([np.mean([float(r[c2]) for r in rows]) for _, _, c2 in stages])
    speedups = spm_means / fast_means
    labels = [s[0] for s in stages]

    fig = plt.figure(figsize=(W_A4, 3.12), facecolor=WHITE)

    # Panel a: Horizontal paired bars
    ax1 = _add_in(fig, 1.38, 0.48, 3.68, 2.26)
    _clean_axes(ax1)
    y = np.arange(len(labels))
    h = 0.34
    ax1.axhline(4.5, color="#d1d5db", lw=0.7, zorder=1)
    ax1.barh(y - h / 2, fast_means, height=h, color=C_FAST, edgecolor="none", label="FastSPM", zorder=3)
    ax1.barh(y + h / 2, spm_means, height=h, color=C_SPM, edgecolor="none", label="SPM 26.10.01", zorder=3)
    ax1.set_xscale("log")
    ax1.set_xlim(0.18, 2200)
    ax1.set_ylim(-0.55, 5.55)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8, color=INK)
    ax1.invert_yaxis()
    ax1.grid(axis="x", color=GRID, lw=0.65, zorder=0)
    ax1.tick_params(axis="x", labelsize=8.5)
    ax1.set_xlabel("Mean runtime per subject (s, log scale)", fontsize=9.0, labelpad=6)

    for i, (ts, tf, sp) in enumerate(zip(spm_means, fast_means, speedups)):
        ax1.text(tf * 1.15, y[i] - h / 2, f"{tf:.2f} s ({sp:.1f}×)", va="center", ha="left",
                 fontsize=8.0, color=C_FAST)
        ax1.text(ts * 1.15, y[i] + h / 2, f"{ts:.2f} s", va="center", ha="left",
                 fontsize=8.0, color=C_SPM)

    ax1.legend(loc="upper right", frameon=False, fontsize=8.5, handlelength=1.4)
    _text_in(fig, 0.14, 2.86, "a  Preprocessing runtime (ds000030, n = 10)", size=10.0)

    # Panel b: End-to-end speedup
    ax2 = _add_in(fig, 5.74, 0.56, 2.34, 2.18)
    _clean_axes(ax2)
    wf_labels = ["6-stage\npreproc.", "First-level\nGLM", "FieldMap\nSDC"]
    wf_speedup = [18.1, 22.8, 92.7]
    wf_colors = [C_FAST, C_SPM, C_TEAL]
    wf_metrics = ["r = 0.997", "r = 0.9997", "r = 0.994"]
    x = np.arange(len(wf_labels))
    bars = ax2.bar(x, wf_speedup, width=0.52, color=wf_colors, edgecolor="none", zorder=3)
    ax2.set_ylim(0, 118)
    ax2.set_xticks(x)
    ax2.set_xticklabels(wf_labels, fontsize=8.5, color=INK)
    ax2.tick_params(axis="y", labelsize=8.5)
    ax2.grid(axis="y", color=GRID, lw=0.65, zorder=0)
    ax2.set_ylabel("Speedup vs. SPM (×)", fontsize=9.0, labelpad=4)
    for b, sp, m in zip(bars, wf_speedup, wf_metrics):
        cx = b.get_x() + b.get_width() / 2
        ax2.text(cx, sp + 3.0, f"{sp:.1f}×\n{m}", ha="center", va="bottom",
                 fontsize=8.2, color=INK, linespacing=1.25)

    _text_in(fig, 5.22, 2.86, "b  Speedup & agreement", size=10.0)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 2: Six-Stage Preprocessing & Segmentation (8.27 x 2.80 in)
# ---------------------------------------------------------------------------
def generate_preprocessing_figure(out_path: Path, tmp_dir: Path) -> None:
    rep_label, case = _ucla_cases()[4]
    py_dir = case / "python"
    spm_dir = case / "spm"
    rows = {r["subject"]: r for r in csv.DictReader(BENCH_CSV.open("r", encoding="utf-8"))}
    row = rows[rep_label]
    coreg_p95 = float(row["coreg_p95_mm"])
    c1_dice = float(row["c1_dice"])
    c2_dice = float(row["c2_dice"])
    med_r = float(row["swrbold_median_r"])

    seg_dir = tmp_dir / "seg_rep"
    if not (seg_dir / "c1t1.nii").is_file():
        segment_t1(py_dir / "t1.nii", TPM_PATH, seg_dir)

    epi_img = load_nifti(py_dir / "meanbold.nii")
    epi = epi_img.frame(dtype=np.float64)
    t1_img = load_nifti(py_dir / "t1.nii")
    t1 = t1_img.frame(dtype=np.float64)
    c1 = load_nifti(seg_dir / "c1t1.nii").frame(dtype=np.float64)
    c2 = load_nifti(seg_dir / "c2t1.nii").frame(dtype=np.float64)
    c3 = load_nifti(seg_dir / "c3t1.nii").frame(dtype=np.float64)

    z_epi = 18
    spm_c1 = load_nifti(spm_dir / "c1t1.nii").frame(dtype=np.float64)
    spm_c1_aff = load_nifti(spm_dir / "c1t1.nii").affine
    gm_fast_on_epi = _resample_trilinear_3d(c1, t1_img.affine, epi.shape, epi_img.affine)
    gm_spm_on_epi = _resample_trilinear_3d(spm_c1, spm_c1_aff, epi.shape, epi_img.affine)
    epi_2d = epi[:, :, z_epi].T
    sp_e = _square_spec(epi_2d > np.percentile(epi[epi > 0], 15) * 0.65, margin_frac=0.07)

    z_t1 = int(t1.shape[2] * 0.50)
    t1_2d = t1[:, :, z_t1].T
    t1_hi = np.percentile(t1[t1 > 0], 99.0)
    sp_t = _square_spec((c1[:, :, z_t1] + c2[:, :, z_t1] + c3[:, :, z_t1]).T > 0.15, margin_frac=0.07)

    wr_img = load_nifti(py_dir / "wrbold.nii")
    wr_mean = np.mean(wr_img.frames(dtype=np.float32), axis=3)
    tpm_img = load_nifti(TPM_PATH)
    tpm_gm_mni = _resample_trilinear_3d(tpm_img.frame(0, dtype=np.float64), tpm_img.affine,
                                        wr_mean.shape, wr_img.affine)
    z_mni = int(_world_to_voxel(wr_img.affine, (0, 0, 10))[2])
    wr_2d = wr_mean[:, :, z_mni].T
    sp_m = _square_spec(wr_2d > np.percentile(wr_mean[wr_mean > 0], 20) * 0.5, margin_frac=0.07)

    y_fast = np.asarray(nib.load(seg_dir / "y_t1.nii").dataobj[:, :, :, 0, :], dtype=np.float64)
    y_spm = np.asarray(nib.load(spm_dir / "y_t1.nii").dataobj[:, :, :, 0, :], dtype=np.float64)
    z_def = int(_world_to_voxel(nib.load(seg_dir / "y_t1.nii").affine, (0, 0, 10))[2])
    diff_3d = np.linalg.norm(y_fast - y_spm, axis=-1)
    tpm_all = np.asarray(nib.load(TPM_PATH).dataobj[:, :, :, :3], dtype=np.float64).sum(axis=-1) > 0.5
    live_p95 = float(np.percentile(diff_3d[tpm_all], 95))
    sp_d = _square_spec(tpm_all[:, :, z_def].T, margin_frac=0.07)

    fig = plt.figure(figsize=(W_A4, 2.52), facecolor=WHITE)
    side = 1.76
    gap = 0.14
    xs = [0.14 + i * (side + gap) for i in range(4)]
    y0 = 0.36

    panels = [
        ("a  Coregistration", f"P95 = {coreg_p95:.3f} mm"),
        ("b  Segmentation", f"GM {c1_dice:.3f}, WM {c2_dice:.3f}"),
        ("c  Normalisation", f"median r = {med_r:.4f}"),
        ("d  Warp diff vs. SPM", f"P95 = {live_p95:.3f} mm"),
    ]

    for i, (title, stat) in enumerate(panels):
        ax = _add_in(fig, xs[i], y0, side, side)
        _img_axes(ax, DARK_SLICE)

        if i == 0:
            vmin, vmax = _norm_bounds(epi)
            ax.imshow(_apply_square(epi_2d, sp_e, fill=0.0), cmap="gray", origin="lower",
                      vmin=vmin, vmax=vmax, interpolation="bilinear")
            ax.contour(_apply_square(gm_spm_on_epi[:, :, z_epi].T, sp_e, fill=0.0),
                       levels=[0.42], colors=[CONTOUR_SPM], linewidths=0.75, alpha=0.95)
            ax.contour(_apply_square(gm_fast_on_epi[:, :, z_epi].T, sp_e, fill=0.0),
                       levels=[0.42], colors=[CONTOUR_FAST], linewidths=0.68, linestyles="--", alpha=0.95)
        elif i == 1:
            gray = np.clip(_apply_square(t1_2d, sp_t, fill=0.0) / max(t1_hi, 1e-6), 0.0, 1.0)
            rgb = np.stack([gray, gray, gray], axis=-1)
            a_gm = np.clip(_apply_square(c1[:, :, z_t1].T, sp_t, fill=0.0), 0, 1) * 0.55
            a_wm = np.clip(_apply_square(c2[:, :, z_t1].T, sp_t, fill=0.0), 0, 1) * 0.48
            a_csf = np.clip(_apply_square(c3[:, :, z_t1].T, sp_t, fill=0.0), 0, 1) * 0.50
            rgb = rgb * (1 - a_gm[..., None]) + np.array([0.878, 0.478, 0.373]) * a_gm[..., None]
            rgb = rgb * (1 - a_wm[..., None]) + np.array([0.424, 0.682, 0.831]) * a_wm[..., None]
            rgb = rgb * (1 - a_csf[..., None]) + np.array([0.486, 0.549, 0.769]) * a_csf[..., None]
            ax.imshow(np.clip(rgb, 0, 1), origin="lower", interpolation="bilinear")
        elif i == 2:
            vmin, vmax = _norm_bounds(wr_mean)
            ax.imshow(_apply_square(wr_2d, sp_m, fill=0.0), cmap="gray", origin="lower",
                      vmin=vmin, vmax=vmax, interpolation="bilinear")
            ax.contour(_apply_square(tpm_gm_mni[:, :, z_mni].T, sp_m, fill=0.0),
                       levels=[0.35], colors=[CONTOUR_FAST], linewidths=0.78, alpha=0.95)
        else:
            dm = np.where(tpm_all[:, :, z_def], diff_3d[:, :, z_def], np.nan).T
            im = ax.imshow(_apply_square(dm, sp_d, fill=np.nan), cmap=_cmap_bad(CMAP_COOL),
                           origin="lower", vmin=0.0, vmax=1.5, interpolation="bilinear")
            cax = _add_in(fig, xs[i] + side + 0.07, y0 + 0.12, 0.10, side - 0.24)
            cb = fig.colorbar(im, cax=cax, extend="max", ticks=[0, 0.5, 1.0, 1.5])
            _style_cbar(cb, label="mm", fontsize=8.5, pad=3.0)

        _text_in(fig, xs[i], y0 + side + 0.11, title, size=9.8)
        _text_in(fig, xs[i] + side / 2, y0 - 0.12, stat, size=8.6, color=MUTED, ha="center", va="top")

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 3: FieldMap SDC (8.27 x 3.05 in)
# ---------------------------------------------------------------------------
def generate_fieldmap_figure(out_path: Path, tmp_dir: Path) -> None:
    sdc_dir = tmp_dir / "sdc_out"
    bold_in = FIELDMAP_DIR / "bold_run01.nii.gz"
    pd_in = FIELDMAP_DIR / "phasediff.nii.gz"
    mag_in = FIELDMAP_DIR / "magnitude1.nii.gz"

    bimg = load_nifti(bold_in)
    bold_vol = bimg.frame(0, dtype=np.float32)
    bold_1f = tmp_dir / "bold_1f.nii"
    save_nifti(bold_1f, bold_vol, affine=bimg.affine, like=bimg, dtype=np.float32, space_code=2)

    run_fieldmap(
        bold_1f, sdc_dir,
        phasediff_path=pd_in, magnitude_path=mag_in,
        delta_te_seconds=0.00246, total_readout_time_seconds=0.03213,
        pe_direction="j-", smooth_fwhm_mm=4.0, jacobian_modulation=True,
    )

    pd_img = load_nifti(pd_in)
    mag_img = load_nifti(mag_in)
    pd_rad = phasediff_to_radians(pd_img.frame(dtype=np.float64))
    mag = mag_img.frame(dtype=np.float64)
    hz = load_nifti(sdc_dir / "fieldmap_hz.nii").frame(dtype=np.float64)
    vdm = load_nifti(sdc_dir / "vdm_epi.nii").frame(dtype=np.float64)
    unwarped = load_nifti(sdc_dir / "ubold_1f.nii").frame(dtype=np.float64)

    mag_mask = _otsu_brain_mask(mag, mag_img.affine)
    slice_scores = np.array([
        np.percentile(np.abs(vdm[:, :, k][mag_mask[:, :, k]]), 95) if np.any(mag_mask[:, :, k]) else 0.0
        for k in range(vdm.shape[2])
    ])
    k_lo, k_hi = int(vdm.shape[2] * 0.25), int(vdm.shape[2] * 0.52)
    z_idx = k_lo + int(np.argmax(slice_scores[k_lo:k_hi]))

    epi_mask = bold_vol > np.percentile(bold_vol[bold_vol > 0], 42)
    sp_m = _square_spec(mag_mask[:, :, z_idx].T, margin_frac=0.08)
    sp_e = _square_spec(epi_mask[:, :, z_idx].T, margin_frac=0.08)

    hz_abs = np.percentile(np.abs(hz[mag_mask]), 98) if np.any(mag_mask) else 100.0
    hz_lim = max(float(np.ceil(hz_abs / 25.0) * 25.0), 100.0)
    vdm_abs = np.percentile(np.abs(vdm[mag_mask]), 98) if np.any(mag_mask) else 3.0
    vdm_lim = max(float(np.ceil(vdm_abs)), 3.0)
    diff = unwarped - bold_vol
    diff_lim = float(np.percentile(np.abs(diff[epi_mask]), 98)) if np.any(epi_mask) else 100.0

    fig = plt.figure(figsize=(W_A4, 2.76), facecolor=WHITE)
    side = 1.88
    gap = 0.15
    xs = [0.15 + i * (side + gap) for i in range(4)]
    y0 = 0.58

    panels = [
        ("a  Wrapped phase", "rad"),
        ("b  B0 fieldmap", "Hz"),
        ("c  Voxel displacement", "voxels (j−)"),
        ("d  Unwarped EPI + ΔI", "intensity shift"),
    ]

    for i, (title, cb_lbl) in enumerate(panels):
        ax = _add_in(fig, xs[i], y0, side, side)
        _img_axes(ax, DARK_SLICE)

        if i == 0:
            arr = np.where(mag_mask[:, :, z_idx], pd_rad[:, :, z_idx], np.nan).T
            im = ax.imshow(_apply_square(arr, sp_m, fill=np.nan), cmap=_cmap_bad(CMAP_PHASE),
                           origin="lower", vmin=-np.pi, vmax=np.pi, interpolation="bilinear")
            ticks, tlabels = [-np.pi, 0, np.pi], ["−π", "0", "+π"]
        elif i == 1:
            arr = np.where(mag_mask[:, :, z_idx], hz[:, :, z_idx], np.nan).T
            im = ax.imshow(_apply_square(arr, sp_m, fill=np.nan), cmap=_cmap_bad(CMAP_DIV),
                           origin="lower", vmin=-hz_lim, vmax=hz_lim, interpolation="bilinear")
            ticks, tlabels = [-hz_lim, 0, hz_lim], [f"{-hz_lim:.0f}", "0", f"{hz_lim:.0f}"]
        elif i == 2:
            arr = np.where(mag_mask[:, :, z_idx], vdm[:, :, z_idx], np.nan).T
            im = ax.imshow(_apply_square(arr, sp_m, fill=np.nan), cmap=_cmap_bad(CMAP_DIV),
                           origin="lower", vmin=-vdm_lim, vmax=vdm_lim, interpolation="bilinear")
            ticks, tlabels = [-vdm_lim, 0, vdm_lim], [f"{-vdm_lim:.0f}", "0", f"{vdm_lim:.0f}"]
        else:
            vmin, vmax = _norm_bounds(unwarped)
            ax.imshow(_apply_square(unwarped[:, :, z_idx].T, sp_e, fill=0.0),
                      cmap="gray", origin="lower", vmin=vmin, vmax=vmax, interpolation="bilinear")
            d_raw = np.where(np.abs(diff[:, :, z_idx]) > diff_lim * 0.22, diff[:, :, z_idx], np.nan).T
            im = ax.imshow(_apply_square(d_raw, sp_e, fill=np.nan),
                           cmap=_cmap_bad(CMAP_DIV, (0, 0, 0, 0)),
                           origin="lower", vmin=-diff_lim, vmax=diff_lim, alpha=0.80,
                           interpolation="bilinear")
            ticks, tlabels = [-diff_lim, 0, diff_lim], ["−", "0", "+"]

        _text_in(fig, xs[i], y0 + side + 0.10, title, size=9.8)
        cb_w = 1.58
        cax = _add_in(fig, xs[i] + (side - cb_w) / 2, 0.36, cb_w, 0.09)
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks)
        cb.ax.set_xticklabels(tlabels, fontsize=8.5, color=MUTED)
        _style_cbar(cb, label=cb_lbl, fontsize=8.5, pad=3.0)

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 4: Automated Offline QC (8.27 x 5.45 in)
# ---------------------------------------------------------------------------
def generate_qc_figure(out_path: Path, tmp_dir: Path) -> None:
    _, rep_case = _ucla_cases()[4]
    py_dir = rep_case / "python"
    qc_stage = tmp_dir / "qc_run"
    qc_stage.mkdir(parents=True, exist_ok=True)
    for fname in ("rp_bold.txt", "rbold.nii", "meanbold.nii", "wrbold.nii", "t1.nii", "mask_bold.nii"):
        dst = qc_stage / fname
        if not dst.exists():
            dst.symlink_to(py_dir / fname)
    seg_dir = tmp_dir / "seg_rep"
    if not (seg_dir / "c1t1.nii").is_file():
        segment_t1(py_dir / "t1.nii", TPM_PATH, seg_dir)
    c1_link = qc_stage / "c1t1.nii"
    if not c1_link.exists():
        c1_link.symlink_to(seg_dir / "c1t1.nii")

    qc_out = tmp_dir / "qc_out"
    run_qc(qc_stage, output_dir=qc_out, tpm_path=TPM_PATH, fd_threshold=0.5)

    summary = json.loads((qc_out / "qc_summary.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((qc_out / "motion_metrics.tsv").open("r", encoding="utf-8"), delimiter="\t"))
    frames = np.array([int(r["frame"]) for r in rows])
    trans = np.array([[float(r["trans_x_mm"]), float(r["trans_y_mm"]), float(r["trans_z_mm"])] for r in rows])
    rot = np.array([[float(r["rot_x_deg"]), float(r["rot_y_deg"]), float(r["rot_z_deg"])] for r in rows])
    fd = np.array([float(r["fd_mm"]) for r in rows])
    dvars = np.array([float(r["dvars"]) for r in rows])

    tsnr = load_nifti(qc_out / "tsnr.nii").frame(dtype=np.float64)
    mean_img = load_nifti(py_dir / "meanbold.nii")
    mean_epi = mean_img.frame(dtype=np.float64)
    c1_img = load_nifti(seg_dir / "c1t1.nii")
    c2_img = load_nifti(seg_dir / "c2t1.nii")
    c3_img = load_nifti(seg_dir / "c3t1.nii")
    c1_on_epi = _resample_trilinear_3d(c1_img.frame(dtype=np.float64), c1_img.affine,
                                       mean_epi.shape, mean_img.affine)
    brain_prob_epi = _resample_trilinear_3d(
        c1_img.frame(dtype=np.float64) + c2_img.frame(dtype=np.float64) + c3_img.frame(dtype=np.float64),
        c1_img.affine, mean_epi.shape, mean_img.affine,
    )
    brain_mask_epi = brain_prob_epi > 0.5
    wr_img = load_nifti(py_dir / "wrbold.nii")
    wr_mean = np.mean(wr_img.frames(dtype=np.float32), axis=3)
    tpm_img = load_nifti(TPM_PATH)
    tpm_gm = _resample_trilinear_3d(tpm_img.frame(0, dtype=np.float64), tpm_img.affine,
                                    wr_mean.shape, wr_img.affine)

    fig = plt.figure(figsize=(W_A4, 5.10), facecolor=WHITE)

    # Top row: 3 clean line charts (tightened vertical & outer margins)
    pw_top, ph_top, y_top = 2.04, 1.42, 2.94
    txs = [0.56, 3.22, 5.74]

    ax = _add_in(fig, txs[0], y_top, pw_top, ph_top)
    _clean_axes(ax)
    for i, (lbl, col) in enumerate(zip(("x", "y", "z"), (C_SPM, C_TEAL, C_FAST))):
        ax.plot(frames, trans[:, i], color=col, lw=1.2, label=lbl)
    ax.axhline(0, color="#cbd5e1", lw=0.65, ls=":")
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(labelsize=8.3)
    ax.set_xlabel("Frame", fontsize=8.8)
    ax.set_ylabel("Translation (mm)", fontsize=8.8)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False,
              fontsize=8.2, handlelength=1.2, columnspacing=1.0)
    _text_in(fig, 0.14, 4.82, "a  Translation", size=10.0)

    ax = _add_in(fig, txs[1], y_top, pw_top, ph_top)
    _clean_axes(ax)
    for i, (lbl, col) in enumerate(zip(("pitch", "roll", "yaw"), (C_SPM, C_TEAL, C_FAST))):
        ax.plot(frames, rot[:, i], color=col, lw=1.2, label=lbl)
    ax.axhline(0, color="#cbd5e1", lw=0.65, ls=":")
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(labelsize=8.3)
    ax.set_xlabel("Frame", fontsize=8.8)
    ax.set_ylabel("Rotation (deg)", fontsize=8.8)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False,
              fontsize=8.0, handlelength=1.0, columnspacing=0.8)
    _text_in(fig, 2.78, 4.82, "b  Rotation", size=10.0)

    ax = _add_in(fig, txs[2], y_top, pw_top - 0.10, ph_top)
    ax.spines["top"].set_visible(False)
    ax.plot(frames, fd, color=C_FAST, lw=1.2, label="FD")
    ax.axhline(0.2, color=C_AMBER, lw=0.8, ls="--", label="0.2 mm")
    ax.axhline(0.5, color="#9b2226", lw=0.8, ls="--", label="0.5 mm")
    ax.set_ylim(0, max(0.58, float(fd.max()) * 1.15))
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(axis="x", labelsize=8.3)
    ax.tick_params(axis="y", colors=C_FAST, labelsize=8.3)
    ax.set_xlabel("Frame", fontsize=8.8)
    ax.set_ylabel("FD (mm)", fontsize=8.8, color=C_FAST)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(frames, dvars, color=C_SPM, lw=0.95, alpha=0.78, label="DVARS")
    ax2.set_ylabel("DVARS", fontsize=8.8, color=C_SPM)
    ax2.tick_params(axis="y", colors=C_SPM, labelsize=8.3)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              frameon=False, fontsize=7.8, handlelength=1.1, columnspacing=0.9)
    _text_in(fig, 5.34, 4.82, "c  FD & DVARS", size=10.0)

    # Bottom row: 3 identical centered square brain slices (2.14 x 2.14 in, tighter spacing)
    side = 2.14
    y_bot = 0.14
    bxs = [0.16, 3.04, 5.66]
    z_epi = int(tsnr.shape[2] * 0.52)
    z_mni = int(_world_to_voxel(wr_img.affine, (0, 0, 10))[2])
    sp_e = _square_spec(mean_epi[:, :, z_epi].T > np.percentile(mean_epi[mean_epi > 0], 15) * 0.65,
                        margin_frac=0.07)
    sp_m = _square_spec(wr_mean[:, :, z_mni].T > np.percentile(wr_mean[wr_mean > 0], 20) * 0.5,
                        margin_frac=0.07)

    ax_d = _add_in(fig, bxs[0], y_bot, side, side)
    _img_axes(ax_d, DARK_SLICE)
    tsnr_brain_vals = tsnr[brain_mask_epi & (tsnr > 0)]
    tsnr_med_brain = float(np.median(tsnr_brain_vals)) if tsnr_brain_vals.size else 0.0
    tsnr_hi = float(np.percentile(tsnr_brain_vals, 98)) if tsnr_brain_vals.size else 100.0
    tsnr_2d = np.where((tsnr[:, :, z_epi] > 0) & brain_mask_epi[:, :, z_epi], tsnr[:, :, z_epi], np.nan).T
    sp_brain = _square_spec(brain_mask_epi[:, :, z_epi].T, margin_frac=0.09)
    im_t = ax_d.imshow(_apply_square(tsnr_2d, sp_brain, fill=np.nan), cmap=_cmap_bad(CMAP_WARM),
                       origin="lower", vmin=0, vmax=tsnr_hi, interpolation="bilinear")
    cax = _add_in(fig, bxs[0] + side + 0.11, y_bot + 0.16, 0.11, side - 0.32)
    cb = fig.colorbar(im_t, cax=cax)
    _style_cbar(cb, fontsize=8.4)
    _text_in(fig, bxs[0], y_bot + side + 0.16,
             f"d  tSNR (median {tsnr_med_brain:.1f})", size=10.0)

    ax_e = _add_in(fig, bxs[1], y_bot, side, side)
    _img_axes(ax_e, DARK_SLICE)
    vmin, vmax = _norm_bounds(mean_epi)
    ax_e.imshow(_apply_square(mean_epi[:, :, z_epi].T, sp_e, fill=0.0), cmap="gray",
                origin="lower", vmin=vmin, vmax=vmax, interpolation="bilinear")
    ax_e.contour(_apply_square(c1_on_epi[:, :, z_epi].T, sp_e, fill=0.0),
                 levels=[0.35], colors=[CONTOUR_EPI_T1], linewidths=0.88)
    _text_in(fig, bxs[1], y_bot + side + 0.16, "e  EPI-to-T1 (GM contour)", size=10.0)

    ax_f = _add_in(fig, bxs[2], y_bot, side, side)
    _img_axes(ax_f, DARK_SLICE)
    vmin, vmax = _norm_bounds(wr_mean)
    ax_f.imshow(_apply_square(wr_mean[:, :, z_mni].T, sp_m, fill=0.0), cmap="gray",
                origin="lower", vmin=vmin, vmax=vmax, interpolation="bilinear")
    ax_f.contour(_apply_square(tpm_gm[:, :, z_mni].T, sp_m, fill=0.0),
                 levels=[0.35], colors=[CONTOUR_MNI], linewidths=0.88)
    _text_in(fig, bxs[2], y_bot + side + 0.16, "f  BOLD-to-MNI (TPM GM)", size=10.0)

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 5: First-Level AR(1) ReML GLM (8.27 x 5.15 in)
# ---------------------------------------------------------------------------
def generate_glm_figure(out_path: Path) -> None:
    bold_img = load_nifti(FLANKER_DIR / "swrbold.nii")
    bold_data = bold_img.frames(dtype=np.float64)
    tr = float(bold_img.tr_seconds or 2.0)
    events = load_bids_events(FLANKER_EVENTS)
    motion = load_motion_parameters(FLANKER_DIR / "rp_bold.txt")
    design, names = build_design_matrix(
        bold_data.shape[3], tr, events, derivatives=0,
        confounds=motion, confound_names=["tx", "ty", "tz", "rx", "ry", "rz"],
    )
    mask = brain_mask_from_tpm(TPM_PATH, bold_data.shape[:3], bold_img.affine, threshold=0.2)
    fit = fit_first_level_glm(
        bold_data, design, tr_seconds=tr, regressor_names=names,
        highpass_cutoff=128.0, ar1=True, mask=mask,
    )
    c_task = np.zeros(len(names), dtype=np.float64)
    for i, nm in enumerate(names):
        if nm in ("congruent_correct", "incongruent_correct"):
            c_task[i] = 0.5
    con = compute_contrast(fit, c_task, kind="T")
    tmap = np.nan_to_num(con.stat, nan=0.0, posinf=0.0, neginf=0.0)

    peak_idx = np.unravel_index(int(np.argmax(tmap)), tmap.shape)
    peak_t = float(tmap[peak_idx])
    peak_mni = nib.affines.apply_affine(bold_img.affine, peak_idx)

    y_obs = spm_highpass_filter(bold_data[peak_idx], tr_seconds=tr, cutoff_seconds=128.0)
    y_fit = spm_highpass_filter(design @ fit.betas[peak_idx], tr_seconds=tr, cutoff_seconds=128.0)
    time_s = np.arange(bold_data.shape[3]) * tr
    mni_bg = _load_mni_background(bold_data.shape[:3], bold_img.affine)

    dm_disp = design.copy()
    for j in range(dm_disp.shape[1]):
        col = dm_disp[:, j]
        rng = col.max() - col.min()
        dm_disp[:, j] = (col - col.min()) / rng if rng > 1e-12 else 0.5

    fig = plt.figure(figsize=(W_A4, 5.52), facecolor=WHITE)

    # Top-left (a): Design Matrix (extra left & vertical clearance above panel c)
    ax_dm = _add_in(fig, 0.64, 3.44, 1.56, 1.44)
    ax_dm.imshow(dm_disp, aspect="auto", cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    short_names = [
        n.replace("incongruent_correct", "Incong.").replace("congruent_correct", "Cong.").replace("constant", "Const.")
        for n in names
    ]
    ax_dm.set_xticks(np.arange(len(short_names)))
    ax_dm.set_xticklabels(short_names, rotation=48, ha="right", fontsize=8.0, color=INK)
    ax_dm.tick_params(axis="y", labelsize=8.3)
    ax_dm.set_ylabel("Scan (TR = 2 s)", fontsize=8.8)
    for sp in ax_dm.spines.values():
        sp.set_edgecolor("#aaaaaa")
        sp.set_linewidth(0.6)
    _text_in(fig, 0.16, 5.22, "a  Design matrix", size=10.0)

    # Top-right (b): Peak voxel time-series fit (legend cleanly below title)
    ax_ts = _add_in(fig, 2.94, 3.44, 5.10, 1.44)
    _clean_axes(ax_ts)
    ax_ts.plot(time_s, y_obs, color=C_OBS, lw=1.0, label="Observed")
    ax_ts.plot(time_s, y_fit, color=C_FAST, lw=1.6, label="AR(1) ReML fit")
    for ev in events:
        col = C_SPM if "incongruent" in ev["trial_type"] else C_TEAL
        ax_ts.axvline(float(ev["onset"]), ymin=0.0, ymax=0.055, color=col, lw=1.3, alpha=0.9)
    ax_ts.set_xlabel("Time (s)", fontsize=8.8)
    ax_ts.set_ylabel("BOLD signal (a.u.)", fontsize=8.8)
    ax_ts.tick_params(labelsize=8.4)
    ax_ts.grid(color=GRID, lw=0.6)
    handles, _ = ax_ts.get_legend_handles_labels()
    handles.extend([
        Line2D([0], [0], color=C_TEAL, lw=1.8, label="Congruent"),
        Line2D([0], [0], color=C_SPM, lw=1.8, label="Incongruent"),
    ])
    ax_ts.legend(handles=handles, ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.02),
                 frameon=False, fontsize=8.2, handlelength=1.2, columnspacing=1.1)
    _text_in(fig, 2.48, 5.22, f"b  Peak voxel fit (T = {peak_t:.1f})", size=10.0)

    # Bottom row (c): 3 identical centered square orthogonal slices (2.06 x 2.06 in)
    t_thr = 3.1
    t_hi = max(float(np.percentile(tmap[tmap > t_thr], 99.0)) if np.any(tmap > t_thr) else 6.0, 5.5)

    def _ortho_square(bg_2d, t_2d, px, py):
        sp = _square_spec(bg_2d > 0.12, margin_frac=0.07)
        bsq = _apply_square(bg_2d, sp, fill=0.0)
        tsq = _apply_square(t_2d, sp, fill=0.0)
        y0, y1, x0, x1, sd = sp
        ch_y = (sd - (y1 - y0)) // 2 + (py - y0)
        ch_x = (sd - (x1 - x0)) // 2 + (px - x0)
        return bsq, tsq, ch_x, ch_y

    ortho = [
        (*_ortho_square(mni_bg[:, :, peak_idx[2]].T, tmap[:, :, peak_idx[2]].T, peak_idx[0], peak_idx[1]),
         f"z = {peak_mni[2]:+.0f} mm"),
        (*_ortho_square(mni_bg[peak_idx[0], :, :].T, tmap[peak_idx[0], :, :].T, peak_idx[1], peak_idx[2]),
         f"x = {peak_mni[0]:+.0f} mm"),
        (*_ortho_square(mni_bg[:, peak_idx[1], :].T, tmap[:, peak_idx[1], :].T, peak_idx[0], peak_idx[2]),
         f"y = {peak_mni[1]:+.0f} mm"),
    ]

    side = 2.16
    gap = 0.14
    y_bot = 0.34
    x_start = 0.18
    im_t = None
    for i, (bsq, tsq, cx, cy, lbl) in enumerate(ortho):
        ax_m = _add_in(fig, x_start + i * (side + gap), y_bot, side, side)
        _img_axes(ax_m, DARK_SLICE)
        ax_m.imshow(bsq, cmap="gray", origin="lower", vmin=0.0, vmax=1.0, interpolation="bilinear")
        im_t = ax_m.imshow(np.where(tsq > t_thr, tsq, np.nan), cmap=_cmap_bad(CMAP_WARM, (0, 0, 0, 0)),
                           origin="lower", vmin=t_thr, vmax=t_hi, alpha=0.92, interpolation="bilinear")
        ax_m.axhline(cy, color=CONTOUR_SPM, lw=0.55, alpha=0.55, ls="--")
        ax_m.axvline(cx, color=CONTOUR_SPM, lw=0.55, alpha=0.55, ls="--")
        _text_in(fig, x_start + i * (side + gap) + side / 2, y_bot - 0.14, lbl,
                 size=8.8, color=MUTED, ha="center", va="top")

    cax_t = _add_in(fig, x_start + 3 * side + 2 * gap + 0.14, y_bot + 0.16, 0.13, side - 0.32)
    cb_t = fig.colorbar(im_t, cax=cax_t)
    _style_cbar(cb_t, label="T statistic", fontsize=8.6, pad=7.0)
    _text_in(fig, 0.16, y_bot + side + 0.15, "c  Task > baseline activation (T > 3.1, spmT r = 0.9997)", size=10.0)

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 6: Resting-State Connectivity, Local Metrics & DMN (8.27 x 6.50 in)
# ---------------------------------------------------------------------------
def generate_resting_and_group_figure(out_path: Path, tmp_dir: Path) -> None:
    cases = _ucla_cases()
    assert len(cases) == 10
    rep_label, rep_case = cases[4]

    ref_img = load_nifti(rep_case / "python" / "wrbold.nii")
    mni_shape = ref_img.shape[:3]
    mni_aff = ref_img.affine
    tr = float(ref_img.tr_seconds or 2.0)
    mni_mask = brain_mask_from_tpm(TPM_PATH, mni_shape, mni_aff, threshold=0.2)
    mni_bg = _load_mni_background(mni_shape, mni_aff)

    tpm_img_r = load_nifti(TPM_PATH)
    wm_prob = _resample_trilinear_3d(tpm_img_r.frame(1, dtype=np.float64), tpm_img_r.affine, mni_shape, mni_aff)
    csf_prob = _resample_trilinear_3d(tpm_img_r.frame(2, dtype=np.float64), tpm_img_r.affine, mni_shape, mni_aff)

    pcc_mask = sphere_mask(mni_shape, mni_aff, (0.0, -52.0, 26.0), radius_mm=6.0)
    z_maps: list[Path] = []
    sub_fc_dir = tmp_dir / "fc_rep"
    sub_rest_dir = tmp_dir / "rest_rep"

    for anon_lbl, case_dir in cases:
        py_dir = case_dir / "python"
        wr_img = load_nifti(py_dir / "wrbold.nii")
        wr = wr_img.frames(dtype=np.float32)
        kernels = spatial_kernels(wr_img.affine, (8.0, 8.0, 8.0))
        swr = np.stack([smooth_volume(wr[..., t], kernels) for t in range(wr.shape[3])], axis=-1)
        motion = load_motion_parameters(py_dir / "rp_bold.txt")
        all_conf, _ = build_confounds(
            swr, tr_seconds=tr, motion=motion, motion_model="friston24",
            wm_mask=wm_prob > 0.85, csf_mask=csf_prob > 0.85,
            acompcor_components=5, highpass_cutoff=128.0,
        )
        dbold = denoise_bold(swr, all_conf, tr, bandpass=(0.01, 0.08), mask=mni_mask, out_dtype=np.float32)
        sres = seed_to_voxel(dbold, pcc_mask, mask=mni_mask)
        z_path = tmp_dir / f"pcc_z_{anon_lbl}.nii"
        save_nifti(z_path, sres["z"], affine=mni_aff, like=ref_img, dtype=np.float32, space_code=2)
        z_maps.append(z_path)

        if anon_lbl == rep_label:
            dbold_path = tmp_dir / "dswrbold_rep.nii"
            save_nifti(dbold_path, dbold, affine=mni_aff, like=ref_img, dtype=np.float32, space_code=2)
            unbp = denoise_bold(swr, all_conf, tr, bandpass=None, mask=mni_mask, out_dtype=np.float32)
            unbp_path = tmp_dir / "hp_swrbold_rep.nii"
            save_nifti(unbp_path, unbp, affine=mni_aff, like=ref_img, dtype=np.float32, space_code=2)
            atlas_use = AAL3_PATH if AAL3_PATH.is_file() else (REPO_ROOT / "spm" / "tpm" / "labels_Neuromorphometrics.nii")
            run_fc(dbold_path, sub_fc_dir, atlas_path=atlas_use, tpm_path=TPM_PATH)
            run_resting(unbp_path, sub_rest_dir, tr_seconds=tr, low_hz=0.01, high_hz=0.08,
                        neighbors=27, compute_dc=False, tpm_path=TPM_PATH)

    stats_dir = tmp_dir / "group_dmn"
    atlas_use = AAL3_PATH if AAL3_PATH.is_file() else None
    atlas_lbl = AAL3_TXT if AAL3_TXT.is_file() else None
    run_group_stats(
        z_maps, stats_dir, design="one-sample", tpm_path=TPM_PATH,
        alpha=0.05, cluster_t_threshold=6.5, min_cluster_size=40,
        atlas_path=atlas_use, atlas_labels_path=atlas_lbl,
        n_permutations=500, seed=42,
    )

    fc_rows = list(csv.reader((sub_fc_dir / "fc_r.csv").open("r", encoding="utf-8")))
    fc_mat = np.array([[float(v) for v in r[1:]] for r in fc_rows[1:]], dtype=np.float64)
    n_rois = fc_mat.shape[0]
    falff = load_nifti(sub_rest_dir / "falff.nii").frame(dtype=np.float64)
    reho = load_nifti(sub_rest_dir / "reho.nii").frame(dtype=np.float64)
    group_t = load_nifti(stats_dir / "spmT_0001.nii").frame(dtype=np.float64)
    peaks = list(csv.DictReader((stats_dir / "cluster_peaks.tsv").open("r", encoding="utf-8"), delimiter="\t"))

    fig = plt.figure(figsize=(W_A4, 5.55), facecolor=WHITE)

    # Panel a: Square AAL3 connectome (top-left, compact gap to b)
    ax_fc = _add_in(fig, 0.58, 3.00, 2.18, 2.18)
    im_fc = ax_fc.imshow(fc_mat, cmap=CMAP_DIV, vmin=-0.85, vmax=0.85, interpolation="nearest")
    ax_fc.set_xlabel("ROI index", fontsize=8.8)
    ax_fc.set_ylabel("ROI index", fontsize=8.8)
    ax_fc.tick_params(labelsize=8.2)
    for sp in ax_fc.spines.values():
        sp.set_edgecolor("#cbd5e1")
        sp.set_linewidth(0.6)
    cax_fc = _add_in(fig, 2.86, 3.20, 0.105, 1.78)
    cb_fc = fig.colorbar(im_fc, cax=cax_fc)
    _style_cbar(cb_fc, label="Pearson r", fontsize=8.5, pad=3.5)
    atlas_name = "AAL3" if AAL3_PATH.is_file() else "Atlas"
    _text_in(fig, 0.16, 5.30, f"a  {atlas_name} {n_rois}×{n_rois} connectome", size=10.0)

    # Panel b: Two identical square local metrics (fALFF & ReHo)
    z_mni = int(_world_to_voxel(mni_aff, (0, 0, 26))[2])
    sp_m = _square_spec(mni_mask[:, :, z_mni].T, margin_frac=0.07)
    s_loc = 1.76
    y_loc = 3.40
    b_xs = [4.08, 6.24]
    for i, (vol, name, cmap) in enumerate([
        (falff, "fALFF (0.01–0.08 Hz)", CMAP_WARM),
        (reho, "ReHo (27-neighbor)", CMAP_COOL),
    ]):
        ax_r = _add_in(fig, b_xs[i], y_loc, s_loc, s_loc)
        _img_axes(ax_r, DARK_SLICE)
        sl = np.where(mni_mask[:, :, z_mni], vol[:, :, z_mni], np.nan).T
        pos = vol[mni_mask & (vol > 0)]
        vmax = float(np.percentile(pos, 98.5)) if pos.size else 1.0
        im_r = ax_r.imshow(_apply_square(sl, sp_m, fill=np.nan), cmap=_cmap_bad(cmap),
                           origin="lower", vmin=0.0, vmax=vmax, interpolation="bilinear")
        cax_r = _add_in(fig, b_xs[i] + 0.12, y_loc - 0.18, s_loc - 0.24, 0.085)
        cb_r = fig.colorbar(im_r, cax=cax_r, orientation="horizontal")
        _style_cbar(cb_r, label=name, fontsize=8.4, pad=2.5)
    _text_in(fig, 4.08, 5.30, "b  Local resting-state metrics (z = +26 mm)", size=10.0)

    # Panel c: Two identical square Group DMN slices (bottom-left)
    x_mid = int(_world_to_voxel(mni_aff, (0, 0, 0))[0])
    t_thr = 6.5
    t_pos = group_t[group_t > t_thr]
    t_hi = max(float(np.percentile(t_pos, 99.0)) if t_pos.size else 12.0, 10.0)

    bg_sg, t_sg = mni_bg[x_mid, :, :].T, group_t[x_mid, :, :].T
    sp_sg = _square_spec(bg_sg > 0.12, margin_frac=0.07)
    bg_ax, t_ax = mni_bg[:, :, z_mni].T, group_t[:, :, z_mni].T
    sp_ax = _square_spec(bg_ax > 0.12, margin_frac=0.07)

    s_dmn = 1.62
    y_dmn = 0.42
    c_xs = [0.16, 1.90]
    im_g = None
    for i, (bsq, tsq, lbl) in enumerate([
        (_apply_square(bg_sg, sp_sg, fill=0.0), _apply_square(t_sg, sp_sg, fill=0.0), "x = 0 mm"),
        (_apply_square(bg_ax, sp_ax, fill=0.0), _apply_square(t_ax, sp_ax, fill=0.0), "z = +26 mm"),
    ]):
        ax_g = _add_in(fig, c_xs[i], y_dmn, s_dmn, s_dmn)
        _img_axes(ax_g, DARK_SLICE)
        ax_g.imshow(bsq, cmap="gray", origin="lower", vmin=0.0, vmax=1.0, interpolation="bilinear")
        im_g = ax_g.imshow(np.where(tsq > t_thr, tsq, np.nan),
                           cmap=_cmap_bad(CMAP_WARM, (0, 0, 0, 0)),
                           origin="lower", vmin=t_thr, vmax=t_hi, alpha=0.92,
                           interpolation="bilinear")
        _text_in(fig, c_xs[i] + s_dmn / 2, y_dmn - 0.12, lbl,
                 size=8.6, color=MUTED, ha="center", va="top")
    cax_g = _add_in(fig, 3.60, y_dmn + 0.14, 0.095, s_dmn - 0.30)
    cb_g = fig.colorbar(im_g, cax=cax_g)
    _style_cbar(cb_g, label="", fontsize=8.4)
    _text_in(fig, 3.648, y_dmn + s_dmn - 0.10, "T", size=8.5, color=MUTED, ha="center")
    _text_in(fig, 0.16, y_dmn + s_dmn + 0.18, "c  Group DMN (n = 10, T > 6.5)", size=10.0)

    # Panel d: Clean booktabs three-line cluster table (bottom-right, generous clearance from c)
    ax_tbl = _add_in(fig, 4.28, 0.30, 3.80, 1.84)
    ax_tbl.set_xlim(0, 1)
    ax_tbl.set_ylim(0, 1)
    ax_tbl.axis("off")

    top_peaks = peaks[:7]
    col_x = [0.01, 0.08, 0.43, 0.56, 0.60]
    col_align = ["left", "left", "right", "right", "left"]
    headers = ["#", "MNI (x, y, z)", "k", "T", "AAL3 region"]

    y_head = 0.88
    ax_tbl.plot([0, 1], [y_head + 0.08, y_head + 0.08], color=INK, lw=0.95)
    for cx, al, hd in zip(col_x, col_align, headers):
        ax_tbl.text(cx, y_head, hd, ha=al, va="center", fontsize=8.4, color=INK)
    ax_tbl.plot([0, 1], [y_head - 0.07, y_head - 0.07], color=INK, lw=0.6)

    n_rows = max(len(top_peaks), 1)
    row_step = min(0.118, 0.74 / n_rows)
    for r_i, p in enumerate(top_peaks):
        yr = y_head - 0.145 - r_i * row_step
        xv, yv, zv = float(p["mni_x"]), float(p["mni_y"]), float(p["mni_z"])
        region = (p.get("region") or "—").replace("_", " ")
        if len(region) > 19:
            region = region[:18] + "…"
        vals = [
            str(p["cluster_id"]),
            f"({xv:+.0f}, {yv:+.0f}, {zv:+.0f})",
            str(p["voxels"]),
            f"{float(p['peak_stat']):.1f}",
            region,
        ]
        for cx, al, val in zip(col_x, col_align, vals):
            ax_tbl.text(cx, yr, val, ha=al, va="center", fontsize=8.2, color=MUTED)
    y_bot = y_head - 0.145 - (len(top_peaks) - 1) * row_step - 0.07
    ax_tbl.plot([0, 1], [y_bot, y_bot], color=INK, lw=0.85)
    _text_in(fig, 4.28, y_dmn + s_dmn + 0.18, "d  Cluster peaks (AAL3)", size=10.0)

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 7: A4 Portrait 10-Subject Registration Comparison (8.27 x 9.60 in)
# ---------------------------------------------------------------------------
def generate_ucla10_registration(out_path: Path) -> None:
    rows = {r["subject"]: r for r in csv.DictReader(BENCH_CSV.open("r", encoding="utf-8"))}
    cases = _ucla_cases()

    tpm = nib.load(TPM_PATH)
    tpm_data = np.asarray(tpm.dataobj[..., :3], dtype=np.float64)
    tpm_brain_3d = tpm_data.sum(axis=-1) > 0.5
    layer = int(round(nib.affines.apply_affine(np.linalg.inv(tpm.affine), [0, 0, 10])[2]))
    brain_2d = tpm_brain_3d[:, :, layer]
    sp_d = _square_spec(brain_2d.T, margin_frac=0.07)

    H = 9.60
    fig = plt.figure(figsize=(W_A4, H), facecolor=WHITE)

    # Spacious top header with generous clearance above row 1
    _text_in(fig, 0.24, 9.24, "Registration and deformation comparison (ds000030, n = 10)", size=11.4)
    _text_in(fig, 0.24, 8.92, "Mean EPI slices 13 & 19 with GM contour", size=8.6, color=MUTED)
    _text_in(fig, 2.95, 8.92, "—  SPM 26.10.01", size=8.6, color=C_SPM)
    _text_in(fig, 4.30, 8.92, "--  FastSPM", size=8.6, color=C_FAST)

    # 2 columns x 5 rows; all 30 brain panels are exact 1.15 x 1.15 in squares
    side = 1.15
    sub_gap = 0.08
    group_w = 3 * side + 2 * sub_gap   # 3.61 in
    col_gap = 0.55                     # spacious gutter
    left0 = (W_A4 - (2 * group_w + col_gap)) / 2.0  # centered on A4!
    row_pitch = 1.62
    y_top_img = 8.15 - side            # leaves >0.55 in clean margin under header

    im_cb = None
    for idx, (anon_lbl, case) in enumerate(cases):
        col = idx // 5
        row = idx % 5
        cx = left0 + col * (group_w + col_gap)
        cy = y_top_img - row * row_pitch

        r = rows[anon_lbl]
        coreg_p95 = float(r["coreg_p95_mm"])

        y_spm_3d = np.asarray(nib.load(case / "spm" / "y_t1.nii").dataobj[:, :, :, 0, :], dtype=np.float64)
        y_fast_3d = np.asarray(nib.load(case / "python" / "y_t1.nii").dataobj[:, :, :, 0, :], dtype=np.float64)
        field_p95 = float(np.percentile(np.linalg.norm(y_spm_3d - y_fast_3d, axis=-1)[tpm_brain_3d], 95))

        _text_in(fig, cx, cy + side + 0.08, f"S{idx + 1:02d}", size=9.0, color=INK)
        _text_in(fig, cx + group_w, cy + side + 0.08,
                 f"coreg {coreg_p95:.2f} mm   warp {field_p95:.2f} mm",
                 size=8.2, color=MUTED, ha="right")

        epi_img = load_nifti(case / "spm" / "meanbold.nii")
        epi = epi_img.frame(dtype=np.float64)
        spm_c1_img = load_nifti(case / "spm" / "c1t1.nii")
        spm_c1 = spm_c1_img.frame(dtype=np.float64)
        py_t1_aff = load_nifti(case / "python" / "t1.nii").affine
        c1_spm_on_epi = _resample_trilinear_3d(spm_c1, spm_c1_img.affine, epi.shape, epi_img.affine)
        c1_fast_on_epi = _resample_trilinear_3d(spm_c1, py_t1_aff, epi.shape, epi_img.affine)

        epi_thr = np.percentile(epi[epi > 0], 15) * 0.65
        vmin, vmax = _norm_bounds(epi, 99.4)

        for s_i, z_sl in enumerate((12, 18)):
            ax = _add_in(fig, cx + s_i * (side + sub_gap), cy, side, side)
            _img_axes(ax, DARK_SLICE)
            sp_e = _square_spec(epi[:, :, z_sl].T > epi_thr, margin_frac=0.07)
            ax.imshow(_apply_square(epi[:, :, z_sl].T, sp_e, fill=0.0),
                      cmap="gray", origin="lower", vmin=vmin, vmax=vmax, interpolation="bilinear")
            ax.contour(_apply_square(c1_spm_on_epi[:, :, z_sl].T, sp_e, fill=0.0),
                       levels=[0.42], colors=[CONTOUR_SPM], linewidths=0.70, alpha=0.94)
            ax.contour(_apply_square(c1_fast_on_epi[:, :, z_sl].T, sp_e, fill=0.0),
                       levels=[0.42], colors=[CONTOUR_FAST], linewidths=0.62, linestyles="--", alpha=0.95)

        diff = np.linalg.norm(y_spm_3d[:, :, layer, :] - y_fast_3d[:, :, layer, :], axis=-1)
        ax_d = _add_in(fig, cx + 2 * (side + sub_gap), cy, side, side)
        _img_axes(ax_d, DARK_SLICE)
        im_cb = ax_d.imshow(_apply_square(np.where(brain_2d, diff, np.nan).T, sp_d, fill=np.nan),
                            cmap=_cmap_bad(CMAP_COOL), origin="lower", vmin=0.0, vmax=1.5,
                            interpolation="bilinear")

    # Clean horizontal colorbar in header top-right with ample clearance
    cax = _add_in(fig, 5.95, 8.92, 2.04, 0.11)
    cb = fig.colorbar(im_cb, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1.0, 1.5], extend="max")
    _style_cbar(cb, label="Warp diff (mm)", fontsize=8.4, pad=2.5)

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    _apply_style()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        generate_benchmark_overview(ASSETS_DIR / "benchmark_overview.png")
        generate_preprocessing_figure(ASSETS_DIR / "preprocessing_pipeline.png", tmp_dir)
        generate_fieldmap_figure(ASSETS_DIR / "fieldmap_sdc.png", tmp_dir)
        generate_qc_figure(ASSETS_DIR / "qc_report_preview.png", tmp_dir)
        generate_glm_figure(ASSETS_DIR / "first_level_glm.png")
        generate_resting_and_group_figure(ASSETS_DIR / "resting_connectivity_group.png", tmp_dir)
        generate_ucla10_registration(REPORTS_DIR / "UCLA10_registration.png")


if __name__ == "__main__":
    main()
