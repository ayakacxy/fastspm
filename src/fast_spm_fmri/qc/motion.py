"""Head motion metrics (SPM convention, Power FD, Friston-24) and BOLD signal QC."""

from pathlib import Path
import numpy as np


def load_motion_parameters(path):
    """Load an SPM rp_*.txt motion file with shape (T, 6): [tx, ty, tz (mm), rx, ry, rz (rad)]."""
    motion = np.loadtxt(Path(path), dtype=np.float64)
    if motion.ndim == 1:
        motion = motion[None, :]
    if motion.ndim != 2 or motion.shape[1] != 6 or motion.shape[0] < 1:
        raise ValueError(f"Expected (T, 6) SPM motion parameters, got shape {motion.shape}.")
    if not np.isfinite(motion).all():
        raise ValueError("Motion parameters contain nonfinite values.")
    return motion


def framewise_displacement(motion, *, radius_mm=50.0):
    """Compute Power framewise displacement (mm), with FD[0] = 0.0."""
    motion = np.asarray(motion, dtype=np.float64)
    if motion.ndim != 2 or motion.shape[1] != 6 or motion.shape[0] < 1:
        raise ValueError("Expected (T, 6) motion array.")
    if not np.isfinite(radius_mm) or radius_mm <= 0:
        raise ValueError("Head radius must be positive and finite.")
    fd = np.zeros(motion.shape[0], dtype=np.float64)
    if motion.shape[0] > 1:
        delta = np.abs(np.diff(motion, axis=0))
        fd[1:] = delta[:, :3].sum(axis=1) + float(radius_mm) * delta[:, 3:].sum(axis=1)
    return fd


def friston24(motion):
    """Build the Friston-24 motion expansion [R_t, R_{t-1}, R_t^2, R_{t-1}^2]."""
    motion = np.asarray(motion, dtype=np.float64)
    if motion.ndim != 2 or motion.shape[1] != 6 or motion.shape[0] < 1:
        raise ValueError("Expected (T, 6) motion array.")
    prev = np.vstack((np.zeros((1, 6), dtype=np.float64), motion[:-1]))
    return np.hstack((motion, prev, motion * motion, prev * prev))


def _valid_voxel_series(bold_data, mask=None):
    """Return finite (V, T) float64 series inside the mask."""
    data = np.asarray(bold_data, dtype=np.float64)
    if data.ndim != 4 or data.shape[3] < 2:
        raise ValueError("Expected 4D (X, Y, Z, T) BOLD array with at least 2 frames.")
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != data.shape[:3]:
            raise ValueError(f"Mask shape {m.shape} does not match BOLD spatial shape {data.shape[:3]}.")
        series = data[m]
    else:
        series = data.reshape(-1, data.shape[3])
    finite_rows = np.all(np.isfinite(series), axis=1)
    nonzero_rows = np.any(series != 0.0, axis=1)
    selected = series[finite_rows & nonzero_rows]
    if selected.shape[0] == 0:
        raise ValueError("No finite nonzero voxels available inside the QC mask.")
    return selected


def compute_dvars(bold_data, mask=None):
    """Compute per-frame DVARS (RMS of frame-to-frame intensity differences), with DVARS[0] = 0.0."""
    series = _valid_voxel_series(bold_data, mask)
    dvars = np.zeros(series.shape[1], dtype=np.float64)
    diffs = np.diff(series, axis=1)
    dvars[1:] = np.sqrt(np.mean(diffs * diffs, axis=0))
    return dvars


def compute_tsnr(bold_data, mask=None):
    """Compute voxel-wise temporal SNR (mean / std) across time, zeroing invalid or constant voxels."""
    data = np.asarray(bold_data, dtype=np.float64)
    if data.ndim != 4 or data.shape[3] < 2:
        raise ValueError("Expected 4D (X, Y, Z, T) BOLD array with at least 2 frames.")
    finite = np.all(np.isfinite(data), axis=3)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != data.shape[:3]:
            raise ValueError(f"Mask shape {m.shape} does not match BOLD spatial shape {data.shape[:3]}.")
        finite &= m
    tsnr = np.zeros(data.shape[:3], dtype=np.float32)
    if not np.any(finite):
        return tsnr
    series = data[finite]
    mean = series.mean(axis=1)
    std = series.std(axis=1, ddof=1)
    valid = std > 0.0
    out = np.zeros(series.shape[0], dtype=np.float32)
    out[valid] = (mean[valid] / std[valid]).astype(np.float32)
    tsnr[finite] = out
    return tsnr


def summarize_qc(motion, fd, *, dvars=None, tsnr=None, mask=None, fd_threshold=0.5):
    """Build a JSON-serializable summary dictionary of motion and signal quality metrics."""
    motion = np.asarray(motion, dtype=np.float64)
    fd = np.asarray(fd, dtype=np.float64)
    rot_deg = np.rad2deg(motion[:, 3:])
    n_frames = int(motion.shape[0])
    fd_valid = fd[1:] if n_frames > 1 else fd
    over_02 = int(np.sum(fd > 0.2))
    over_thr = int(np.sum(fd > fd_threshold))
    summary = {
        "n_frames": n_frames,
        "max_abs_translation_mm": float(np.max(np.abs(motion[:, :3]))),
        "max_abs_rotation_deg": float(np.max(np.abs(rot_deg))),
        "translation_range_mm": [float(v) for v in (motion[:, :3].max(axis=0) - motion[:, :3].min(axis=0))],
        "rotation_range_deg": [float(v) for v in (rot_deg.max(axis=0) - rot_deg.min(axis=0))],
        "fd_mean_mm": float(np.mean(fd_valid)),
        "fd_median_mm": float(np.median(fd_valid)),
        "fd_max_mm": float(np.max(fd_valid)),
        "fd_threshold_mm": float(fd_threshold),
        "frames_over_0_2mm": over_02,
        "frames_over_threshold": over_thr,
        "fraction_over_threshold": float(over_thr / n_frames),
    }
    if dvars is not None:
        dvars = np.asarray(dvars, dtype=np.float64)
        dv_valid = dvars[1:] if n_frames > 1 else dvars
        summary["dvars_mean"] = float(np.mean(dv_valid))
        summary["dvars_median"] = float(np.median(dv_valid))
        summary["dvars_max"] = float(np.max(dv_valid))
    if tsnr is not None:
        tsnr_arr = np.asarray(tsnr, dtype=np.float64)
        if mask is not None:
            vals = tsnr_arr[np.asarray(mask, dtype=bool) & (tsnr_arr > 0)]
        else:
            vals = tsnr_arr[tsnr_arr > 0]
        if vals.size:
            summary["tsnr_mean"] = float(np.mean(vals))
            summary["tsnr_median"] = float(np.median(vals))
            summary["tsnr_p05"] = float(np.percentile(vals, 5))
            summary["tsnr_p95"] = float(np.percentile(vals, 95))
            summary["tsnr_valid_voxels"] = int(vals.size)
    return summary
