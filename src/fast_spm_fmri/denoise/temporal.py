"""SPM-compatible DCT high-pass filtering, QR confound regression, and FFT bandpass filtering."""

from concurrent.futures import ThreadPoolExecutor
import math
import os
import numpy as np


def spm_dctmtx(n_scans, order=None):
    """Create orthonormal 1D DCT-II basis matching SPM's spm_dctmtx.m."""
    n_scans = int(n_scans)
    order = n_scans if order is None else int(order)
    if n_scans < 1 or order < 1 or order > n_scans:
        raise ValueError(f"Expected 1 <= order <= n_scans, got n_scans={n_scans}, order={order}.")
    n = np.arange(n_scans, dtype=np.float64)[:, None]
    k = np.arange(order, dtype=np.float64)[None, :]
    basis = np.sqrt(2.0 / n_scans) * np.cos(np.pi * (2.0 * n + 1.0) * k / (2.0 * n_scans))
    basis[:, 0] = 1.0 / math.sqrt(n_scans)
    return basis


def spm_highpass_basis(n_scans, tr_seconds, cutoff_seconds=128.0):
    """Return low-frequency DCT drift regressors X0 matching SPM's spm_filter.m."""
    if not np.isfinite(tr_seconds) or tr_seconds <= 0:
        raise ValueError("TR must be positive and finite.")
    if cutoff_seconds is None or not np.isfinite(cutoff_seconds) or cutoff_seconds <= 0:
        return np.empty((int(n_scans), 0), dtype=np.float64)
    # Match spm_filter.m: n = fix(2*(k*RT)/HParam + 1); X0 = spm_dctmtx(k, n)(:, 2:end)
    order = min(int(n_scans), int(math.floor(2.0 * (n_scans * tr_seconds) / cutoff_seconds + 1.0)))
    if order <= 1:
        return np.empty((int(n_scans), 0), dtype=np.float64)
    return spm_dctmtx(n_scans, order)[:, 1:]


def spm_highpass_filter(data, tr_seconds, cutoff_seconds=128.0):
    """Apply SPM spm_filter high-pass residual projection along axis 0 (time) for 1D/2D arrays."""
    arr = np.asarray(data, dtype=np.float64)
    x0 = spm_highpass_basis(arr.shape[0], tr_seconds, cutoff_seconds)
    if x0.shape[1] == 0:
        return arr.copy()
    return arr - x0 @ (x0.T @ arr)


def _orthonormal_basis(design):
    """Return an orthonormal column basis for the non-degenerate span of design."""
    x = np.asarray(design, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[1] == 0:
        return np.empty((x.shape[0], 0), dtype=np.float64)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    tol = max(x.shape) * np.finfo(np.float64).eps * (s[0] if s.size else 1.0)
    return u[:, s > tol]


def regress_confounds(bold_data, confounds, *, mask=None, preserve_mean=True):
    """Remove confound regressors from 4D (X, Y, Z, T) BOLD via orthogonal projection."""
    data = np.asarray(bold_data, dtype=np.float64)
    if data.ndim != 4 or data.shape[3] < 2:
        raise ValueError("Expected 4D (X, Y, Z, T) BOLD array.")
    n_frames = data.shape[3]
    x = np.asarray(confounds, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[0] != n_frames:
        raise ValueError(f"Confound rows ({x.shape[0]}) must match BOLD frames ({n_frames}).")
    if x.shape[1] == 0:
        return data.copy()

    # Always include an intercept so mean offsets are removed cleanly before optional restore.
    design = np.column_stack((np.ones(n_frames, dtype=np.float64), x))
    q = _orthonormal_basis(design)

    finite = np.all(np.isfinite(data), axis=3)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != data.shape[:3]:
            raise ValueError(f"Mask shape {m.shape} does not match BOLD spatial shape {data.shape[:3]}.")
        active = finite & m
    else:
        active = finite & np.any(data != 0.0, axis=3)

    out = np.zeros_like(data, dtype=np.float64)
    if not np.any(active):
        return out
    y = data[active].T  # (T, V)
    mean = y.mean(axis=0, keepdims=True)
    resid = y - q @ (q.T @ y)
    if preserve_mean:
        resid += mean
    out[active] = resid.T
    return out


def _bandpass_2d(y, tr_seconds, low_hz, high_hz, preserve_mean):
    """Apply zero-phase FFT bandpass filtering to a 2D (V, T) array using parallel chunks."""
    n_vox, n_frames = y.shape
    freqs = np.fft.rfftfreq(n_frames, d=float(tr_seconds))
    keep = np.ones(freqs.shape, dtype=np.float64)
    if low_hz is not None and low_hz > 0:
        keep[freqs < low_hz] = 0.0
    if high_hz is not None and high_hz > 0:
        keep[freqs > high_hz] = 0.0
    keep[0] = 0.0

    def _process_chunk(chunk):
        mean = chunk.mean(axis=1, keepdims=True)
        spec = np.fft.rfft(chunk - mean, axis=1)
        spec *= keep[None, :]
        res = np.fft.irfft(spec, n=n_frames, axis=1)
        if preserve_mean:
            res += mean
        return res

    workers = min(os.cpu_count() or 4, 8)
    if workers <= 1 or n_vox < 8192:
        return _process_chunk(y)
    splits = np.array_split(y, workers, axis=0)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_process_chunk, splits))
    return np.vstack(parts)


def bandpass_filter(bold_data, tr_seconds, *, low_hz=0.01, high_hz=0.08, mask=None, preserve_mean=True):
    """Apply zero-phase FFT bandpass/highpass/lowpass filtering to 4D (X, Y, Z, T) BOLD."""
    data = np.asarray(bold_data, dtype=np.float64)
    if data.ndim != 4 or data.shape[3] < 2:
        raise ValueError("Expected 4D (X, Y, Z, T) BOLD array.")
    if not np.isfinite(tr_seconds) or tr_seconds <= 0:
        raise ValueError("TR must be positive and finite.")
    if low_hz is not None and high_hz is not None and low_hz >= high_hz:
        raise ValueError("Bandpass low_hz must be strictly less than high_hz.")

    finite = np.all(np.isfinite(data), axis=3)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != data.shape[:3]:
            raise ValueError(f"Mask shape {m.shape} does not match BOLD spatial shape {data.shape[:3]}.")
        active = finite & m
    else:
        active = finite & np.any(data != 0.0, axis=3)

    out = np.zeros_like(data, dtype=np.float64)
    if not np.any(active):
        return out
    out[active] = _bandpass_2d(data[active], tr_seconds, low_hz, high_hz, preserve_mean)
    return out


def denoise_bold(bold_data, confounds, tr_seconds, *, bandpass=(0.01, 0.08),
                 mask=None, preserve_mean=True, out_dtype=np.float32):
    """Fused confound regression + optional FFT bandpass filter in a single 2D pass."""
    data = np.asarray(bold_data)
    if data.ndim != 4 or data.shape[3] < 2:
        raise ValueError("Expected 4D (X, Y, Z, T) BOLD array.")
    n_frames = data.shape[3]
    finite = np.all(np.isfinite(data), axis=3)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != data.shape[:3]:
            raise ValueError(f"Mask shape {m.shape} does not match BOLD spatial shape {data.shape[:3]}.")
        active = finite & m
    else:
        active = finite & np.any(data != 0.0, axis=3)

    out = np.zeros(data.shape, dtype=out_dtype, order="F")
    if not np.any(active):
        return out
    y = np.asarray(data[active], dtype=np.float64)  # (V, T)

    if confounds is not None:
        x = np.asarray(confounds, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[0] != n_frames:
            raise ValueError(f"Confound rows ({x.shape[0]}) must match BOLD frames ({n_frames}).")
        if x.shape[1] > 0:
            q = _orthonormal_basis(np.column_stack((np.ones(n_frames, dtype=np.float64), x)))
            mean = y.mean(axis=1, keepdims=True)
            y = y - (y @ q) @ q.T
            if preserve_mean:
                y += mean

    if bandpass is not None:
        low_hz, high_hz = bandpass
        y = _bandpass_2d(y, tr_seconds, low_hz, high_hz, preserve_mean)

    out[active] = y.astype(out_dtype, copy=False)
    return out
