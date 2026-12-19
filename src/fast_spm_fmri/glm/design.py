"""SPM 26.10.01 canonical HRF and BIDS events-to-design-matrix construction."""

import csv
import math
from pathlib import Path
import numpy as np


def spm_gamma_pdf(x, shape, rate):
    """Evaluate Gamma PDF matching spm_Gpdf.m: rate^shape * x^(shape-1) * exp(-rate*x) / Gamma(shape)."""
    x = np.asarray(x, dtype=np.float64)
    shape = float(shape)
    rate = float(rate)
    if shape <= 0 or rate <= 0:
        raise ValueError("Gamma shape and rate must be strictly positive.")
    out = np.zeros_like(x, dtype=np.float64)
    if shape == 1.0:
        out[x == 0.0] = rate
    pos = x > 0.0
    if np.any(pos):
        xp = x[pos]
        out[pos] = np.exp((shape - 1.0) * np.log(xp) + shape * math.log(rate)
                          - rate * xp - math.lgamma(shape))
    return out


def spm_hrf(tr_seconds, params=(6.0, 16.0, 1.0, 1.0, 6.0, 0.0, 32.0), microtime=16):
    """Return SPM canonical double-Gamma HRF matching spm_hrf.m."""
    p = list(params)
    if len(p) < 7:
        defaults = [6.0, 16.0, 1.0, 1.0, 6.0, 0.0, 32.0]
        p = p + defaults[len(p):]
    dt = float(tr_seconds) / int(microtime)
    u = np.arange(0, int(math.ceil(p[6] / dt)) + 1, dtype=np.float64) - p[5] / dt
    hrf = (spm_gamma_pdf(u, p[0] / p[2], dt / p[2])
           - spm_gamma_pdf(u, p[1] / p[3], dt / p[3]) / p[4])
    idx = np.arange(0, int(math.floor(p[6] / float(tr_seconds))) + 1, dtype=int) * int(microtime)
    hrf = hrf[idx]
    return hrf / np.sum(hrf)


def spm_hrf_basis(tr_seconds, *, microtime=16, derivatives=0, params=(6.0, 16.0, 1.0, 1.0, 6.0, 0.0, 32.0)):
    """Return microtime HRF basis (length, 1 + derivatives) matching spm_get_bf.m."""
    if derivatives not in (0, 1, 2):
        raise ValueError("derivatives must be 0 (canonical), 1 (+time), or 2 (+time +dispersion).")
    dt = float(tr_seconds) / int(microtime)
    p = list(params)
    bf0 = spm_hrf(dt, p, microtime=1)
    cols = [bf0]
    if derivatives >= 1:
        p_t = list(p)
        p_t[5] += 1.0
        bf_t = (bf0 - spm_hrf(dt, p_t, microtime=1)) / 1.0
        # Orthogonalize derivative against canonical HRF (spm_orth convention).
        bf_t = bf_t - (np.dot(bf0, bf_t) / np.dot(bf0, bf0)) * bf0
        cols.append(bf_t)
    if derivatives >= 2:
        p_d = list(p)
        p_d[2] += 0.01
        bf_d = (bf0 - spm_hrf(dt, p_d, microtime=1)) / 0.01
        for prev in cols:
            bf_d = bf_d - (np.dot(prev, bf_d) / np.dot(prev, prev)) * prev
        cols.append(bf_d)
    basis = np.column_stack(cols)
    # Normalize each basis column to unit L2 norm for numerical conditioning (as in spm_get_bf).
    norms = np.linalg.norm(basis, axis=0, keepdims=True)
    basis /= np.where(norms > 0, norms, 1.0)
    return basis


def shift_events(events, onset_shift_seconds):
    """Shift event onsets backward by ``onset_shift_seconds`` after dropping leading frames.

    Events ending at or before ``onset_shift_seconds`` are discarded; events straddling the
    boundary are truncated to start at ``0.0`` with the remaining duration preserved.
    """
    shift = float(onset_shift_seconds)
    if not math.isfinite(shift):
        raise ValueError(f"onset_shift_seconds must be finite, got {onset_shift_seconds!r}.")
    if shift == 0.0:
        return [dict(ev) for ev in events]
    shifted = []
    for ev in events:
        onset = float(ev["onset"])
        duration = max(0.0, float(ev["duration"]))
        end = onset + duration
        new_onset = onset - shift
        if end <= shift:
            continue
        if new_onset < 0.0:
            shifted.append({**ev, "onset": 0.0, "duration": end - shift})
        else:
            shifted.append({**ev, "onset": new_onset, "duration": duration})
    return shifted


def load_bids_events(path, *, onset_shift_seconds=0.0):
    """Load a BIDS events.tsv file into a list of dicts with onset, duration, and trial_type."""
    events = []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            onset = float(row["onset"])
            duration = float(row.get("duration", 0.0) or 0.0)
            trial_type = (row.get("trial_type") or "event").strip()
            if np.isfinite(onset) and np.isfinite(duration):
                events.append({"onset": onset, "duration": max(0.0, duration), "trial_type": trial_type})
    return shift_events(events, onset_shift_seconds)


def build_design_matrix(n_scans, tr_seconds, events, *, microtime=16, microtime_onset=8,
                        derivatives=0, confounds=None, confound_names=None, conditions=None):
    """Build an SPM-style first-level design matrix (n_scans, P) and regressor names."""
    n_scans = int(n_scans)
    microtime = int(microtime)
    microtime_onset = int(microtime_onset)
    if not (1 <= microtime_onset <= microtime):
        raise ValueError(f"microtime_onset must be in [1, {microtime}].")
    dt = float(tr_seconds) / microtime
    basis = spm_hrf_basis(tr_seconds, microtime=microtime, derivatives=derivatives)
    n_micro = n_scans * microtime
    sample_idx = np.arange(n_scans, dtype=int) * microtime + (microtime_onset - 1)

    if conditions is None:
        seen = []
        for ev in events:
            if ev["trial_type"] not in seen:
                seen.append(ev["trial_type"])
        conditions = seen

    cols = []
    names = []
    suffixes = ("", "_dt", "_dd")
    for cond in conditions:
        stim = np.zeros(n_micro, dtype=np.float64)
        for ev in events:
            if ev["trial_type"] != cond:
                continue
            start = int(round(ev["onset"] / dt))
            width = max(1, int(round(ev["duration"] / dt)))
            if start < n_micro and start + width > 0:
                stim[max(0, start):min(n_micro, start + width)] += 1.0
        for b_idx in range(basis.shape[1]):
            conv = np.convolve(stim, basis[:, b_idx], mode="full")[:n_micro]
            cols.append(conv[sample_idx])
            names.append(f"{cond}{suffixes[b_idx]}")

    if confounds is not None:
        c_arr = np.asarray(confounds, dtype=np.float64)
        if c_arr.ndim == 1:
            c_arr = c_arr[:, None]
        if c_arr.shape[0] != n_scans:
            raise ValueError(f"Confound rows ({c_arr.shape[0]}) must match n_scans ({n_scans}).")
        for j in range(c_arr.shape[1]):
            cols.append(c_arr[:, j])
            names.append(confound_names[j] if confound_names else f"confound_{j + 1}")

    # Constant intercept column (matches SPM's final constant regressor).
    cols.append(np.ones(n_scans, dtype=np.float64))
    names.append("constant")
    return np.column_stack(cols), names
