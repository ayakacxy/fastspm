"""SPM 26.10.01-aligned AR(1) ReML pre-whitening, GLM estimation, and T/F contrast maps."""

from dataclasses import dataclass
import json
import math
import operator
from pathlib import Path

import numpy as np

from ..denoise.temporal import spm_highpass_basis, spm_highpass_filter
from ..io import load_nifti, save_nifti
from ..qc.motion import load_motion_parameters
from ..stats.group import regularized_incomplete_beta
from .design import build_design_matrix, load_bids_events


@dataclass
class GLMFit:
    """First-level GLM estimation outputs in SPM convention."""

    betas: np.ndarray            # (X, Y, Z, P)
    resms: np.ndarray            # (X, Y, Z)
    mask: np.ndarray             # (X, Y, Z) bool
    design: np.ndarray           # (T, P) original design
    filtered_design: np.ndarray  # (T, P) W @ K @ X
    whitening: np.ndarray        # (T, T) W
    erdf: float                  # effective residual degrees of freedom
    regressor_names: list[str]
    reml_h: np.ndarray | None


@dataclass
class ContrastResult:
    """Linear T or F contrast maps."""

    kind: str
    contrast: np.ndarray
    effect: np.ndarray   # con (T) or ess (F)
    stat: np.ndarray     # spmT or spmF
    df: tuple[float, float]


def _spm_ar_matrix(a, n):
    """Build Toeplitz AR(1) autocorrelation matrix matching spm_Q.m."""
    p_mat = np.eye(n, dtype=np.float64)
    if n > 1:
        p_mat[np.arange(1, n), np.arange(n - 1)] = -float(a)
    k_mat = np.linalg.inv(p_mat)
    k_mat[np.abs(k_mat) <= 1e-4] = 0.0
    col = (k_mat @ k_mat.T)[:, 0]
    idx = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    return col[idx]


def spm_ar_covariance(n_scans, a=0.2, *, session_lengths=None):
    """Return SPM AR(1) covariance basis [Q1, Q2] matching spm_Ce.m('ar', n, a).

    When ``session_lengths`` is provided, builds block-diagonal covariance components
    with zero cross-session correlation (matching SPM multi-session ``spm_Ce.m``).
    """
    if session_lengths is None:
        eps = 1e-6
        q0 = _spm_ar_matrix(a, n_scans)
        dq = (_spm_ar_matrix(a + eps, n_scans) - _spm_ar_matrix(a - eps, n_scans)) / (2.0 * eps)
        return [q0 - dq * a, q0 + dq * a]

    total = sum(int(s) for s in session_lengths)
    if total != int(n_scans):
        raise ValueError(f"Sum of session_lengths ({total}) != n_scans ({n_scans}).")
    q1_full = np.zeros((total, total), dtype=np.float64)
    q2_full = np.zeros((total, total), dtype=np.float64)
    off = 0
    for s_len in session_lengths:
        s = int(s_len)
        b1, b2 = spm_ar_covariance(s, a=a)
        q1_full[off:off + s, off:off + s] = b1
        q2_full[off:off + s, off:off + s] = b2
        off += s
    return [q1_full, q2_full]


def spm_reml(yy, design, components, n_voxels, *, max_iter=32):
    """Restricted Maximum Likelihood covariance estimation matching spm_reml.m."""
    n = components[0].shape[0]
    m = len(components)
    # Orthonormalize design X (matches spm_svd(X, 0))
    if design.size:
        u, s, _ = np.linalg.svd(design, full_matrices=False)
        tol = max(design.shape) * np.finfo(np.float64).eps * (s[0] if s.size else 1.0)
        x = u[:, s > tol]
    else:
        x = np.empty((n, 0), dtype=np.float64)

    h = np.array([1.0 if np.any(np.diag(q)) else 0.0 for q in components], dtype=np.float64)
    h_prior_prec = 1e-8 * np.eye(m, dtype=np.float64)
    eye_n = np.eye(n, dtype=np.float64)
    df_prev = np.inf
    reg = 4.0

    for _ in range(max_iter):
        c_mat = sum(hi * qi for hi, qi in zip(h, components))
        # Guard positive definiteness
        eigvals = np.linalg.eigvalsh(c_mat)
        if eigvals[0] <= 1e-12:
            c_mat = c_mat + (1e-6 - eigvals[0]) * eye_n
        ic = np.linalg.inv(c_mat)
        icx = ic @ x
        if x.shape[1] > 0:
            cq = np.linalg.inv(x.T @ icx)
            p_mat = ic - icx @ cq @ icx.T
        else:
            p_mat = ic
        u_mat = eye_n - (p_mat @ yy) / float(n_voxels)
        pq = [p_mat @ q for q in components]
        df_dh = np.array([-0.5 * n_voxels * np.sum(pq[i] * u_mat.T) for i in range(m)], dtype=np.float64)
        df_dhh = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            for j in range(i, m):
                val = -0.5 * n_voxels * np.sum(pq[i] * pq[j].T)
                df_dhh[i, j] = df_dhh[j, i] = val
        df_dh -= h_prior_prec @ h
        df_dhh -= h_prior_prec

        # Damped Fisher scoring step (mirrors spm_dx damping)
        step = np.linalg.solve(-df_dhh + np.exp(-reg) * np.eye(m), df_dh)
        h = h + step
        pf = float(df_dh @ step)
        if pf > df_prev:
            reg = max(reg - 1.0, -8.0)
        else:
            reg = min(reg + 0.25, 8.0)
        df_prev = pf
        if abs(pf) < 1e-1:
            break

    v_mat = sum(hi * qi for hi, qi in zip(h, components))
    # Normalize trace(V) = n_scans (matches spm_spm.m scaling of V)
    v_mat = v_mat * (n / np.trace(v_mat))
    return v_mat, h


def _whitening_matrix(v_mat):
    """Return symmetric inverse square root W = V^(-1/2) matching spm_sqrtm(inv(V))."""
    eigvals, eigvecs = np.linalg.eigh(0.5 * (v_mat + v_mat.T))
    eigvals = np.maximum(eigvals, 1e-12)
    return (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T


def _f_sf(f_vals, df1, df2):
    """Upper-tail F survival function P(F > f) via regularized incomplete beta."""
    f = np.maximum(np.asarray(f_vals, dtype=np.float64), 0.0)
    x = df2 / (df2 + df1 * f)
    return regularized_incomplete_beta(0.5 * df2, 0.5 * df1, x)


def fit_first_level_glm(bold_data, design, *, tr_seconds, regressor_names=None,
                        highpass_cutoff=128.0, ar1=True, mask=None,
                        session_lengths=None, extra_hp_dof=0):
    """Fit an SPM 26.10.01-aligned first-level GLM to 4D (X, Y, Z, T) BOLD data."""
    data = np.asarray(bold_data, dtype=np.float64)
    if data.ndim != 4 or data.shape[3] < 2:
        raise ValueError("Expected 4D (X, Y, Z, T) BOLD array.")
    n_scans = data.shape[3]
    x_raw = np.asarray(design, dtype=np.float64)
    if x_raw.ndim != 2 or x_raw.shape[0] != n_scans:
        raise ValueError(f"Design matrix shape {x_raw.shape} does not match n_scans={n_scans}.")
    n_reg = x_raw.shape[1]
    names = list(regressor_names) if regressor_names is not None else [f"reg_{i + 1}" for i in range(n_reg)]

    finite = np.all(np.isfinite(data), axis=3)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != data.shape[:3]:
            raise ValueError(f"Mask shape {m.shape} does not match BOLD spatial shape {data.shape[:3]}.")
        active = finite & m
    else:
        active = finite & (np.std(data, axis=3) > 0.0)

    n_vox = int(np.count_nonzero(active))
    if n_vox == 0:
        raise ValueError("No valid voxels available inside the GLM mask.")

    y_raw = np.ascontiguousarray(data[active].T)  # (T, V)
    x0_hp = (
        spm_highpass_basis(n_scans, tr_seconds, highpass_cutoff)
        if (highpass_cutoff is not None and highpass_cutoff > 0)
        else np.empty((n_scans, 0), dtype=np.float64)
    )
    n_hp = x0_hp.shape[1]

    # First-pass high-pass filter K*Y and K*X
    ky = (y_raw - x0_hp @ (x0_hp.T @ y_raw)) if n_hp > 0 else y_raw.copy()
    kx = (x_raw - x0_hp @ (x0_hp.T @ x_raw)) if n_hp > 0 else x_raw

    reml_h = None
    if ar1:
        # Match spm_est_non_sphericity.m: 1st-pass OLS -> F-threshold (p < 0.001) ->
        # spatially whitened raw Y*Y' -> spm_reml with [X, K.X0].
        pinv_kx = np.linalg.pinv(kx)
        beta0 = pinv_kx @ ky
        # Compute residual SS in-place on a copy of ky? Even better: compute omnibus ESS via
        # orthonormal projector Q_eff (tiny P x V matmul) without allocating a full (T, V) res_null!
        const_cols = np.all(np.isclose(x_raw, x_raw[0:1, :], atol=1e-12), axis=0)
        interest = ~const_cols
        ess = None
        df_eff = 0
        if np.any(interest):
            x_null = kx[:, const_cols] if np.any(const_cols) else np.empty((n_scans, 0))
            if x_null.shape[1] > 0:
                q_null, _ = np.linalg.qr(x_null, mode="reduced")
                x_int_orth = kx[:, interest] - q_null @ (q_null.T @ kx[:, interest])
            else:
                x_int_orth = kx[:, interest]
            u_e, s_e, _ = np.linalg.svd(x_int_orth, full_matrices=False)
            tol_e = max(x_int_orth.shape) * np.finfo(np.float64).eps * (s_e[0] if s_e.size else 1.0)
            q_eff = u_e[:, s_e > tol_e]
            df_eff = q_eff.shape[1]
            if df_eff >= 1:
                proj = q_eff.T @ ky  # (df_eff, V) — tiny!
                ess = np.sum(proj * proj, axis=0)

        # In-place residual computation on ky (no extra (T, V) allocation)
        ky -= kx @ beta0
        res_ss0 = np.einsum("ij,ij->j", ky, ky)
        del ky
        rank_kx = int(np.linalg.matrix_rank(kx))
        df_res0 = max(n_scans - rank_kx - n_hp, 1)
        res_var = res_ss0 / float(df_res0)
        valid_v = res_var > 1e-12

        sel = valid_v.copy()
        if ess is not None and df_eff >= 1 and np.any(valid_v):
            f_stat = (ess[valid_v] / float(df_eff)) / res_var[valid_v]
            sig = _f_sf(f_stat, float(df_eff), float(df_res0)) < 0.001
            if int(np.count_nonzero(sig)) >= 16:
                sel_idx = np.flatnonzero(valid_v)[sig]
                sel = np.zeros_like(valid_v)
                sel[sel_idx] = True

        if np.any(sel):
            y_norm = y_raw[:, sel] / np.sqrt(res_var[sel])[None, :]
            yy = y_norm @ y_norm.T
            del y_norm
            x_reml = np.hstack([x_raw, x0_hp]) if n_hp > 0 else x_raw
            q_basis = spm_ar_covariance(n_scans, a=0.2, session_lengths=session_lengths)
            v_mat, reml_h = spm_reml(yy, x_reml, q_basis, int(np.count_nonzero(sel)))
            w_mat = _whitening_matrix(v_mat)
        else:
            w_mat = np.eye(n_scans, dtype=np.float64)
    else:
        del ky
        w_mat = np.eye(n_scans, dtype=np.float64)

    # Fuse K * W into a single (T, T) operator so K * W * Y is a single BLAS DGEMM
    kw = (w_mat - x0_hp @ (x0_hp.T @ w_mat)) if n_hp > 0 else w_mat
    kwx = kw @ x_raw
    kwy = kw @ y_raw
    del y_raw

    pinv_kwx = np.linalg.pinv(kwx)
    beta_mat = pinv_kwx @ kwy  # (P, V)
    # In-place residual on kwy
    kwy -= kwx @ beta_mat
    res_ss = np.einsum("ij,ij->j", kwy, kwy)
    del kwy

    # Effective residual degrees of freedom accounting for K and W
    k_proj = np.eye(n_scans, dtype=np.float64) - (x0_hp @ x0_hp.T if n_hp > 0 else 0.0)
    r_mat = (np.eye(n_scans, dtype=np.float64) - kwx @ pinv_kwx) @ k_proj
    tr_r = float(np.trace(r_mat))
    tr_rr = float(np.sum(r_mat * r_mat.T))
    erdf = (tr_r * tr_r / tr_rr) if tr_rr > 0 else float(max(n_scans - np.linalg.matrix_rank(kwx) - n_hp, 1))
    if extra_hp_dof > 0:
        erdf = max(erdf - float(extra_hp_dof), 1.0)
    resms_vec = res_ss / erdf

    betas = np.full((*data.shape[:3], n_reg), np.nan, dtype=np.float32)
    resms = np.full(data.shape[:3], np.nan, dtype=np.float32)
    betas[active] = beta_mat.T.astype(np.float32)
    resms[active] = resms_vec.astype(np.float32)
    return GLMFit(betas, resms, active, x_raw, kwx, w_mat, erdf, names, reml_h)


def compute_contrast(fit: GLMFit, contrast, *, kind="T"):
    """Compute SPM-style T or F contrast maps from a fitted GLMFit."""
    c = np.asarray(contrast, dtype=np.float64)
    n_reg = fit.design.shape[1]
    if kind.upper() == "T":
        c = c.ravel()
        if c.size > n_reg:
            raise ValueError(f"T-contrast length {c.size} exceeds regressor count {n_reg}.")
        if c.size < n_reg:
            # Right-pad with zeros matching SPM contrast specification convention
            c = np.pad(c, (0, n_reg - c.size), mode="constant")
        xtx_inv = np.linalg.pinv(fit.filtered_design.T @ fit.filtered_design)
        var_scale = float(c @ xtx_inv @ c)
        if var_scale <= 0:
            raise ValueError("Contrast is not estimable (nonpositive variance scale).")
        betas = fit.betas[fit.mask].astype(np.float64)  # (V, P)
        resms = fit.resms[fit.mask].astype(np.float64)
        con_vec = betas @ c
        se = np.sqrt(np.maximum(resms * var_scale, 0.0))
        t_vec = np.where(se > 0, con_vec / se, 0.0)
        con_map = np.full(fit.mask.shape, np.nan, dtype=np.float32)
        t_map = np.full(fit.mask.shape, np.nan, dtype=np.float32)
        con_map[fit.mask] = con_vec.astype(np.float32)
        t_map[fit.mask] = t_vec.astype(np.float32)
        return ContrastResult("T", c, con_map, t_map, (1.0, fit.erdf))

    if kind.upper() == "F":
        if c.ndim == 1:
            c = c[None, :]
        if c.shape[1] != n_reg:
            raise ValueError(f"F-contrast columns ({c.shape[1]}) must match regressor count {n_reg}.")
        xtx_inv = np.linalg.pinv(fit.filtered_design.T @ fit.filtered_design)
        c_cov = c @ xtx_inv @ c.T
        rank = float(np.linalg.matrix_rank(c_cov))
        if rank < 1:
            raise ValueError("F-contrast has zero rank.")
        c_cov_inv = np.linalg.pinv(c_cov)
        betas = fit.betas[fit.mask].astype(np.float64)
        resms = fit.resms[fit.mask].astype(np.float64)
        cb = betas @ c.T  # (V, K)
        ess_vec = np.sum((cb @ c_cov_inv) * cb, axis=1)
        denom = rank * resms
        f_vec = np.where(denom > 0, ess_vec / denom, 0.0)
        ess_map = np.full(fit.mask.shape, np.nan, dtype=np.float32)
        f_map = np.full(fit.mask.shape, np.nan, dtype=np.float32)
        ess_map[fit.mask] = ess_vec.astype(np.float32)
        f_map[fit.mask] = f_vec.astype(np.float32)
        return ContrastResult("F", c, ess_map, f_map, (rank, fit.erdf))

    raise ValueError("Contrast kind must be 'T' or 'F'.")


def _resolve_onset_shift(tr_seconds, dropped_first=0, onset_shift_seconds=None):
    """Resolve event onset shift in seconds from either dropped_first or explicit offset."""
    dropped = operator.index(dropped_first)
    if dropped < 0:
        raise ValueError(f"dropped_first must be a non-negative integer, got {dropped}.")
    if dropped > 0 and onset_shift_seconds is not None:
        raise ValueError("Specify either dropped_first or onset_shift_seconds, not both.")
    if onset_shift_seconds is not None:
        shift = float(onset_shift_seconds)
        if not math.isfinite(shift):
            raise ValueError(f"onset_shift_seconds must be finite, got {onset_shift_seconds!r}.")
        return shift
    return float(dropped) * float(tr_seconds)


def run_glm(bold_path, events_path, output_dir, *, tr_seconds=None, motion_path=None,
            mask_path=None, highpass_cutoff=128.0, derivatives=0, ar1=True,
            contrasts=None, dropped_first=0, onset_shift_seconds=None):
    """Run SPM-aligned first-level GLM from files and write beta, ResMS, con and spmT maps."""
    bold_img = load_nifti(bold_path)
    bold_data = bold_img.frames(dtype=np.float64)
    tr = float(tr_seconds) if tr_seconds is not None else bold_img.tr_seconds
    if tr is None or tr <= 0:
        raise ValueError("TR must be provided or present in the BOLD NIfTI header.")
    shift_sec = _resolve_onset_shift(tr, dropped_first=dropped_first, onset_shift_seconds=onset_shift_seconds)
    events = load_bids_events(events_path, onset_shift_seconds=shift_sec)

    confounds = None
    confound_names = None
    if motion_path is not None:
        confounds = load_motion_parameters(motion_path)
        confound_names = ["tx", "ty", "tz", "rx", "ry", "rz"]

    mask = load_nifti(mask_path).frame() > 0 if mask_path is not None else None
    design, names = build_design_matrix(
        bold_data.shape[3], tr, events, derivatives=derivatives,
        confounds=confounds, confound_names=confound_names,
    )
    fit = fit_first_level_glm(
        bold_data, design, tr_seconds=tr, regressor_names=names,
        highpass_cutoff=highpass_cutoff, ar1=ar1, mask=mask,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(fit.betas.shape[-1]):
        save_nifti(out / f"beta_{i + 1:04d}.nii", fit.betas[..., i], affine=bold_img.affine,
                   like=bold_img, dtype=np.float32, space_code=2)
    save_nifti(out / "ResMS.nii", fit.resms, affine=bold_img.affine,
               like=bold_img, dtype=np.float32, space_code=2)

    contrast_meta = []
    for idx, spec in enumerate(contrasts or [], 1):
        name, vec, kind = spec["name"], spec["weights"], spec.get("kind", "T")
        res = compute_contrast(fit, vec, kind=kind)
        if res.kind == "T":
            save_nifti(out / f"con_{idx:04d}.nii", res.effect, affine=bold_img.affine,
                       like=bold_img, dtype=np.float32, space_code=2)
            save_nifti(out / f"spmT_{idx:04d}.nii", res.stat, affine=bold_img.affine,
                       like=bold_img, dtype=np.float32, space_code=2)
        else:
            save_nifti(out / f"ess_{idx:04d}.nii", res.effect, affine=bold_img.affine,
                       like=bold_img, dtype=np.float32, space_code=2)
            save_nifti(out / f"spmF_{idx:04d}.nii", res.stat, affine=bold_img.affine,
                       like=bold_img, dtype=np.float32, space_code=2)
        contrast_meta.append({"index": idx, "name": name, "kind": res.kind, "df": list(res.df)})

    summary = {
        "n_scans": int(bold_data.shape[3]),
        "tr_seconds": tr,
        "onset_shift_seconds": float(shift_sec),
        "highpass_cutoff_seconds": highpass_cutoff,
        "ar1_reml": bool(ar1),
        "reml_h": fit.reml_h.tolist() if fit.reml_h is not None else None,
        "erdf": fit.erdf,
        "voxels": int(np.count_nonzero(fit.mask)),
        "regressors": fit.regressor_names,
        "contrasts": contrast_meta,
    }
    (out / "glm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return out


def run_glm_multisession(bold_paths, events_paths, output_dir, *, tr_seconds=None,
                         motion_paths=None, mask_path=None, highpass_cutoff=128.0,
                         derivatives=0, ar1=True, contrasts=None,
                         dropped_first=0, onset_shift_seconds=None):
    """Run SPM-style block-diagonal multi-session first-level GLM across multiple runs.

    Each session receives its own events, optional motion confounds, session intercept,
    and independent SPM DCT high-pass filter (no temporal filtering across run boundaries).
    """
    bold_paths = [Path(p) for p in bold_paths]
    events_paths = [Path(p) for p in events_paths]
    if not bold_paths or len(bold_paths) != len(events_paths):
        raise ValueError("Provide matching non-empty lists of bold_paths and events_paths.")
    if len(bold_paths) == 1:
        mpath = motion_paths[0] if motion_paths else None
        return run_glm(bold_paths[0], events_paths[0], output_dir, tr_seconds=tr_seconds,
                       motion_path=mpath, mask_path=mask_path, highpass_cutoff=highpass_cutoff,
                       derivatives=derivatives, ar1=ar1, contrasts=contrasts,
                       dropped_first=dropped_first, onset_shift_seconds=onset_shift_seconds)

    motion_list = list(motion_paths) if motion_paths is not None else [None] * len(bold_paths)
    if len(motion_list) != len(bold_paths):
        raise ValueError("motion_paths length must match bold_paths.")

    ref_img = None
    filtered_y_blocks = []
    design_blocks = []
    filtered_design_blocks = []
    all_names = []
    session_lengths = []
    session_shifts = []
    tr_resolved = None

    for idx, (bpath, epath, mpath) in enumerate(zip(bold_paths, events_paths, motion_list), start=1):
        bimg = load_nifti(bpath)
        if ref_img is None:
            ref_img = bimg
        elif bimg.shape[:3] != ref_img.shape[:3]:
            raise ValueError(f"Session {idx} spatial shape {bimg.shape[:3]} != {ref_img.shape[:3]}.")
        tr = float(tr_seconds) if tr_seconds is not None else bimg.tr_seconds
        if tr is None or tr <= 0:
            raise ValueError(f"TR unavailable for session {idx}.")
        tr_resolved = tr

        bdata = bimg.frames(dtype=np.float64)
        t_s = bdata.shape[3]
        session_lengths.append(t_s)
        shift_sec = _resolve_onset_shift(tr, dropped_first=dropped_first, onset_shift_seconds=onset_shift_seconds)
        session_shifts.append(float(shift_sec))
        events = load_bids_events(epath, onset_shift_seconds=shift_sec)
        confounds = load_motion_parameters(mpath) if mpath is not None else None
        cnames = ["tx", "ty", "tz", "rx", "ry", "rz"] if confounds is not None else None

        x_s, names_s = build_design_matrix(
            t_s, tr, events, derivatives=derivatives, confounds=confounds, confound_names=cnames,
        )
        # Filter each session independently (strictly no filtering across session boundaries)
        if highpass_cutoff is not None and highpass_cutoff > 0:
            x_filt = spm_highpass_filter(x_s, tr, cutoff_seconds=highpass_cutoff)
            y_2d = bdata.reshape(-1, t_s).T
            y_filt = spm_highpass_filter(y_2d, tr, cutoff_seconds=highpass_cutoff).T.reshape(bdata.shape)
        else:
            x_filt = x_s.copy()
            y_filt = bdata
        filtered_y_blocks.append(y_filt)
        design_blocks.append(x_s)
        filtered_design_blocks.append(x_filt)
        all_names.extend([f"Sn({idx}) {nm}" for nm in names_s])

    # Assemble block-diagonal multi-session design matrix
    total_t = sum(session_lengths)
    total_p = sum(x.shape[1] for x in design_blocks)
    x_full = np.zeros((total_t, total_p), dtype=np.float64)
    x_filt_full = np.zeros((total_t, total_p), dtype=np.float64)
    row_off = 0
    col_off = 0
    for x_s, xf_s in zip(design_blocks, filtered_design_blocks):
        r, c = x_s.shape
        x_full[row_off:row_off + r, col_off:col_off + c] = x_s
        x_filt_full[row_off:row_off + r, col_off:col_off + c] = xf_s
        row_off += r
        col_off += c

    # Track per-session DCT high-pass DOF so multi-session erdf matches SPM
    total_hp_dof = 0
    for s_len in session_lengths:
        if highpass_cutoff is not None and highpass_cutoff > 0:
            total_hp_dof += spm_highpass_basis(s_len, tr_resolved, highpass_cutoff).shape[1]

    y_concat = np.concatenate(filtered_y_blocks, axis=3)
    mask = load_nifti(mask_path).frame() > 0 if mask_path is not None else None
    # High-pass already applied per session; AR(1) uses block-diagonal per-session covariance.
    fit = fit_first_level_glm(
        y_concat, x_filt_full, tr_seconds=tr_resolved, regressor_names=all_names,
        highpass_cutoff=None, ar1=ar1, mask=mask,
        session_lengths=session_lengths, extra_hp_dof=total_hp_dof,
    )
    fit.design = x_full

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(fit.betas.shape[-1]):
        save_nifti(out / f"beta_{i + 1:04d}.nii", fit.betas[..., i], affine=ref_img.affine,
                   like=ref_img, dtype=np.float32, space_code=2)
    save_nifti(out / "ResMS.nii", fit.resms, affine=ref_img.affine,
               like=ref_img, dtype=np.float32, space_code=2)

    contrast_meta = []
    for idx, spec in enumerate(contrasts or [], 1):
        name, vec, kind = spec["name"], spec["weights"], spec.get("kind", "T")
        res = compute_contrast(fit, vec, kind=kind)
        if res.kind == "T":
            save_nifti(out / f"con_{idx:04d}.nii", res.effect, affine=ref_img.affine,
                       like=ref_img, dtype=np.float32, space_code=2)
            save_nifti(out / f"spmT_{idx:04d}.nii", res.stat, affine=ref_img.affine,
                       like=ref_img, dtype=np.float32, space_code=2)
        else:
            save_nifti(out / f"ess_{idx:04d}.nii", res.effect, affine=ref_img.affine,
                       like=ref_img, dtype=np.float32, space_code=2)
            save_nifti(out / f"spmF_{idx:04d}.nii", res.stat, affine=ref_img.affine,
                       like=ref_img, dtype=np.float32, space_code=2)
        contrast_meta.append({"index": idx, "name": name, "kind": res.kind, "df": list(res.df)})

    shift_summary = session_shifts[0] if len(set(session_shifts)) == 1 else session_shifts
    summary = {
        "sessions": len(bold_paths),
        "session_scans": session_lengths,
        "n_scans": int(total_t),
        "tr_seconds": tr_resolved,
        "onset_shift_seconds": shift_summary,
        "highpass_cutoff_seconds": highpass_cutoff,
        "ar1_reml": bool(ar1),
        "erdf": fit.erdf,
        "voxels": int(np.count_nonzero(fit.mask)),
        "regressors": fit.regressor_names,
        "contrasts": contrast_meta,
    }
    (out / "glm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return out
