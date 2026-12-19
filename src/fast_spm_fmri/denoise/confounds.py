"""Tissue confound extraction (WM/CSF mean & aCompCor) and end-to-end denoising."""

from pathlib import Path
import numpy as np

from ..io import load_nifti, save_nifti
from ..qc.motion import framewise_displacement, friston24, load_motion_parameters
from .temporal import denoise_bold, spm_highpass_basis


def erode_mask_3d(mask, iterations=1):
    """Pure-NumPy 6-connected 3D binary erosion without SciPy."""
    out = np.asarray(mask, dtype=bool).copy()
    if out.ndim != 3:
        raise ValueError("Expected 3D boolean mask.")
    for _ in range(int(iterations)):
        if min(out.shape) < 3:
            out.fill(False)
            break
        eroded = np.zeros_like(out)
        eroded[1:-1, 1:-1, 1:-1] = (
            out[1:-1, 1:-1, 1:-1]
            & out[:-2, 1:-1, 1:-1] & out[2:, 1:-1, 1:-1]
            & out[1:-1, :-2, 1:-1] & out[1:-1, 2:, 1:-1]
            & out[1:-1, 1:-1, :-2] & out[1:-1, 1:-1, 2:]
        )
        out = eroded
    return out


def resample_probability_to_grid(prob_vol, prob_affine, target_shape, target_affine):
    """Pure-NumPy trilinear resampling of a 3D tissue probability map into a target BOLD grid."""
    vol = np.asarray(prob_vol, dtype=np.float32)
    if vol.shape == tuple(target_shape) and np.allclose(prob_affine, target_affine, atol=1e-4):
        return vol
    mapping = np.linalg.solve(prob_affine, target_affine)
    nx, ny, nz = target_shape
    gx, gy, gz = np.meshgrid(np.arange(nx, dtype=np.float64),
                             np.arange(ny, dtype=np.float64),
                             np.arange(nz, dtype=np.float64), indexing="ij")
    x = mapping[0, 0] * gx + mapping[0, 1] * gy + mapping[0, 2] * gz + mapping[0, 3]
    y = mapping[1, 0] * gx + mapping[1, 1] * gy + mapping[1, 2] * gz + mapping[1, 3]
    z = mapping[2, 0] * gx + mapping[2, 1] * gy + mapping[2, 2] * gz + mapping[2, 3]
    sx, sy, sz = vol.shape
    in_bounds = (x >= 0) & (x <= sx - 1) & (y >= 0) & (y <= sy - 1) & (z >= 0) & (z <= sz - 1)
    xc = np.clip(x, 0, sx - 1)
    yc = np.clip(y, 0, sy - 1)
    zc = np.clip(z, 0, sz - 1)
    i0 = np.floor(xc).astype(np.intp)
    j0 = np.floor(yc).astype(np.intp)
    k0 = np.floor(zc).astype(np.intp)
    i1 = np.minimum(i0 + 1, sx - 1)
    j1 = np.minimum(j0 + 1, sy - 1)
    k1 = np.minimum(k0 + 1, sz - 1)
    fx = (xc - i0).astype(np.float32)
    fy = (yc - j0).astype(np.float32)
    fz = (zc - k0).astype(np.float32)
    c00 = vol[i0, j0, k0] * (1.0 - fx) + vol[i1, j0, k0] * fx
    c01 = vol[i0, j0, k1] * (1.0 - fx) + vol[i1, j0, k1] * fx
    c10 = vol[i0, j1, k0] * (1.0 - fx) + vol[i1, j1, k0] * fx
    c11 = vol[i0, j1, k1] * (1.0 - fx) + vol[i1, j1, k1] * fx
    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy
    out = c0 * (1.0 - fz) + c1 * fz
    out[~in_bounds] = 0.0
    return out.astype(np.float32, copy=False)


def extract_tissue_signals(bold_data, tissue_mask, *, n_components=5):
    """Extract mean signal and top aCompCor SVD components from a binary 3D tissue mask."""
    data = np.asarray(bold_data, dtype=np.float64)
    mask = np.asarray(tissue_mask, dtype=bool)
    if mask.shape != data.shape[:3]:
        raise ValueError(f"Tissue mask shape {mask.shape} does not match BOLD shape {data.shape[:3]}.")
    n_frames = data.shape[3]
    series = data[mask]  # (V, T)
    if series.shape[0] == 0:
        return np.zeros(n_frames, dtype=np.float64), np.empty((n_frames, 0), dtype=np.float64)
    valid = np.all(np.isfinite(series), axis=1) & (np.std(series, axis=1) > 0)
    series = series[valid]
    if series.shape[0] == 0:
        return np.zeros(n_frames, dtype=np.float64), np.empty((n_frames, 0), dtype=np.float64)

    mean_sig = series.mean(axis=0)
    k = min(int(n_components), n_frames - 1, series.shape[0])
    if k <= 0:
        return mean_sig, np.empty((n_frames, 0), dtype=np.float64)
    # Standardize each voxel before SVD (aCompCor convention).
    centered = series - series.mean(axis=1, keepdims=True)
    std = centered.std(axis=1, keepdims=True)
    standardized = centered / np.where(std > 0, std, 1.0)
    # SVD on (T, V) -> left singular vectors U[:, :k] are temporal components.
    u, _, _ = np.linalg.svd(standardized.T, full_matrices=False)
    return mean_sig, u[:, :k]


def build_confounds(bold_data, *, tr_seconds, motion=None, motion_model="friston24",
                    wm_mask=None, csf_mask=None, acompcor_components=5,
                    global_mask=None, highpass_cutoff=128.0, scrub_fd_threshold=None,
                    radius_mm=50.0):
    """Assemble a named confound matrix (T, P) for nuisance regression."""
    n_frames = bold_data.shape[3]
    cols = []
    names = []

    if motion is not None:
        m = np.asarray(motion, dtype=np.float64)
        if motion_model == "friston24":
            f24 = friston24(m)
            base_names = ["tx", "ty", "tz", "rx", "ry", "rz"]
            cols.append(f24)
            names.extend(
                [f"mot_{b}" for b in base_names]
                + [f"mot_{b}_lag1" for b in base_names]
                + [f"mot_{b}_sq" for b in base_names]
                + [f"mot_{b}_lag1_sq" for b in base_names]
            )
        elif motion_model == "6p":
            cols.append(m)
            names.extend([f"mot_{b}" for b in ("tx", "ty", "tz", "rx", "ry", "rz")])
        elif motion_model != "none":
            raise ValueError("motion_model must be 'friston24', '6p', or 'none'.")

        if scrub_fd_threshold is not None and scrub_fd_threshold > 0:
            fd = framewise_displacement(m, radius_mm=radius_mm)
            bad = np.flatnonzero(fd > scrub_fd_threshold)
            for idx in bad:
                spike = np.zeros((n_frames, 1), dtype=np.float64)
                spike[idx, 0] = 1.0
                cols.append(spike)
                names.append(f"scrub_frame_{int(idx)}")

    for label, tmask in (("wm", wm_mask), ("csf", csf_mask)):
        if tmask is not None and np.any(tmask):
            mean_s, comps = extract_tissue_signals(bold_data, tmask, n_components=acompcor_components)
            cols.append(mean_s[:, None])
            names.append(f"{label}_mean")
            for k in range(comps.shape[1]):
                cols.append(comps[:, k:k + 1])
                names.append(f"{label}_comp_{k + 1}")

    if global_mask is not None and np.any(global_mask):
        gs, _ = extract_tissue_signals(bold_data, global_mask, n_components=0)
        cols.append(gs[:, None])
        names.append("global_signal")

    if highpass_cutoff is not None and highpass_cutoff > 0:
        dct = spm_highpass_basis(n_frames, tr_seconds, highpass_cutoff)
        if dct.shape[1] > 0:
            cols.append(dct)
            names.extend([f"dct_{k + 1:02d}" for k in range(dct.shape[1])])

    if not cols:
        return np.empty((n_frames, 0), dtype=np.float64), []
    return np.hstack(cols), names


def write_confounds_tsv(path, matrix, names):
    """Save confound regressors to a BIDS-style TSV file."""
    lines = ["\t".join(names)]
    for row in matrix:
        lines.append("\t".join(f"{float(v):.8g}" for v in row))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def denoise_run(run_dir, *, output_path=None, bold_path=None, motion_path=None,
                wm_path=None, csf_path=None, mask_path=None, tr_seconds=None,
                motion_model="friston24", acompcor_components=5, prob_threshold=0.9,
                erode_iterations=1, include_global=False, highpass_cutoff=128.0,
                bandpass=(0.01, 0.08), scrub_fd_threshold=None):
    """Run nuisance regression and temporal filtering on a preprocessed fMRI directory."""
    run_dir = Path(run_dir)
    if bold_path is None:
        for candidate in ("rbold.nii", "swrbold.nii", "wrbold.nii"):
            if (run_dir / candidate).is_file():
                bold_path = run_dir / candidate
                break
    if bold_path is None:
        raise FileNotFoundError(f"No preprocessed BOLD image found in {run_dir}.")

    bold_img = load_nifti(bold_path)
    bold_data = bold_img.frames(dtype=np.float32)
    tr = float(tr_seconds) if tr_seconds is not None else bold_img.tr_seconds
    if tr is None or tr <= 0:
        raise ValueError("TR could not be inferred from NIfTI header; supply tr_seconds explicitly.")

    motion = None
    rp_file = Path(motion_path) if motion_path is not None else run_dir / "rp_bold.txt"
    if rp_file.is_file():
        motion = load_motion_parameters(rp_file)

    mask = None
    if mask_path is not None:
        mask = load_nifti(mask_path).frame() > 0
    elif (run_dir / "mask_bold.nii").is_file():
        m_img = load_nifti(run_dir / "mask_bold.nii")
        if m_img.shape[:3] == bold_img.shape[:3]:
            mask = m_img.frame() > 0

    def _load_tissue_mask(explicit, pattern):
        path = Path(explicit) if explicit is not None else None
        if path is None:
            matches = sorted(run_dir.glob(pattern))
            path = matches[0] if matches else None
        if path is None or not path.is_file():
            return None
        img = load_nifti(path)
        prob = resample_probability_to_grid(img.frame(dtype=np.float32), img.affine,
                                            bold_img.shape[:3], bold_img.affine)
        tmask = prob >= prob_threshold
        if erode_iterations > 0:
            eroded = erode_mask_3d(tmask, iterations=erode_iterations)
            if np.count_nonzero(eroded) >= max(10, acompcor_components + 1):
                tmask = eroded
        return tmask

    wm_mask = _load_tissue_mask(wm_path, "c2*.nii")
    csf_mask = _load_tissue_mask(csf_path, "c3*.nii")
    global_mask = (mask if mask is not None else np.any(bold_data != 0, axis=3)) if include_global else None

    confounds, names = build_confounds(
        bold_data, tr_seconds=tr, motion=motion, motion_model=motion_model,
        wm_mask=wm_mask, csf_mask=csf_mask, acompcor_components=acompcor_components,
        global_mask=global_mask, highpass_cutoff=highpass_cutoff,
        scrub_fd_threshold=scrub_fd_threshold,
    )

    cleaned = denoise_bold(bold_data, confounds, tr, bandpass=bandpass, mask=mask,
                           preserve_mean=True, out_dtype=np.float32)

    out_file = Path(output_path) if output_path is not None else run_dir / f"d{Path(bold_path).name}"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    save_nifti(out_file, cleaned, affine=bold_img.affine, like=bold_img,
               dtype=np.float32, space_code=2)
    if names:
        write_confounds_tsv(out_file.parent / "confounds.tsv", confounds, names)
    return out_file
