"""Unit tests for SPM DCT high-pass filtering, confound extraction, regression, and bandpass filtering."""

import numpy as np

from fast_spm_fmri.denoise import (
    bandpass_filter,
    build_confounds,
    denoise_run,
    erode_mask_3d,
    extract_tissue_signals,
    regress_confounds,
    spm_dctmtx,
    spm_highpass_basis,
    spm_highpass_filter,
)
from fast_spm_fmri.io import load_nifti, save_nifti


def test_spm_dctmtx_orthonormal_and_filter_matches_formula():
    n = 120
    c = spm_dctmtx(n, 10)
    np.testing.assert_allclose(c.T @ c, np.eye(10), atol=1e-13)
    np.testing.assert_allclose(c[:, 0], np.full(n, 1.0 / np.sqrt(n)), atol=1e-14)

    # For N=152, TR=2.0, HParam=128: fix(2*304/128 + 1) = 5 -> 4 drift columns
    x0 = spm_highpass_basis(152, 2.0, 128.0)
    assert x0.shape == (152, 4)
    np.testing.assert_allclose(x0.T @ x0, np.eye(4), atol=1e-13)
    # Slow drift inside span(X0) should be completely removed by spm_highpass_filter
    drift = 3.5 * x0[:, 0] - 2.1 * x0[:, 2] + 10.0
    filtered = spm_highpass_filter(drift, 2.0, 128.0)
    np.testing.assert_allclose(filtered, np.full(152, 10.0), atol=1e-12)


def test_regress_confounds_and_bandpass_recover_target_signal():
    n_frames = 200
    tr = 2.0
    t = np.arange(n_frames, dtype=np.float64) * tr

    # Target resting-state signal at 0.04 Hz (exact integer cycles over 400 s -> orthogonal to other harmonics)
    target = 2.0 * np.sin(2.0 * np.pi * 0.04 * t)
    # Out-of-band high-frequency noise at 0.20 Hz + low-frequency harmonic drift + orthogonal confound
    high_noise = 5.0 * np.sin(2.0 * np.pi * 0.20 * t)
    drift = 4.0 * np.cos(2.0 * np.pi * 0.0025 * t)
    confound = np.cos(2.0 * np.pi * 0.04 * t)

    bold = np.zeros((3, 3, 3, n_frames), dtype=np.float64)
    bold[...] = 100.0 + target + high_noise + drift + 3.0 * confound

    regressed = regress_confounds(bold, np.column_stack((confound, drift)), preserve_mean=True)
    # Drift and confound removed; high_noise and target remain
    expected_after_reg = 100.0 + target + high_noise
    np.testing.assert_allclose(regressed[1, 1, 1], expected_after_reg, atol=1e-10)

    filtered = bandpass_filter(regressed, tr, low_hz=0.01, high_hz=0.08, preserve_mean=True)
    np.testing.assert_allclose(filtered[1, 1, 1], 100.0 + target, atol=1e-10)


def test_erode_and_acompcor_extract_shared_noise():
    mask = np.zeros((7, 7, 7), dtype=bool)
    mask[1:6, 1:6, 1:6] = True
    eroded = erode_mask_3d(mask, iterations=1)
    assert np.count_nonzero(eroded) == 27
    assert eroded[2:5, 2:5, 2:5].all()

    rng = np.random.default_rng(3)
    n_frames = 80
    common = np.sin(np.linspace(0, 8 * np.pi, n_frames))
    bold = rng.normal(0.0, 0.05, size=(7, 7, 7, n_frames))
    bold[eroded] += 5.0 * common[None, :]
    mean_s, comps = extract_tissue_signals(bold, eroded, n_components=3)
    assert comps.shape == (n_frames, 3)
    # Top SVD component should correlate nearly 1.0 with the shared tissue signal
    corr = abs(np.corrcoef(comps[:, 0], common)[0, 1])
    assert corr > 0.999
    assert abs(np.corrcoef(mean_s, common)[0, 1]) > 0.999


def test_denoise_run_end_to_end(tmp_path):
    rng = np.random.default_rng(5)
    n_frames = 60
    bold = (500.0 + rng.normal(0.0, 2.0, size=(6, 6, 6, n_frames))).astype(np.float32)
    img = save_nifti(tmp_path / "rbold.nii", bold, affine=np.eye(4), dtype=np.float32, space_code=2)
    assert img.is_file()
    np.savetxt(tmp_path / "rp_bold.txt", rng.normal(0.0, 0.1, size=(n_frames, 6)))
    c2 = np.zeros((6, 6, 6), dtype=np.float32)
    c2[1:5, 1:5, 1:5] = 0.95
    save_nifti(tmp_path / "c2t1.nii", c2, affine=np.eye(4), dtype=np.float32, space_code=2)

    out = denoise_run(tmp_path, tr_seconds=2.0, acompcor_components=3, erode_iterations=1)
    assert out.is_file()
    assert (tmp_path / "confounds.tsv").is_file()
    loaded = load_nifti(out)
    assert loaded.shape == (6, 6, 6, n_frames)
