"""Unit tests for SPM 26.10.01-aligned first-level GLM (HRF, AR(1) ReML, T/F contrasts)."""

import json
import numpy as np

from fast_spm_fmri.glm import (
    build_design_matrix,
    compute_contrast,
    fit_first_level_glm,
    run_glm,
    spm_ar_covariance,
    spm_hrf,
    spm_hrf_basis,
    spm_reml,
)
from fast_spm_fmri.io import save_nifti


def test_spm_hrf_properties_match_spm_defaults():
    hrf = spm_hrf(tr_seconds=1.0)
    assert len(hrf) == 33
    np.testing.assert_allclose(hrf.sum(), 1.0, atol=1e-14)
    # Canonical SPM HRF peaks at 5 s and has undershoot minimum around 15-16 s
    assert int(np.argmax(hrf)) == 5
    assert int(np.argmin(hrf)) in (15, 16)
    assert hrf[0] == 0.0

    basis = spm_hrf_basis(tr_seconds=2.0, microtime=16, derivatives=2)
    assert basis.shape[1] == 3
    # Basis columns are mutually orthogonal and unit-normalized
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)


def test_spm_reml_recovers_ar1_autocorrelation():
    rng = np.random.default_rng(42)
    n_scans = 100
    n_vox = 400
    rho = 0.35
    eps = rng.normal(0.0, 1.0, size=(n_scans, n_vox))
    y = np.zeros_like(eps)
    y[0] = eps[0]
    for t in range(1, n_scans):
        y[t] = rho * y[t - 1] + eps[t]
    x = np.ones((n_scans, 1), dtype=np.float64)
    q = spm_ar_covariance(n_scans, a=0.2)
    v_mat, h = spm_reml(y @ y.T, x, q, n_vox)
    assert v_mat.shape == (n_scans, n_scans)
    assert np.all(np.isfinite(h))
    # Estimated lag-1 autocorrelation should be close to true rho=0.35
    lag1 = v_mat[0, 1] / v_mat[0, 0]
    assert 0.25 < lag1 < 0.45


def test_first_level_glm_recovers_betas_and_t_f_contrasts():
    rng = np.random.default_rng(19)
    n_scans = 120
    tr = 2.0
    events = [
        {"onset": float(t), "duration": 4.0, "trial_type": "task_a"}
        for t in range(10, 220, 30)
    ] + [
        {"onset": float(t), "duration": 4.0, "trial_type": "task_b"}
        for t in range(25, 220, 30)
    ]
    design, names = build_design_matrix(n_scans, tr, events)
    assert names == ["task_a", "task_b", "constant"]

    true_beta_a, true_beta_b = 5.0, -2.0
    bold = np.zeros((4, 4, 4, n_scans), dtype=np.float64)
    signal = true_beta_a * design[:, 0] + true_beta_b * design[:, 1] + 100.0
    bold[...] = signal + rng.normal(0.0, 0.2, size=bold.shape)

    fit_ols = fit_first_level_glm(bold, design, tr_seconds=tr, regressor_names=names, ar1=False)
    np.testing.assert_allclose(fit_ols.betas[..., 0].mean(), true_beta_a, atol=0.1)
    np.testing.assert_allclose(fit_ols.betas[..., 1].mean(), true_beta_b, atol=0.1)

    t_res = compute_contrast(fit_ols, [1.0, -1.0, 0.0], kind="T")
    np.testing.assert_allclose(t_res.effect.mean(), true_beta_a - true_beta_b, atol=0.15)
    assert np.all(t_res.stat > 50.0)

    f_res = compute_contrast(fit_ols, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], kind="F")
    assert f_res.df[0] == 2.0
    assert np.all(f_res.stat > 1000.0)

    # AR(1) ReML mode should recover the same betas cleanly
    fit_ar1 = fit_first_level_glm(bold, design, tr_seconds=tr, regressor_names=names, ar1=True)
    np.testing.assert_allclose(fit_ar1.betas[..., 0].mean(), true_beta_a, atol=0.1)
    np.testing.assert_allclose(fit_ar1.betas[..., 1].mean(), true_beta_b, atol=0.1)


def test_run_glm_file_pipeline(tmp_path):
    rng = np.random.default_rng(9)
    n_scans = 80
    tr = 2.0
    events_path = tmp_path / "events.tsv"
    events_path.write_text(
        "onset\tduration\ttrial_type\n10\t4\tstim\n30\t4\tstim\n60\t4\tstim\n100\t4\tstim\n",
        encoding="utf-8",
    )
    bold = (200.0 + rng.normal(0.0, 1.0, size=(5, 5, 4, n_scans))).astype(np.float32)
    bold_path = tmp_path / "swrbold.nii"
    save_nifti(bold_path, bold, affine=np.eye(4), dtype=np.float32, space_code=2)

    out = run_glm(
        bold_path, events_path, tmp_path / "glm_out", tr_seconds=tr,
        contrasts=[{"name": "stim_gt_base", "weights": [1.0, 0.0], "kind": "T"}],
    )
    assert (out / "beta_0001.nii").is_file()
    assert (out / "beta_0002.nii").is_file()
    assert (out / "ResMS.nii").is_file()
    assert (out / "con_0001.nii").is_file()
    assert (out / "spmT_0001.nii").is_file()
    summary = json.loads((out / "glm_summary.json").read_text())
    assert summary["regressors"] == ["stim", "constant"]
    assert summary["ar1_reml"] is True
