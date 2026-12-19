"""Unit tests for head motion metrics, signal QC, and offline HTML/SVG reports."""

import json
import numpy as np

from fast_spm_fmri.io import save_nifti
from fast_spm_fmri.qc import (
    compute_dvars,
    compute_tsnr,
    framewise_displacement,
    friston24,
    render_qc_html,
    run_qc,
    summarize_qc,
)


def test_framewise_displacement_and_friston24_exact():
    motion = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, -0.5, 0.25, 0.01, 0.0, 0.0],
        [1.0, -0.5, 0.25, 0.01, -0.02, 0.0],
    ], dtype=np.float64)
    fd = framewise_displacement(motion, radius_mm=50.0)
    expected_fd = np.array([0.0, 1.0 + 0.5 + 0.25 + 50.0 * 0.01, 50.0 * 0.02])
    np.testing.assert_allclose(fd, expected_fd, atol=1e-12)

    f24 = friston24(motion)
    assert f24.shape == (3, 24)
    np.testing.assert_array_equal(f24[:, :6], motion)
    np.testing.assert_array_equal(f24[0, 6:12], np.zeros(6))
    np.testing.assert_array_equal(f24[1:, 6:12], motion[:-1])
    np.testing.assert_allclose(f24[:, 12:18], motion ** 2)
    np.testing.assert_allclose(f24[1:, 18:24], motion[:-1] ** 2)


def test_dvars_and_tsnr_synthetic():
    rng = np.random.default_rng(7)
    # Constant signal + known step jump at frame 5
    bold = np.full((4, 4, 4, 20), 100.0, dtype=np.float64)
    bold += rng.normal(0.0, 1.0, size=bold.shape)
    bold[..., 5] += 10.0
    dvars = compute_dvars(bold)
    assert dvars[0] == 0.0
    assert dvars[5] > 8.0
    assert dvars[6] > 8.0
    assert dvars[10] < 3.0

    tsnr = compute_tsnr(bold)
    assert tsnr.shape == (4, 4, 4)
    assert np.all((tsnr > 20.0) & (tsnr < 200.0))


def test_run_qc_writes_report_and_artifacts(tmp_path):
    rng = np.random.default_rng(11)
    n_frames = 30
    motion = np.zeros((n_frames, 6), dtype=np.float64)
    motion[:, 0] = np.linspace(0, 0.4, n_frames)
    motion[10, 1] = 0.8  # spike frame
    np.savetxt(tmp_path / "rp_bold.txt", motion)

    bold = (1000.0 + rng.normal(0.0, 5.0, size=(6, 6, 4, n_frames))).astype(np.float32)
    save_nifti(tmp_path / "rbold.nii", bold, affine=np.eye(4), dtype=np.float32, space_code=2)

    out = run_qc(tmp_path, fd_threshold=0.5)
    assert (out / "motion_metrics.tsv").is_file()
    assert (out / "qc_summary.json").is_file()
    assert (out / "qc_report.html").is_file()
    assert (out / "tsnr.nii").is_file()

    summary = json.loads((out / "qc_summary.json").read_text())
    assert summary["n_frames"] == n_frames
    assert summary["frames_over_threshold"] >= 2
    assert summary["tsnr_median"] > 100.0

    html = (out / "qc_report.html").read_text()
    assert "<svg" in html and "Translation (SPM convention)" in html and "DVARS" in html
    assert render_qc_html(motion, framewise_displacement(motion), summary).startswith("<!DOCTYPE html>")
