"""Unit tests for P5 FieldMap SDC, multi-session GLM, BIDS metadata inheritance, and covariates."""

import json

import numpy as np

from fast_spm_fmri.bids import resolve_bids_metadata, run_bids
from fast_spm_fmri.fieldmap import (
    apply_vdm,
    hz_to_vdm,
    parse_pe_direction,
    phasediff_to_fieldmap_hz,
    phasediff_to_radians,
    run_fieldmap,
    unwrap_phase_3d,
)
from fast_spm_fmri.glm import run_glm_multisession
from fast_spm_fmri.io import load_nifti, save_nifti
from fast_spm_fmri.stats import load_covariates_table


def test_fieldmap_phase_unwrapping_and_vdm_shift_recovery():
    # 1. Siemens [0, 4096] -> [-pi, pi]
    raw = np.array([0.0, 2048.0, 4096.0])
    rad = phasediff_to_radians(raw)
    np.testing.assert_allclose(rad, [-np.pi, 0.0, np.pi], atol=1e-12)

    # 2. 3D quality-guided phase unwrapping recovers linear ramp exceeding +-pi
    gx = np.linspace(-2.5 * np.pi, 2.5 * np.pi, 16)
    true_phase = np.broadcast_to(gx[:, None, None], (16, 8, 8)).copy()
    wrapped = ((true_phase + np.pi) % (2.0 * np.pi)) - np.pi
    mag = np.ones_like(true_phase) * 100.0
    unwrapped = unwrap_phase_3d(wrapped, mag, mask=np.ones_like(true_phase, dtype=bool))
    # Up to a global constant offset, unwrapped matches true_phase
    diff = unwrapped - true_phase
    assert float(np.std(diff)) < 1e-10

    # 3. Constant +2 voxel shift along y (j-) recovers shifted Gaussian bump
    yy = np.arange(20, dtype=np.float64)[None, :, None]
    epi = np.exp(-0.5 * ((yy - 12.0) / 2.0) ** 2) * np.ones((8, 20, 8))
    vdm = np.full((8, 20, 8), 2.0, dtype=np.float64)
    unwarped = apply_vdm(epi, vdm, pe_direction="j-", jacobian_modulation=True)
    # Sampling at y + 2 moves peak from y=12 to y=10; constant VDM has Jacobian = 1.0
    peak_y = int(np.argmax(unwarped[4, :, 4]))
    assert peak_y == 10
    assert np.isclose(unwarped[4, 10, 4], 1.0, atol=1e-3)

    # 4. Hz -> VDM polarity
    assert parse_pe_direction("j-") == (1, -1.0)
    vdm_hz = hz_to_vdm(np.array([100.0]), total_readout_time_seconds=0.03, pe_direction="j-")
    assert np.isclose(vdm_hz[0], -3.0)


def test_run_fieldmap_end_to_end(tmp_path):
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    bold = np.ones((8, 8, 8, 4), dtype=np.float32) * 500.0
    phasediff = np.full((8, 8, 8), 2048.0, dtype=np.float32)  # 0 rad
    mag = np.full((8, 8, 8), 100.0, dtype=np.float32)

    bpath = tmp_path / "bold.nii"
    pdpath = tmp_path / "phasediff.nii"
    mpath = tmp_path / "mag.nii"
    save_nifti(bpath, bold, affine=aff, dtype=np.float32, space_code=2)
    save_nifti(pdpath, phasediff, affine=aff, dtype=np.float32, space_code=1)
    save_nifti(mpath, mag, affine=aff, dtype=np.float32, space_code=1)

    out = run_fieldmap(
        bpath, tmp_path / "sdc_out",
        phasediff_path=pdpath, magnitude_path=mpath,
        delta_te_seconds=0.00246, total_readout_time_seconds=0.032, pe_direction="j-",
    )
    assert (out / "fieldmap_hz.nii").is_file()
    assert (out / "vdm_epi.nii").is_file()
    assert (out / "ubold.nii").is_file()
    ubold = load_nifti(out / "ubold.nii").frames()
    assert ubold.shape == (8, 8, 8, 4)
    np.testing.assert_allclose(ubold[2:6, 2:6, 2:6, :], 500.0, atol=1e-2)


def test_multisession_glm_and_bids_inheritance_and_covariates(tmp_path):
    # 1. BIDS JSON inheritance + dry_run
    bids_root = tmp_path / "bids"
    (bids_root / "sub-01" / "anat").mkdir(parents=True)
    (bids_root / "sub-01" / "func").mkdir(parents=True)
    (bids_root / "task-rest_bold.json").write_text('{"RepetitionTime": 2.0, "SliceEncodingDirection": "k"}')
    (bids_root / "sub-01" / "anat" / "sub-01_T1w.nii.gz").write_bytes(b"")
    bfile = bids_root / "sub-01" / "func" / "sub-01_task-rest_bold.nii.gz"
    bfile.write_bytes(b"")
    (bids_root / "sub-01" / "func" / "sub-01_task-rest_bold.json").write_text('{"PhaseEncodingDirection": "j-"}')

    merged, sources = resolve_bids_metadata(bids_root, bfile)
    assert merged["RepetitionTime"] == 2.0
    assert merged["PhaseEncodingDirection"] == "j-"
    assert len(sources) == 2

    dry = run_bids(bids_root, tmp_path / "deriv", tmp_path / "TPM.nii", dry_run=True)
    assert dry["dry_run"] is True
    assert dry["planned"] == 1
    assert not (tmp_path / "deriv").exists()

    # 2. Multi-session GLM across 2 runs
    rng = np.random.default_rng(77)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    b1 = (rng.normal(100.0, 1.0, size=(4, 4, 4, 30))).astype(np.float32)
    b2 = (rng.normal(100.0, 1.0, size=(4, 4, 4, 30))).astype(np.float32)
    b1_p, b2_p = tmp_path / "r1.nii", tmp_path / "r2.nii"
    save_nifti(b1_p, b1, affine=aff, dtype=np.float32, space_code=2)
    save_nifti(b2_p, b2, affine=aff, dtype=np.float32, space_code=2)
    ev1 = tmp_path / "ev1.tsv"
    ev2 = tmp_path / "ev2.tsv"
    ev_txt = "onset\tduration\ttrial_type\n6.0\t4.0\tface\n24.0\t4.0\tface\n"
    ev1.write_text(ev_txt)
    ev2.write_text(ev_txt)

    gout = run_glm_multisession([b1_p, b2_p], [ev1, ev2], tmp_path / "mglm", tr_seconds=2.0, ar1=False)
    summary = json.loads((gout / "glm_summary.json").read_text())
    assert summary["sessions"] == 2
    assert summary["n_scans"] == 60
    assert any(r.startswith("Sn(1)") for r in summary["regressors"])
    assert any(r.startswith("Sn(2)") for r in summary["regressors"])

    # 3. Covariate table loader
    part = tmp_path / "participants.tsv"
    part.write_text("participant_id\tage\tfd_mean\nsub-01\t25\t0.12\nsub-02\t31\t0.25\n")
    cov = load_covariates_table(part, ["age", "fd_mean"])
    np.testing.assert_allclose(cov, [[25.0, 0.12], [31.0, 0.25]])
