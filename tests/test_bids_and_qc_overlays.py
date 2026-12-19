"""Tests for BIDS discovery/resume, multi-run reference reslicing, and QC registration overlays."""

import json

import numpy as np

from fast_spm_fmri.bids import discover_bids_subjects, run_bids
from fast_spm_fmri.io import save_nifti
from fast_spm_fmri.preprocessing.realign import reslice_realign
from fast_spm_fmri.qc import run_qc


def test_discover_bids_subjects_filters_and_sessions(tmp_path):
    # Subject 1: flat BIDS with 2 runs (rest + flanker)
    s1_anat = tmp_path / "sub-01" / "anat"
    s1_func = tmp_path / "sub-01" / "func"
    s1_anat.mkdir(parents=True)
    s1_func.mkdir(parents=True)
    (s1_anat / "sub-01_T1w.nii.gz").write_bytes(b"")
    (s1_func / "sub-01_task-rest_bold.nii.gz").write_bytes(b"")
    (s1_func / "sub-01_task-rest_bold.json").write_text('{"RepetitionTime": 2.0}')
    (s1_func / "sub-01_task-flanker_run-01_bold.nii.gz").write_bytes(b"")

    # Subject 2: multi-session BIDS where ses-02 has no T1w (falls back to ses-01 T1w)
    (tmp_path / "sub-02" / "ses-01" / "anat").mkdir(parents=True)
    (tmp_path / "sub-02" / "ses-01" / "func").mkdir(parents=True)
    (tmp_path / "sub-02" / "ses-02" / "func").mkdir(parents=True)
    (tmp_path / "sub-02" / "ses-01" / "anat" / "sub-02_ses-01_T1w.nii.gz").write_bytes(b"")
    (tmp_path / "sub-02" / "ses-01" / "func" / "sub-02_ses-01_task-rest_bold.nii.gz").write_bytes(b"")
    (tmp_path / "sub-02" / "ses-02" / "func" / "sub-02_ses-02_task-rest_bold.nii.gz").write_bytes(b"")

    all_units = discover_bids_subjects(tmp_path)
    assert len(all_units) == 3
    assert all_units[0].subject == "sub-01" and len(all_units[0].runs) == 2
    assert all_units[0].runs[1].metadata_path is not None
    assert all_units[2].subject == "sub-02" and all_units[2].session == "ses-02"
    assert all_units[2].t1_path.name == "sub-02_ses-01_T1w.nii.gz"

    rest_only = discover_bids_subjects(tmp_path, subjects=["01"], tasks=["rest"])
    assert len(rest_only) == 1
    assert len(rest_only[0].runs) == 1
    assert "task-rest" in rest_only[0].runs[0].name


def test_bids_resume_skips_completed_units(tmp_path):
    s1_anat = tmp_path / "bids" / "sub-01" / "anat"
    s1_func = tmp_path / "bids" / "sub-01" / "func"
    s1_anat.mkdir(parents=True)
    s1_func.mkdir(parents=True)
    (s1_anat / "sub-01_T1w.nii.gz").write_bytes(b"")
    (s1_func / "sub-01_task-rest_bold.nii.gz").write_bytes(b"")

    out_dir = tmp_path / "out"
    sub_out = out_dir / "sub-01"
    sub_out.mkdir(parents=True)
    (sub_out / "subject_summary.json").write_text(json.dumps({
        "status": "completed",
        "runs": [{"name": "sub-01_task-rest_bold", "qc": {"n_frames": 100, "fd_mean_mm": 0.12}}],
    }))

    summary = run_bids(tmp_path / "bids", out_dir, tmp_path / "TPM.nii", workers=1)
    assert summary["total_units"] == 1
    assert summary["skipped"] == 1
    assert summary["completed"] == 0
    assert summary["failed"] == 0
    assert (out_dir / "bids_qc_summary.tsv").is_file()
    tsv_text = (out_dir / "bids_qc_summary.tsv").read_text(encoding="utf-8")
    assert "sub-01_task-rest_bold" in tsv_text


def test_reslice_realign_with_external_reference_affine():
    rng = np.random.default_rng(5)
    vol = rng.uniform(10.0, 100.0, size=(8, 8, 8, 3))
    aff_run1 = np.diag([2.0, 2.0, 2.0, 1.0])
    aff_run2 = np.repeat(aff_run1[None], 3, axis=0)
    res_default = reslice_realign(vol, aff_run2)
    res_ref = reslice_realign(vol, aff_run2, reference_affine=aff_run1)
    np.testing.assert_allclose(res_ref.resliced, res_default.resliced, atol=1e-12)
    np.testing.assert_allclose(res_ref.mean, res_default.mean, atol=1e-12)


def test_qc_report_embeds_epi_t1_and_mni_registration_overlays(tmp_path):
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    run_dir = tmp_path / "run"
    anat_dir = tmp_path / "anat"
    run_dir.mkdir()
    anat_dir.mkdir()

    # Synthetic EPI, motion, c1t1, wrbold, and TPM
    rng = np.random.default_rng(21)
    bold = rng.normal(500.0, 5.0, size=(12, 12, 12, 10)).astype(np.float32)
    mean_epi = bold.mean(axis=3)
    c1 = np.zeros((12, 12, 12), dtype=np.float32)
    c1[3:9, 3:9, 3:9] = 0.8
    tpm = np.zeros((12, 12, 12, 2), dtype=np.float32)
    tpm[3:9, 3:9, 3:9, 0] = 0.85

    np.savetxt(run_dir / "rp_bold.txt", np.zeros((10, 6)))
    save_nifti(run_dir / "rbold.nii", bold, affine=aff, dtype=np.float32, space_code=2)
    save_nifti(run_dir / "meanbold.nii", mean_epi, affine=aff, dtype=np.float32, space_code=2)
    save_nifti(run_dir / "wrbold.nii", bold, affine=aff, dtype=np.float32, space_code=2)
    save_nifti(anat_dir / "c1t1.nii", c1, affine=aff, dtype=np.float32, space_code=1)
    save_nifti(tmp_path / "TPM.nii", tpm, affine=aff, dtype=np.float32, space_code=4)

    qc_out = run_qc(run_dir, anat_dir=anat_dir, tpm_path=tmp_path / "TPM.nii")
    html = (qc_out / "qc_report.html").read_text(encoding="utf-8")
    assert "EPI-to-T1 Coregistration Check" in html
    assert "BOLD-to-MNI Normalisation Check" in html
    assert html.count("data:image/png;base64,") == 2
    summary = json.loads((qc_out / "qc_summary.json").read_text(encoding="utf-8"))
    assert len(summary["overlays"]) == 2
