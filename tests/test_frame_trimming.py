"""Tests for leading/trailing frame trimming and GLM event onset shifting."""

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from fast_spm_fmri.bids import run_bids
from fast_spm_fmri.fieldmap import run_fieldmap
from fast_spm_fmri.glm import load_bids_events, run_glm, run_glm_multisession, shift_events
from fast_spm_fmri.io import load_nifti, resolve_frame_window, save_nifti
from fast_spm_fmri.pipeline import preprocess, preprocess_runs
from fast_spm_fmri.preprocessing import coregister as coreg_mod
from fast_spm_fmri.preprocessing import segmentation as seg_mod
from fast_spm_fmri.preprocessing.segmentation import atlas as atlas_mod


def test_resolve_frame_window_and_validation():
    assert resolve_frame_window(10) == (0, 10)
    assert resolve_frame_window(10, drop_first=2, drop_last=3) == (2, 7)
    assert resolve_frame_window(5, drop_first=2, drop_last=2, min_frames=1) == (2, 3)

    with pytest.raises(ValueError):
        resolve_frame_window(10, drop_first=-1)
    with pytest.raises(ValueError):
        resolve_frame_window(10, drop_last=-1)
    with pytest.raises(ValueError):
        resolve_frame_window(5, drop_first=3, drop_last=2, min_frames=1)
    with pytest.raises(ValueError):
        resolve_frame_window(5, drop_first=2, drop_last=2, min_frames=2)


def test_nifti_frames_slice_matches_array(tmp_path):
    rng = np.random.default_rng(7)
    data = rng.normal(100.0, 10.0, size=(6, 6, 5, 8)).astype(np.float32)
    path = tmp_path / "bold.nii"
    save_nifti(path, data, affine=np.diag([2.0, 2.0, 2.0, 1.0]))

    vol = load_nifti(path)
    start, stop = resolve_frame_window(vol.shape[3], drop_first=2, drop_last=1)
    sliced = vol.frames(start, stop, dtype=np.float32)
    np.testing.assert_array_equal(sliced, data[..., 2:7])


def test_fieldmap_frame_trimming_matches_presliced(tmp_path):
    rng = np.random.default_rng(11)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    bold = rng.uniform(50.0, 200.0, size=(8, 8, 6, 7)).astype(np.float32)
    vdm = np.full((8, 8, 6), 0.35, dtype=np.float32)

    full_path = tmp_path / "full.nii"
    pre_path = tmp_path / "pre.nii"
    vdm_path = tmp_path / "vdm.nii"
    vol3d_path = tmp_path / "vol3d.nii"
    save_nifti(full_path, bold, affine=affine)
    save_nifti(pre_path, bold[..., 2:6], affine=affine)
    save_nifti(vdm_path, vdm, affine=affine)
    save_nifti(vol3d_path, bold[..., 0], affine=affine)

    out_trim = run_fieldmap(full_path, tmp_path / "out_trim", vdm_path=vdm_path, drop_first=2, drop_last=1)
    out_pre = run_fieldmap(pre_path, tmp_path / "out_pre", vdm_path=vdm_path)

    u_trim = load_nifti(out_trim / "ufull.nii").frames()
    u_pre = load_nifti(out_pre / "upre.nii").frames()
    assert u_trim.shape == (8, 8, 6, 4)
    np.testing.assert_allclose(u_trim, u_pre, atol=1e-6)

    summary = json.loads((out_trim / "fieldmap_summary.json").read_text(encoding="utf-8"))
    assert summary["frames"] == {"original": 7, "drop_first": 2, "drop_last": 1, "kept": 4}

    with pytest.raises(ValueError, match="4D"):
        run_fieldmap(vol3d_path, tmp_path / "out_3d", vdm_path=vdm_path, drop_first=1)
    with pytest.raises(ValueError, match="non-negative"):
        run_fieldmap(full_path, tmp_path / "out_neg", vdm_path=vdm_path, drop_last=-1)


def test_shift_events_and_load_bids_events(tmp_path):
    events = [
        {"onset": 0.0, "duration": 2.0, "trial_type": "discarded"},
        {"onset": 2.0, "duration": 2.0, "trial_type": "edge"},
        {"onset": 3.0, "duration": 4.0, "trial_type": "straddle"},
        {"onset": 8.0, "duration": 3.0, "trial_type": "kept"},
    ]
    assert shift_events(events, 0.0) == events
    shifted = shift_events(events, 4.0)
    assert shifted == [
        {"onset": 0.0, "duration": 3.0, "trial_type": "straddle"},
        {"onset": 4.0, "duration": 3.0, "trial_type": "kept"},
    ]

    tsv = tmp_path / "events.tsv"
    tsv.write_text(
        "onset\tduration\ttrial_type\n"
        "0.0\t2.0\tdiscarded\n"
        "3.0\t4.0\tstraddle\n"
        "8.0\t3.0\tkept\n",
        encoding="utf-8",
    )
    loaded = load_bids_events(tsv, onset_shift_seconds=4.0)
    assert loaded == shifted

    with pytest.raises(ValueError, match="finite"):
        shift_events(events, float("nan"))


def test_glm_dropped_first_matches_manual_shift(tmp_path):
    rng = np.random.default_rng(19)
    tr = 2.0
    n_scans = 30
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    bold = rng.normal(100.0, 2.0, size=(4, 4, 3, n_scans)).astype(np.float32)
    bold_path = tmp_path / "bold.nii"
    save_nifti(bold_path, bold, affine=affine)

    events_orig = tmp_path / "events_orig.tsv"
    events_orig.write_text(
        "onset\tduration\ttrial_type\n"
        "0.0\t2.0\ttask\n"
        "10.0\t4.0\ttask\n"
        "24.0\t4.0\ttask\n"
        "40.0\t4.0\ttask\n",
        encoding="utf-8",
    )
    events_shifted = tmp_path / "events_shifted.tsv"
    events_shifted.write_text(
        "onset\tduration\ttrial_type\n"
        "6.0\t4.0\ttask\n"
        "20.0\t4.0\ttask\n"
        "36.0\t4.0\ttask\n",
        encoding="utf-8",
    )
    contrasts = [{"name": "task", "weights": [1.0, 0.0], "kind": "T"}]

    out_auto = run_glm(
        bold_path, events_orig, tmp_path / "glm_auto",
        tr_seconds=tr, dropped_first=2, contrasts=contrasts,
    )
    out_manual = run_glm(
        bold_path, events_shifted, tmp_path / "glm_manual",
        tr_seconds=tr, contrasts=contrasts,
    )

    for fname in ("beta_0001.nii", "ResMS.nii", "spmT_0001.nii"):
        np.testing.assert_allclose(
            load_nifti(out_auto / fname).frame(),
            load_nifti(out_manual / fname).frame(),
            atol=1e-6,
            equal_nan=True,
        )
    summary = json.loads((out_auto / "glm_summary.json").read_text(encoding="utf-8"))
    assert summary["onset_shift_seconds"] == pytest.approx(4.0)

    # Multi-session equivalence
    out_ms_auto = run_glm_multisession(
        [bold_path, bold_path], [events_orig, events_orig], tmp_path / "ms_auto",
        tr_seconds=tr, dropped_first=2, contrasts=[{"name": "task", "weights": [1.0, 0.0, 1.0, 0.0], "kind": "T"}],
    )
    out_ms_manual = run_glm_multisession(
        [bold_path, bold_path], [events_shifted, events_shifted], tmp_path / "ms_manual",
        tr_seconds=tr, contrasts=[{"name": "task", "weights": [1.0, 0.0, 1.0, 0.0], "kind": "T"}],
    )
    np.testing.assert_allclose(
        load_nifti(out_ms_auto / "spmT_0001.nii").frame(),
        load_nifti(out_ms_manual / "spmT_0001.nii").frame(),
        atol=1e-6,
        equal_nan=True,
    )
    ms_summary = json.loads((out_ms_auto / "glm_summary.json").read_text(encoding="utf-8"))
    assert ms_summary["onset_shift_seconds"] == pytest.approx(4.0)

    with pytest.raises(ValueError, match="not both"):
        run_glm(bold_path, events_orig, tmp_path / "glm_err", tr_seconds=tr,
                dropped_first=2, onset_shift_seconds=4.0)
    with pytest.raises(ValueError, match="non-negative"):
        run_glm(bold_path, events_orig, tmp_path / "glm_neg", tr_seconds=tr, dropped_first=-1)


def _make_identity_deformation(shape=(4, 4, 4), affine=None):
    if affine is None:
        affine = np.diag([4.0, 4.0, 4.0, 1.0])
    gx, gy, gz = np.meshgrid(
        np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij"
    )
    coords = np.stack([gx, gy, gz, np.ones_like(gx)], axis=-1).astype(np.float64)
    world = np.einsum("ij,...j->...i", affine, coords)[..., :3].astype(np.float32)
    return world, affine


def test_preprocess_and_preprocess_runs_trim_frames(tmp_path, monkeypatch):
    rng = np.random.default_rng(23)
    aff_bold = np.diag([4.0, 4.0, 4.0, 1.0])
    aff_t1 = np.diag([4.0, 4.0, 4.0, 1.0])
    t1_data = rng.uniform(50.0, 200.0, size=(6, 6, 6)).astype(np.int16)
    bold_data = rng.uniform(100.0, 500.0, size=(6, 6, 5, 9)).astype(np.int16)

    t1_path = tmp_path / "T1w.nii"
    bold_full = tmp_path / "bold_full.nii"
    bold_pre = tmp_path / "bold_pre.nii"
    meta_path = tmp_path / "bold.json"
    tpm_path = tmp_path / "TPM.nii"
    save_nifti(t1_path, t1_data, affine=aff_t1, dtype=np.int16)
    save_nifti(bold_full, bold_data, affine=aff_bold, dtype=np.int16)
    save_nifti(bold_pre, bold_data[..., 2:8], affine=aff_bold, dtype=np.int16)
    meta_path.write_text(json.dumps({
        "RepetitionTime": 2.0,
        "SliceTiming": [0.0, 0.4, 0.8, 1.2, 1.6],
        "SliceEncodingDirection": "k",
    }), encoding="utf-8")
    save_nifti(tpm_path, np.ones((4, 4, 4, 6), dtype=np.float32) / 6.0, affine=aff_t1)

    field, field_aff = _make_identity_deformation((6, 6, 6), aff_t1)

    def fake_coreg(ref, ref_aff, src, src_aff, **_kwargs):
        return SimpleNamespace(source_affine=src_aff.copy(), parameters=np.zeros(6, dtype=np.float64))

    def fake_segment(t1_in, tpm_in, out_dir, **_kwargs):
        out = seg_mod.Path(out_dir) if hasattr(seg_mod, "Path") else t1_in.parent
        save_nifti(out / "y_t1.nii", field, affine=field_aff, dtype=np.float32)
        c_arr = np.full(t1_data.shape, 0.5, dtype=np.float32)
        save_nifti(out / "c1t1.nii", c_arr, affine=aff_t1, dtype=np.float32)
        return out, field, field_aff

    monkeypatch.setattr(atlas_mod.TissueAtlas, "from_nifti", staticmethod(lambda _p: object()))
    monkeypatch.setattr(coreg_mod, "estimate_coregistration", fake_coreg)
    monkeypatch.setattr(seg_mod, "segment_t1", fake_segment)

    out_trim = preprocess(
        t1_path, bold_full, tpm_path, tmp_path / "p_trim",
        metadata=meta_path, drop_first=2, drop_last=1,
    )
    out_pre = preprocess(
        t1_path, bold_pre, tpm_path, tmp_path / "p_pre",
        metadata=meta_path,
    )

    r_trim = load_nifti(out_trim / "rbold.nii").frames()
    r_pre = load_nifti(out_pre / "rbold.nii").frames()
    assert r_trim.shape[3] == 6
    np.testing.assert_array_equal(r_trim, r_pre)
    np.testing.assert_allclose(
        np.loadtxt(out_trim / "rp_bold.txt"),
        np.loadtxt(out_pre / "rp_bold.txt"),
        atol=1e-12,
    )
    pinfo = json.loads((out_trim / "preprocess.json").read_text(encoding="utf-8"))
    assert pinfo["frames"] == {"original": 9, "drop_first": 2, "drop_last": 1, "kept": 6}

    # Multi-run shared T1 preprocessing + QC frame count
    out_runs = preprocess_runs(
        t1_path, [(bold_full, meta_path, "run1")], tpm_path, tmp_path / "pr_trim",
        drop_first=2, drop_last=1, generate_qc=True,
    )
    assert load_nifti(out_runs / "runs" / "run1" / "rbold.nii").shape[3] == 6
    assert load_nifti(out_runs / "runs" / "run1" / "swrbold.nii").shape[3] == 6
    qc_summary = json.loads((out_runs / "runs" / "run1" / "qc" / "qc_summary.json").read_text(encoding="utf-8"))
    assert qc_summary["n_frames"] == 6
    sub_summary = json.loads((out_runs / "subject_summary.json").read_text(encoding="utf-8"))
    assert sub_summary["drop_first"] == 2
    assert sub_summary["drop_last"] == 1
    assert sub_summary["runs"][0]["frames"] == {"original": 9, "drop_first": 2, "drop_last": 1, "kept": 6}

    # Boundary validation before running heavy stages
    with pytest.raises(ValueError, match="Cannot keep"):
        preprocess(t1_path, bold_full, tpm_path, tmp_path / "p_bad", drop_first=5, drop_last=4)


def test_bids_dry_run_records_drop_flags(tmp_path):
    s_anat = tmp_path / "bids" / "sub-S01" / "anat"
    s_func = tmp_path / "bids" / "sub-S01" / "func"
    s_anat.mkdir(parents=True)
    s_func.mkdir(parents=True)
    (s_anat / "sub-S01_T1w.nii.gz").write_bytes(b"")
    (s_func / "sub-S01_task-rest_bold.nii.gz").write_bytes(b"")

    summary = run_bids(
        tmp_path / "bids", tmp_path / "out", tmp_path / "TPM.nii",
        dry_run=True, drop_first=3, drop_last=2,
    )
    assert summary["drop_first"] == 3
    assert summary["drop_last"] == 2

    with pytest.raises(ValueError, match="non-negative"):
        run_bids(tmp_path / "bids", tmp_path / "out2", tmp_path / "TPM.nii", drop_first=-1)


@pytest.mark.parametrize(
    ("subcmd", "expected_flags"),
    [
        ("preprocess", ("--drop-first", "--drop-last")),
        ("preprocess-runs", ("--drop-first", "--drop-last")),
        ("bids", ("--drop-first", "--drop-last")),
        ("fieldmap", ("--drop-first", "--drop-last")),
        ("glm", ("--dropped-first", "--onset-shift")),
    ],
)
def test_cli_help_exposes_frame_trim_flags(subcmd, expected_flags):
    proc = subprocess.run(
        [sys.executable, "-m", "fast_spm_fmri.cli", subcmd, "--help"],
        capture_output=True, text=True, check=True,
    )
    for flag in expected_flags:
        assert flag in proc.stdout
