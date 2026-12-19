"""Unit tests for fast_spm_fmri.resting (ALFF, fALFF, ReHo, Degree Centrality)."""

import json

import numpy as np

from fast_spm_fmri.io import load_nifti, save_nifti
from fast_spm_fmri.resting import (
    compute_alff_falff,
    compute_degree_centrality,
    compute_reho,
    run_resting,
)


def test_alff_falff_separates_low_and_high_frequency_voxels():
    tr = 2.0
    t = 200
    time = np.arange(t, dtype=np.float64) * tr
    low_sig = np.cos(2.0 * np.pi * 0.04 * time)   # Inside [0.01, 0.08] Hz (orthogonal to linear trend)
    high_sig = np.cos(2.0 * np.pi * 0.20 * time)  # Outside [0.01, 0.08] Hz

    bold = np.zeros((4, 4, 4, t), dtype=np.float64)
    bold[1, 1, 1] = 100.0 + 5.0 * low_sig
    bold[2, 2, 2] = 100.0 + 5.0 * high_sig
    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[1, 1, 1] = True
    mask[2, 2, 2] = True

    res = compute_alff_falff(bold, tr, low_hz=0.01, high_hz=0.08, mask=mask)
    assert res["alff"][1, 1, 1] > 10.0 * res["alff"][2, 2, 2]
    assert res["falff"][1, 1, 1] > 0.95
    assert res["falff"][2, 2, 2] < 0.05


def test_reho_exact_one_for_identical_neighbors_and_low_for_independent_noise():
    rng = np.random.default_rng(11)
    t = 80
    shared = rng.standard_normal(t)
    bold = np.zeros((7, 7, 7, t), dtype=np.float64)
    # 3x3x3 coherent cube around (1,1,1) -> (2,2,2) center has 27 identical neighbors
    bold[1:4, 1:4, 1:4] = shared
    # Independent noise cube around (5,5,5)
    bold[4:7, 4:7, 4:7] = rng.standard_normal((3, 3, 3, t))

    res = compute_reho(bold, neighbors=27)
    assert np.isclose(res["reho"][2, 2, 2], 1.0, atol=1e-6)
    assert res["reho"][5, 5, 5] < 0.15


def test_degree_centrality_exact_counts():
    rng = np.random.default_rng(19)
    t = 120
    s1 = rng.standard_normal(t)
    s2 = rng.standard_normal(t)
    s2 -= np.dot(s2 - s2.mean(), s1 - s1.mean()) / np.dot(s1 - s1.mean(), s1 - s1.mean()) * (s1 - s1.mean())

    bold = np.zeros((4, 4, 4, t), dtype=np.float64)
    # 4 voxels share s1 -> each has exactly 3 positive neighbors with r = 1.0
    bold[0, 0, 0] = s1
    bold[1, 0, 0] = s1
    bold[2, 0, 0] = s1
    bold[3, 0, 0] = s1
    # 1 orthogonal voxel -> 0 neighbors
    bold[0, 1, 0] = s2

    res = compute_degree_centrality(bold, r_threshold=0.5, block_size=2)
    assert np.isclose(res["dc_binary"][0, 0, 0], 3.0, atol=1e-6)
    assert np.isclose(res["dc_weighted"][0, 0, 0], 3.0, atol=1e-5)
    assert np.isclose(res["dc_binary"][0, 1, 0], 0.0, atol=1e-6)


def test_run_resting_end_to_end(tmp_path):
    rng = np.random.default_rng(33)
    bold = (rng.standard_normal((5, 5, 5, 40)) + 100.0).astype(np.float32)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    bold_path = tmp_path / "bold.nii"
    save_nifti(bold_path, bold, affine=aff, dtype=np.float32, space_code=2)

    out_dir = run_resting(bold_path, tmp_path / "rest_out", tr_seconds=2.0, compute_dc=True)
    for fname in ("alff.nii", "zalff.nii", "falff.nii", "zfalff.nii", "reho.nii", "zreho.nii",
                  "dc_binary.nii", "zdc_weighted.nii", "resting_summary.json"):
        assert (out_dir / fname).is_file()
    summary = json.loads((out_dir / "resting_summary.json").read_text(encoding="utf-8"))
    assert summary["n_voxels_alff"] == 125
    reho_vol = load_nifti(out_dir / "reho.nii").frame()
    assert reho_vol.shape == (5, 5, 5)
