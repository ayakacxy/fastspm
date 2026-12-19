"""Unit tests for fast_spm_fmri.connectivity (ROI-to-ROI and seed-to-voxel FC)."""

import json

import numpy as np

from fast_spm_fmri.connectivity import (
    extract_roi_timeseries,
    fisher_z,
    pearson_correlation_matrix,
    render_fc_html,
    resample_atlas_nearest,
    roi_connectivity,
    run_fc,
    seed_to_voxel,
    sphere_mask,
    warp_atlas_with_deformation,
)
from fast_spm_fmri.io import load_nifti, save_nifti


def test_roi_connectivity_recovers_exact_correlations():
    rng = np.random.default_rng(7)
    t = 120
    s1 = rng.standard_normal(t)
    s2 = rng.standard_normal(t)
    # Construct orthogonal components with known correlation r = 0.6.
    s1 = s1 - s1.mean()
    s1 /= np.linalg.norm(s1)
    s2 = s2 - s2.mean()
    s2 -= np.dot(s2, s1) * s1
    s2 /= np.linalg.norm(s2)

    y1 = s1
    y2 = 0.6 * s1 + 0.8 * s2
    y3 = -s1

    bold = np.zeros((4, 4, 4, t), dtype=np.float64)
    atlas = np.zeros((4, 4, 4), dtype=np.int32)
    atlas[0:2, 0:2, 0:2] = 1
    atlas[2:4, 0:2, 0:2] = 2
    atlas[0:2, 2:4, 0:2] = 5

    bold[atlas == 1] = y1
    bold[atlas == 2] = y2
    bold[atlas == 5] = y3

    res = roi_connectivity(bold, atlas)
    np.testing.assert_array_equal(res["labels"], np.array([1, 2, 5]))
    np.testing.assert_array_equal(res["voxel_counts"], np.array([8, 8, 8]))
    assert np.isclose(res["r"][0, 1], 0.6, atol=1e-12)
    assert np.isclose(res["r"][0, 2], -1.0, atol=1e-12)
    assert np.isclose(res["r"][1, 2], -0.6, atol=1e-12)
    np.testing.assert_allclose(np.diag(res["r"]), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.diag(res["z"]), 0.0, atol=1e-12)
    assert np.isclose(res["z"][0, 1], np.arctanh(0.6), atol=1e-12)


def test_resample_atlas_nearest_and_sphere_mask():
    atlas = np.zeros((4, 4, 4), dtype=np.int32)
    atlas[1, 2, 3] = 42
    atlas_aff = np.diag([2.0, 2.0, 2.0, 1.0])
    target_aff = np.diag([1.0, 1.0, 1.0, 1.0])
    resampled = resample_atlas_nearest(atlas, atlas_aff, (8, 8, 8), target_aff)
    assert resampled[2, 4, 6] == 42
    assert resampled[0, 0, 0] == 0

    mask = sphere_mask((11, 11, 11), np.diag([2.0, 2.0, 2.0, 1.0]), center_mm=(10.0, 10.0, 10.0), radius_mm=4.0)
    assert mask[5, 5, 5]
    assert mask[7, 5, 5]  # distance 4 mm
    assert not mask[8, 5, 5]  # distance 6 mm


def test_warp_atlas_with_inverse_deformation():
    # Atlas in MNI space with a single label 7 at MNI world coordinate (6, 8, 10) mm -> voxel (3, 4, 5).
    atlas = np.zeros((8, 8, 8), dtype=np.int32)
    atlas[3, 4, 5] = 7
    atlas_aff = np.diag([2.0, 2.0, 2.0, 1.0])

    # Native deformation field mapping every native voxel (i, j, k) to MNI (2*i + 2, 2*j + 2, 2*k + 2).
    def_shape = (6, 6, 6)
    def_aff = np.diag([2.0, 2.0, 2.0, 1.0])
    gx, gy, gz = np.meshgrid(
        np.arange(def_shape[0], dtype=np.float64),
        np.arange(def_shape[1], dtype=np.float64),
        np.arange(def_shape[2], dtype=np.float64),
        indexing="ij",
    )
    iy_field = np.stack([2.0 * gx + 2.0, 2.0 * gy + 2.0, 2.0 * gz + 2.0], axis=-1)

    warped = warp_atlas_with_deformation(atlas, atlas_aff, iy_field, def_aff, def_shape, def_aff)
    # Native voxel (2, 3, 4) maps to MNI (6, 8, 10) mm -> atlas voxel (3, 4, 5) == label 7.
    assert warped[2, 3, 4] == 7
    assert warped[3, 4, 5] == 0
    assert np.count_nonzero(warped == 7) == 1


def test_seed_to_voxel_exact_recovery():
    rng = np.random.default_rng(13)
    t = 100
    base = rng.standard_normal(t)
    orth = rng.standard_normal(t)
    orth -= np.dot(orth - orth.mean(), base - base.mean()) / np.dot(base - base.mean(), base - base.mean()) * (base - base.mean())

    bold = np.zeros((5, 5, 5, t), dtype=np.float64)
    bold[2, 2, 2] = base
    bold[3, 2, 2] = -base
    bold[1, 2, 2] = orth

    seed = np.zeros((5, 5, 5), dtype=bool)
    seed[2, 2, 2] = True
    res = seed_to_voxel(bold, seed)
    assert np.isclose(res["r"][2, 2, 2], 1.0, atol=1e-6)
    assert np.isclose(res["r"][3, 2, 2], -1.0, atol=1e-6)
    assert abs(res["r"][1, 2, 2]) < 1e-6
    assert res["r"][0, 0, 0] == 0.0
    assert np.isclose(res["z"][1, 2, 2], 0.0, atol=1e-6)


def test_run_fc_end_to_end(tmp_path):
    rng = np.random.default_rng(99)
    t = 40
    bold = rng.standard_normal((6, 6, 6, t)).astype(np.float32) + 100.0
    atlas = np.zeros((6, 6, 6), dtype=np.int16)
    atlas[1:3, 1:3, 1:3] = 1
    atlas[3:5, 1:3, 1:3] = 2
    atlas[1:3, 3:5, 1:3] = 3
    aff = np.diag([2.0, 2.0, 2.0, 1.0])

    bold_path = tmp_path / "bold.nii"
    atlas_path = tmp_path / "atlas.nii"
    save_nifti(bold_path, bold, affine=aff, dtype=np.float32, space_code=2)
    save_nifti(atlas_path, atlas, affine=aff, dtype=np.int16, space_code=2)

    out_dir = run_fc(bold_path, tmp_path / "fc_out", atlas_path=atlas_path, seed_mm=(4.0, 4.0, 4.0), radius_mm=3.0)
    assert (out_dir / "roi_timeseries.tsv").is_file()
    assert (out_dir / "fc_r.csv").is_file()
    assert (out_dir / "fc_z.csv").is_file()
    assert (out_dir / "fc_report.html").is_file()
    assert (out_dir / "seed_fc_r.nii").is_file()
    assert (out_dir / "seed_fc_z.nii").is_file()
    assert (out_dir / "seed_timeseries.tsv").is_file()

    html = (out_dir / "fc_report.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in html
    summary = json.loads((out_dir / "fc_summary.json").read_text(encoding="utf-8"))
    assert summary["roi_count"] == 3
    assert summary["seed_voxels"] > 0

    seed_r = load_nifti(out_dir / "seed_fc_r.nii").frame()
    assert seed_r.shape == (6, 6, 6)
    assert np.all(np.isfinite(seed_r))
