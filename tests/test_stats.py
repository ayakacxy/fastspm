"""Unit tests for fast_spm_fmri.stats (second-level GLM, t-tests, FDR/FWE, cluster peaks)."""

import json

import numpy as np

from fast_spm_fmri.io import save_nifti
from fast_spm_fmri.stats import (
    bonferroni_fwe,
    cluster_threshold,
    extract_cluster_peaks,
    fdr_bh,
    norm_isf,
    one_sample_ttest,
    paired_ttest,
    run_group_stats,
    sign_flip_permutation_fwe,
    student_t_sf,
    student_t_two_sided_p,
    two_sample_ttest,
)


def test_student_t_and_norm_isf_numerical_accuracy():
    # Known exact values:
    # df=1 (Cauchy): P(T > 1) = 0.25
    assert np.isclose(student_t_sf(1.0, df=1), 0.25, atol=1e-12)
    # df=10: t_0.975 = 2.2281388519649385 -> two-sided p = 0.05
    assert np.isclose(student_t_two_sided_p(2.2281388519649385, df=10), 0.05, atol=1e-11)
    # df=100: t_0.995 = 2.6258905209 -> upper-tail p = 0.005
    assert np.isclose(student_t_sf(2.6258905209, df=100), 0.005, atol=1e-9)
    # Standard normal inverse survival function: Phi^-1(1 - 0.025) = 1.9599639845
    assert np.isclose(norm_isf(0.025), 1.9599639845, atol=1e-7)
    assert np.isclose(norm_isf(0.5), 0.0, atol=1e-9)
    assert np.isclose(norm_isf(1e-6), 4.7534243088, atol=1e-6)


def test_one_two_and_paired_ttests_and_fdr():
    rng = np.random.default_rng(42)
    n = 15
    maps = rng.normal(0.0, 1.0, size=(n, 6, 6, 6))
    # Inject strong signal in a 2x2x2 patch
    maps[:, 2:4, 2:4, 2:4] += 4.0

    res = one_sample_ttest(maps)
    assert res["df"] == n - 1
    assert np.all(res["t"][2:4, 2:4, 2:4] > 6.0)
    q_fdr, rej = fdr_bh(res["p_one_sided"], mask=res["mask"], alpha=0.05)
    assert np.all(rej[2:4, 2:4, 2:4])
    assert np.all(q_fdr[2:4, 2:4, 2:4] < 0.01)

    p_bonf, rej_b = bonferroni_fwe(res["p_one_sided"], mask=res["mask"], alpha=0.05)
    assert np.all(rej_b[2:4, 2:4, 2:4])

    # Two-sample test: group A shifted by +3 over group B
    g_a = rng.normal(3.0, 1.0, size=(12, 4, 4, 4))
    g_b = rng.normal(0.0, 1.0, size=(12, 4, 4, 4))
    res2 = two_sample_ttest(g_a, g_b)
    assert res2["df"] == 22
    assert float(np.mean(res2["t"])) > 5.0

    # Paired test matches one-sample test on difference
    res_p = paired_ttest(g_a, g_b)
    res_d = one_sample_ttest(g_a - g_b)
    np.testing.assert_allclose(res_p["t"], res_d["t"], atol=1e-6)


def test_cluster_peaks_and_permutation_fwe():
    stat = np.zeros((10, 10, 10), dtype=np.float64)
    # Cluster 1: 27 voxels centered at (3,3,3) with peak 8.5 at (3,3,3)
    stat[2:5, 2:5, 2:5] = 4.0
    stat[3, 3, 3] = 8.5
    # Tiny noise cluster: 2 voxels (should be filtered out by min_cluster_size=5)
    stat[8, 8, 8] = 5.0
    stat[8, 8, 9] = 5.0

    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    atlas = np.zeros((10, 10, 10), dtype=np.int32)
    atlas[2:5, 2:5, 2:5] = 71

    peaks, thresh, lbl = extract_cluster_peaks(
        stat, aff, threshold=3.0, min_cluster_size=5,
        atlas_vol=atlas, atlas_affine=aff, label_names={71: "Precuneus_L"},
    )
    assert len(peaks) == 1
    assert peaks[0]["voxels"] == 27
    assert np.isclose(peaks[0]["peak_stat"], 8.5)
    assert peaks[0]["mni_x"] == 6.0 and peaks[0]["mni_y"] == 6.0 and peaks[0]["mni_z"] == 6.0
    assert peaks[0]["region"] == "Precuneus_L"
    assert thresh[8, 8, 8] == 0.0

    # Sign-flip permutation test detects strong signal
    rng = np.random.default_rng(7)
    maps = rng.normal(0.0, 1.0, size=(12, 4, 4, 4))
    maps[:, 1:3, 1:3, 1:3] += 5.0
    perm = sign_flip_permutation_fwe(maps, n_permutations=200, seed=7)
    assert np.all(perm["p_fwe"][1:3, 1:3, 1:3] <= 0.05)


def test_run_group_stats_end_to_end(tmp_path):
    rng = np.random.default_rng(101)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    map_paths = []
    for i in range(8):
        vol = rng.normal(0.0, 0.5, size=(8, 8, 8)).astype(np.float32)
        vol[2:5, 2:5, 2:5] += 3.5
        p = tmp_path / f"sub{i:02d}.nii"
        save_nifti(p, vol, affine=aff, dtype=np.float32, space_code=2)
        map_paths.append(p)

    out_dir = run_group_stats(
        map_paths, tmp_path / "group_out",
        design="one-sample", cluster_t_threshold=3.0, min_cluster_size=5,
        n_permutations=100,
    )
    for fname in ("spmT_0001.nii", "spmZ_0001.nii", "p_uncorrected.nii", "q_fdr.nii",
                  "thresholded_t.nii", "p_perm_fwe.nii", "cluster_peaks.tsv",
                  "stats_summary.json", "stats_report.html"):
        assert (out_dir / fname).is_file()
    summary = json.loads((out_dir / "stats_summary.json").read_text(encoding="utf-8"))
    assert summary["n_clusters"] >= 1
    assert summary["fdr_significant_voxels"] >= 27
