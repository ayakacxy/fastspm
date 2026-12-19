"""Run with FAST_SPM_REALIGN_LIB set to the locally built library."""

import numpy as np
import pytest

from fast_spm_fmri.preprocessing.realign import _fit_series_pass, _fit_library
from tools.benchmarks.reference import reference_library_path, run_spm_orig

pytestmark = pytest.mark.skipif(not _fit_library(), reason='Build native Realign first')


@pytest.mark.skipif(not reference_library_path().exists(), reason='Build SPM C oracle first')
def test_native_quadratic_against_spm_c():
    rng = np.random.default_rng(21)
    coeff = rng.normal(size=(1, 6, 7, 8))
    points = rng.uniform(1, [8, 7, 6], size=(41, 3))
    points[:4] = [[1, 1, 1], [8, 7, 6], [7.5, 6.5, 1.5], [1.01, 6.99, 5.99]]
    points[-1] = [1, 7, 6]
    ref = run_spm_orig(coeff[0], *points.T.copy(), degree=2)
    # Freeze motion and use unit reference vectors to read each sample via the scale.
    for values, expected in zip(np.eye(len(points)), ref):
        scales, status, _ = _fit_series_pass(
            coeff, np.eye(4)[None], 0, np.eye(4), points, values,
            np.zeros((len(points), 6)), np.eye(6), np.arange(6), 2, False)
        assert status[0] == 0
        np.testing.assert_allclose(scales[0], expected, atol=2e-15, rtol=2e-15)


def test_native_overlap_and_zero_signal():
    affines = np.stack([np.eye(4), np.eye(4)])
    affines[1, 0, 3] = 30
    _, status, _ = _fit_series_pass(
        np.ones((2, 4, 4, 4)), affines, 0, np.eye(4), np.ones((32, 3)), np.zeros(32),
        np.zeros((32, 6)), np.eye(6), np.arange(6), 2, True)
    np.testing.assert_array_equal(status, [-2, -1])


def test_shared_halo_and_tiles_reproduce_unpadded_fit(monkeypatch):
    from fast_spm_fmri.preprocessing.realign import estimate_realign

    rng = np.random.default_rng(9)
    signal = rng.uniform(50, 100, (16, 17, 12, 1))
    data = np.asfortranarray(signal + rng.normal(0, 0.05, (16, 17, 12, 4)), dtype=np.float32)
    # More than 4096 samples, including an incomplete final tile.
    affine = np.diag([-2., 2., 2., 1.])
    result, = estimate_realign(data, affine, quality=1)
    monkeypatch.setenv("FAST_SPM_REALIGN_LIB", "")
    old, = estimate_realign(data.astype(np.float64), affine, quality=1)
    np.testing.assert_allclose(result.affines, old.affines, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.motion_parameters, old.motion_parameters, rtol=0, atol=1e-12)


def test_native_singular_factorization():
    with pytest.raises(np.linalg.LinAlgError, match="Singular"):
        _fit_series_pass(np.ones((1, 4, 4, 4)), np.eye(4)[None], 0, np.eye(4),
                         np.ones((32, 3)), np.ones(32), np.zeros((32, 6)),
                         np.zeros((6, 6)), np.arange(6), 2, True)
