"""Numerical checks for locally built Apple Silicon segmentation kernels."""
import numpy as np
import pytest

from fast_spm_fmri.preprocessing.segmentation import native
from fast_spm_fmri.preprocessing.segmentation.atlas import TissueAtlas
from fast_spm_fmri.preprocessing.segmentation.model import (
    EM_MOMENTS, TISSUE_POSTERIOR, TissueMixture, _posterior,
)
from fast_spm_fmri.preprocessing.segmentation.numerics import _sample_tissues_numba
from fast_spm_fmri.preprocessing.segmentation.warp import _pack_fmg
from tools.benchmarks.reference import reference_library_path, run_dbsplins_orig, run_fmg_orig

requires_native = pytest.mark.skipif(not native.library(), reason="Build segmentation kernels first")
requires_spm = pytest.mark.skipif(not reference_library_path().exists(), reason="Build SPM C reference first")


def atlas_and_points(n):
    rng = np.random.default_rng(21)
    vol = rng.uniform(-8, 0, (9, 8, 7, 6)).astype('f')
    atlas = TissueAtlas(vol, np.eye(4), np.zeros(6, 'f'), np.ones(6, 'f'))
    points = rng.uniform(0, [8, 7, 6], (n, 3))
    points[:4] = [[0, 0, 0], [8, 7, 6], [7.5, .5, 3.5], [.01, 6.99, 5.98]]
    return atlas, points


@requires_native
@requires_spm
def test_quadratic_against_spm_dsample3():
    atlas, points = atlas_and_points(1031)
    values, gradients = native.sample_six(atlas.log_priors, points, atlas.lower_background,
                                          atlas.upper_background, True)
    # Apply spm_sample_priors8 normalization to official log-spline values and derivatives.
    xyz = (points.T+1).copy(order='C')
    sampled = np.array([run_dbsplins_orig(np.ascontiguousarray(vol.T, dtype='d'), *xyz, degree=2)
                        for vol in np.moveaxis(atlas.log_priors, -1, 0)])
    ref = np.exp(sampled[:, 0].T)
    ref /= ref.sum(1, keepdims=True)
    raw = sampled[:, 1:].transpose(2, 0, 1)
    expected = ref[..., None] * (raw - (raw*ref[..., None]).sum(axis=1, keepdims=True))
    np.testing.assert_allclose(values, ref, atol=1e-7, rtol=0)
    np.testing.assert_allclose(gradients, expected, atol=5e-7, rtol=0)


@requires_native
def test_fused_maps_partial_slab_and_background(monkeypatch):
    monkeypatch.setenv("FAST_SPM_SEGMENT", "all")
    atlas, points = atlas_and_points(42)
    points[4:6] = [[0, 0, -1], [10, 0, 1]]
    args = (atlas.log_priors, points, atlas.lower_background, atlas.upper_background)
    prior, grad = _sample_tissues_numba(*args, True)
    p, g = native.sample_six(*args, True)
    np.testing.assert_array_equal(p, prior)
    np.testing.assert_array_equal(g, grad)
    data = np.linspace(0., 1., 42)
    model = TissueMixture.initialise(data, prior)
    model.split([1, 1, 2, 3, 4, 2])
    data[0] = np.nan
    data[-1] = 200.
    expected = _posterior(data, prior, *model.parameters(), TISSUE_POSTERIOR)[0]
    result = np.full((2, 7, 5, 6), -1., dtype='f')
    assert native.write_maps(atlas, points, data, model, result, 1, 4)
    np.testing.assert_array_equal(result[:, :, 1:4].reshape(-1, 6), expected.astype('f'))
    np.testing.assert_array_equal(result[:, :, (0, 4)], -1.)


@requires_native
def test_em_blocks_tail_and_underflow(monkeypatch):
    monkeypatch.setenv("FAST_SPM_SEGMENT", "all")
    data = np.linspace(.1, 1., 4099)
    prior = np.full((len(data), 6), 1/6, dtype='f')
    model = TissueMixture.initialise(data, prior)
    model.split([1, 1, 2, 3, 4, 2])
    prior[0, 0] = 0
    data[0] = 200.
    expected = _posterior(data, prior, *model.parameters(), EM_MOMENTS)
    actual = model._evaluate(data, prior, EM_MOMENTS)
    for a, b in zip(actual[1:], expected[1:]):
        np.testing.assert_allclose(a, b, rtol=1e-14, atol=1e-14)


@requires_spm
@pytest.mark.skipif(not native.fmg_library(), reason="Build FMG first")
@pytest.mark.parametrize("cycles", [1, 2])
def test_fmg_pack_and_solver_against_spm(cycles):
    rng = np.random.default_rng(7)
    g = rng.normal(size=(43, 35, 23, 3)).astype('f')
    mom = rng.normal(size=g.shape).astype('f')
    rhs = np.empty_like(g, order='F')
    h = np.empty((*g.shape[:3], 6), dtype='f', order='F')
    _pack_fmg(g, mom, h, rhs)
    x, y, z = np.moveaxis(g, -1, 0)
    np.testing.assert_array_equal(h, np.stack([x*x, y*y, z*z, x*y, x*z, y*z], -1))
    np.testing.assert_array_equal(rhs, g-mom)
    args = (h, rhs, np.array([2., 3., 4.]), np.array([0., 0., .1, .01, .04]))
    ref = run_fmg_orig(*args, cycles=cycles, sweeps=cycles)
    actual = native.fmg(*args, cycles, cycles)
    np.testing.assert_array_equal(actual.view('u4'), ref.view('u4'))


def test_packed_bias_updates_match_dense_design():
    from unittest.mock import Mock
    from fast_spm_fmri.preprocessing.segmentation.model import BiasBasis
    basis = BiasBasis((9, 7, 5), (2, 1, 1), (1., 1., 1.), 6., .01)
    design = np.einsum("ia,jb,kc->ijkabc", *basis.axes).reshape(5, 7, 5, -1)
    rng = np.random.default_rng(57)
    model = Mock()
    model.responsibilities.return_value = (None, 1e6)
    penalty = np.diag(basis.penalty.ravel())
    for _ in range(2):
        mask = rng.random(design.shape[:3]) > .3
        b = design[mask]
        deriv = rng.random((len(b), 2))
        old = basis.coefficients.ravel().copy()
        expected = old + np.linalg.solve(b.T @ (deriv[:, 1:] * b) + penalty,
                                         b.T @ deriv[:, 0] - penalty @ old)
        basis.update(np.ones(len(b)), mask, deriv, model, None, 0., None, 0.)
        np.testing.assert_allclose(basis.coefficients.ravel(), expected, atol=1e-12, rtol=1e-12)
