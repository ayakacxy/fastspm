"""Analytic and SPM C comparisons for deformation inversion."""
import ctypes

import numpy as np
import pytest

from fast_spm_fmri.preprocessing.segmentation.inverse import (
    _extrapolate, _membrane_fmg, _rasterize, invert_field,
)
from tools.benchmarks.reference import reference_library_path, run_invdef_orig, run_membrane_orig


def _coordinates(shape):
    return np.moveaxis(np.indices(shape, dtype=np.float32), 0, -1)


def _require_reference():
    lib = reference_library_path()
    if not lib.exists() or not hasattr(ctypes.CDLL(str(lib)), "spm_inverse_orig"):
        pytest.skip("Build the pinned C reference with python -m tools.benchmarks.build_reference")


def test_inverse_uses_world_units_and_preserves_linear_extension():
    native = np.array([[0, -2., 0, 99], [1.25, 0, 0, -34], [0, 0, 3., -28], [0, 0, 0, 1.]])
    atlas = np.diag([-1.5, 1.5, 1.5, 1.])
    atlas[:3, 3] = [90, -120, -80]
    offset = np.array([1.2, -.4, .5])
    scale = np.array([1.5, .8, 1.2])
    field = (_coordinates((9, 10, 11))*scale + offset) @ atlas[:3,:3].T + atlas[:3,3]
    shape = (15, 11, 13)
    expected = ((_coordinates(shape)-offset)/scale) @ native[:3,:3].T + native[:3,3]
    actual = invert_field(field.astype('f'), native, shape, atlas)
    np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=0)


def test_inverse_without_overlap_fails_instead_of_producing_a_field():
    with pytest.raises(ValueError, match="overlap"):
        invert_field(_coordinates((6, 7, 8))+100, np.eye(4), (5, 6, 7), np.eye(4))


def test_extrapolation_preserves_known_voxels():
    field = _coordinates((8, 13, 7))
    field[..., 1] += np.sin(field[..., 2])
    valid = field[..., 0] < 6
    known = field[valid].copy()
    field[~valid] = np.nan
    filled = _extrapolate(field, (1., 2., 1.))
    np.testing.assert_array_equal(filled[valid], known)
    assert np.isfinite(filled).all()


@pytest.mark.parametrize("fold", [False, True])
def test_both_passes_against_spm_invdef(fold):
    _require_reference()
    grid = _coordinates((13, 9, 11))
    grid += np.random.default_rng(42).uniform(-.14, .14, grid.shape)
    if fold:
        # Several cells cover the same targets. Second-pass updates must accumulate.
        grid[6:9, ..., 0] -= 3.4
    shape = (14, 10, 11)
    world = np.diag([-1.25, 2., 1.4, 1.])
    world[:3, 3] = [15, -8, -9]
    ref = run_invdef_orig(grid, shape, world)
    actual = _rasterize(grid.transpose(2, 1, 0, 3).copy(), shape, world)
    np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(ref))
    np.testing.assert_allclose(actual, ref, atol=1e-4, rtol=0, equal_nan=True)


@pytest.mark.parametrize("shape", [(9, 11, 7), (1, 7, 8), (32, 28, 15)])
def test_membrane_fmg_matches_spm_field(shape):
    _require_reference()
    mask = np.zeros(shape, dtype=bool)
    mask[:, :4, :5] = True
    rhs = np.random.default_rng(42).normal(size=(*shape, 3)).astype('f')*mask[..., None]
    spacing = (1.25, 2., 1.5)
    actual = _membrane_fmg(mask, rhs, spacing)
    for axis in range(3):
        expected = run_membrane_orig(mask, rhs[..., axis], spacing)
        np.testing.assert_allclose(actual[..., axis], expected, atol=3e-7, rtol=1e-6)


def test_inverse_rejects_invalid_coordinates():
    field = _coordinates((6, 7, 8))
    with pytest.raises(ValueError, match="three components"):
        invert_field(field[..., :2], np.eye(4), (5, 6, 7), np.eye(4))
    field[0, 0, 0, 2] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        invert_field(field, np.eye(4), (5, 6, 7), np.eye(4))


@pytest.mark.parametrize("permutation", [(0, 1, 2), (1, 0, 2), (2, 1, 0)])
def test_inverse_slab_boundaries_preserve_fold_order(permutation):
    from fast_spm_fmri.preprocessing.segmentation.inverse import _locate

    shape = (6, 5, 4)
    grid = _coordinates(shape)[..., list(permutation)].copy()
    grid[3:, ..., permutation[0]] -= 1.5
    target = tuple(shape[a] for a in permutation)
    world = np.eye(4)
    actual = _rasterize(grid.transpose(2, 1, 0, 3).copy(), target, world)
    expected = np.full((*target, 3), np.nan, np.float32)
    for p in range(2):
        for k, j, i in np.ndindex(3, 4, 5):
            corners = grid[i:i+2, j:j+2, k:k+2].reshape(8, 3, order="F").astype(float)
            for point in np.ndindex(target):
                _locate(corners, (1 - ((i+j+k) & 1)) ^ p, *point, expected, world, i, j, k, p)
    np.testing.assert_array_equal(actual, expected)
