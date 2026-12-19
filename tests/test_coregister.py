import numpy as np
import pytest

from fast_spm_fmri.preprocessing.coregister import (
    CoregistrationProblem,
    estimate_coregistration,
    powell,
    smooth_uint8,
    to_uint8,
)


def test_powell_finds_quadratic_minimum_with_coupled_parameters():
    target = np.array([1.5, -2.0, 0.5])

    def cost(p):
        d = p - target
        return float(d @ d + 0.5 * d[0] * d[1])

    point, value = powell(np.zeros(3), np.diag([0.4, 0.4, 0.4]), np.array([1e-3, 1e-3, 1e-3]), cost)
    np.testing.assert_allclose(point, target, atol=5e-3)
    assert value == pytest.approx(0.0, abs=1e-4)


def test_to_uint8_scales_to_full_range_and_ignores_hot_spots():
    rng = np.random.default_rng(0)
    data = rng.uniform(0, 100, size=(30, 30, 30))
    data[0, 0, 0] = 2000.0  # one hot voxel must not compress the rest of the range
    out = to_uint8(data, 0.0)
    assert out.dtype == np.uint8
    assert out[0, 0, 0] == 255
    assert np.median(out) > 80


def test_to_uint8_rejects_an_outlier_that_collapses_the_robust_range():
    data = np.random.default_rng(0).uniform(0, 100, size=(30, 30, 30))
    data[0, 0, 0] = 1e6
    with pytest.raises(ValueError, match="collapsed"):
        to_uint8(data, 0.0)


def test_to_uint8_dither_depends_only_on_seed_and_is_bounded():
    data = np.tile(np.arange(40.0), (8, 8, 1)).astype(np.float64)
    a = to_uint8(data, 1.0, seed=5)
    b = to_uint8(data, 1.0, seed=5)
    c = to_uint8(data, 1.0, seed=6)
    np.testing.assert_array_equal(a, b)
    assert np.any(a != c)
    np.testing.assert_array_equal(to_uint8(data, 1.0), to_uint8(data, 1.0, seed=42))
    clean = to_uint8(data, 0.0)
    assert np.abs(a.astype(int) - clean.astype(int)).max() <= 8


def test_to_uint8_preserves_half_away_rounding_and_nonfinite_saturation():
    data = np.array([0.0, 1.0, 2.0, np.nan, np.inf, -np.inf]).reshape(1, 1, -1)
    np.testing.assert_array_equal(to_uint8(data).ravel(), [0, 128, 255, 255, 255, 0])


def test_to_uint8_can_disable_dither_without_removing_stored_integer_step():
    data = np.linspace(0, 2, 1001).reshape(1, 1, -1)
    one = to_uint8(data, 1.0, seed=5, dither=False)
    two = to_uint8(data, 1.0, seed=6, dither=False)
    np.testing.assert_array_equal(one, two)
    assert np.any(one != to_uint8(data, 0.0))
    assert np.any(one != to_uint8(data, 1.0, seed=5))


def test_smooth_uint8_is_identity_when_voxels_are_already_coarser_than_target():
    volume = np.random.default_rng(1).integers(0, 255, size=(6, 7, 8)).astype(np.uint8)
    np.testing.assert_array_equal(smooth_uint8(volume, np.array([3.0, 3.0, 4.0]), 2.0), volume)


def _blobs(shape, seed):
    field = np.random.default_rng(seed).normal(size=shape)
    radius = 12
    weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / 3.0) ** 2)
    weights /= weights.sum()
    for axis in range(field.ndim):
        lines = np.moveaxis(field, axis, -1)
        padded = np.pad(lines, ((0, 0), (0, 0), (radius, radius)), mode="symmetric")
        lines[...] = np.lib.stride_tricks.sliding_window_view(padded, weights.size, axis=-1) @ weights
    field -= field.min()
    return field / field.max() * 1000.0


def test_cost_is_lowest_at_alignment_for_different_contrasts():
    shape = (40, 40, 40)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    reference = _blobs(shape, 3)
    source = (reference / 1000.0) ** 2 * 800.0  # monotone but nonlinear contrast change
    problem = CoregistrationProblem(reference, affine, source, affine, separation_mm=(2,), cost="nmi")
    aligned = problem.cost(np.zeros(6), 2.0)
    for shifted in ([4.0, 0, 0, 0, 0, 0], [0, -4.0, 0, 0, 0, 0], [0, 0, 4.0, 0, 0, 0], [0, 0, 0, 0, 0, 0.1]):
        assert problem.cost(np.array(shifted), 2.0) > aligned


@pytest.mark.parametrize("cost", ["nmi", "mi", "ecc", "ncc"])
def test_all_cost_functions_prefer_the_aligned_pose(cost):
    shape = (40, 40, 40)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    reference = _blobs(shape, 4)
    problem = CoregistrationProblem(reference, affine, reference * 0.7 + 20, affine,
                                    separation_mm=(2,), cost=cost)
    assert problem.cost(np.zeros(6), 2.0) < problem.cost(np.array([5.0, 0, 0, 0, 0, 0]), 2.0)


def test_estimate_recovers_known_header_offset_across_contrasts():
    shape = (48, 48, 48)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    reference = _blobs(shape, 5)
    source = (reference / 1000.0) ** 2 * 800.0
    offset = np.array([3.0, -2.0, 1.5])
    displaced = affine.copy()
    displaced[:3, 3] += offset

    result = estimate_coregistration(reference, affine, source, displaced)
    # The registered source header must land back on the reference geometry.
    np.testing.assert_allclose(result.source_affine[:3, 3], affine[:3, 3], atol=0.4)
    np.testing.assert_allclose(result.source_affine[:3, :3], affine[:3, :3], atol=0.01)
    assert result.cost < -1.0


def test_validation():
    image = np.ones((8, 8, 8))
    affine = np.eye(4)
    with pytest.raises(ValueError, match="cost"):
        CoregistrationProblem(image, affine, image, affine, cost="bad")
    with pytest.raises(ValueError, match="separations"):
        CoregistrationProblem(image, affine, image, affine, separation_mm=(0,))
    with pytest.raises(ValueError, match="3D"):
        CoregistrationProblem(image[0], affine, image, affine)
