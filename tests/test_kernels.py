import numpy as np
import pytest
from numba import get_num_threads

from fast_spm_fmri.kernels.bspline import (
    bspline4_coefficients,
    sample_bspline4,
    sample_bspline4_with_gradient,
)
from fast_spm_fmri.kernels.histogram import RAN_TABLE, joint_histogram


@pytest.mark.parametrize(
    "shape",
    [(4, 5, 6), (1, 5, 6), (4, 1, 6), (4, 5, 1), (1, 1, 6), (1, 5, 1), (4, 1, 1), (1, 1, 1)],
)
def test_degree_four_spline_reconstructs_finite_voxel_samples(shape):
    volume = np.random.default_rng(5).uniform(-1, 1, shape)
    coefficients = np.empty_like(volume)
    bspline4_coefficients(volume, coefficients)

    z, y, x = np.indices(volume.shape, dtype=np.float64) + 1.0
    values = sample_bspline4(coefficients, x.ravel(), y.ravel(), z.ravel())
    np.testing.assert_allclose(values, volume.ravel(), atol=1e-10, rtol=0)


def test_spline_gradient_and_value_share_the_sampling_domain():
    coefficients = np.full((4, 5, 6), 2.0)
    x = np.array([0.94, 0.95, 2.0, 6.05, 6.06])
    y = np.full_like(x, 2.0)
    z = np.full_like(x, 2.0)
    values, *gradients = (np.empty_like(x) for _ in range(4))

    sample_bspline4_with_gradient(coefficients, x, y, z, values, *gradients)

    expected_mask = np.array([True, False, False, False, True])
    np.testing.assert_array_equal(np.isnan(values), expected_mask)
    np.testing.assert_allclose(values[~expected_mask], 2.0, atol=1e-12, rtol=0)
    for gradient in gradients:
        np.testing.assert_array_equal(np.isnan(gradient), expected_mask)
        np.testing.assert_allclose(gradient[~expected_mask], 0.0, atol=1e-12, rtol=0)


def test_joint_histogram_places_identity_samples_in_the_expected_bin():
    fixed = np.full((4, 5, 6), 2, dtype=np.uint8)
    moved = np.zeros_like(fixed)
    matrix = np.eye(4).ravel(order="F")
    step = np.ones(3, dtype=np.float32)
    scratch = np.empty((get_num_threads(), 65536))
    histogram = np.empty(65536)

    joint_histogram(matrix, fixed, moved, step, RAN_TABLE, scratch, histogram)

    assert histogram.sum() == 36
    assert histogram[2 * 256] == 36


@pytest.mark.parametrize("x_step", [0.7, 1.1, 4.0 / 3.0])
def test_joint_histogram_accumulates_fractional_sampling_steps(x_step):
    fixed = np.full((1, 4, 181), 2, dtype=np.uint8)
    moved = np.zeros_like(fixed)
    matrix = np.eye(4).ravel(order="F")
    step = np.array([x_step, 2.0, 1.0], dtype=np.float32)
    scratch = np.empty((get_num_threads(), 65536))
    histogram = np.empty(65536)

    # There is one row and one slice to visit, so the x jitter advances by
    # three table entries per sample. Place the moving image boundary between
    # the accumulated and the index-multiplied positions.
    increments = np.full(512, step[0], dtype=np.float32)
    increments[0] = 1.0
    base = np.add.accumulate(increments)
    base = base[base < np.float32(181) - step[0]]
    index = np.arange(base.size)
    jitter = RAN_TABLE[(3 * index + 1) % 97] * step[0]
    accumulated = base + jitter
    multiplied = (1.0 + index * float(step[0])).astype(np.float32) + jitter
    split = np.argmax(np.abs(accumulated - multiplied))
    matrix[12] = 1.0 - (float(accumulated[split]) + float(multiplied[split])) / 2.0
    accumulated_moved = (accumulated.astype(np.float64) + matrix[12]).astype(np.float32)
    multiplied_moved = (multiplied.astype(np.float64) + matrix[12]).astype(np.float32)
    expected = np.count_nonzero((accumulated_moved >= 1.0) & (accumulated_moved < moved.shape[2]))
    wrong = np.count_nonzero((multiplied_moved >= 1.0) & (multiplied_moved < moved.shape[2]))
    assert expected != wrong

    joint_histogram(matrix, fixed, moved, step, RAN_TABLE, scratch, histogram)

    assert histogram.sum() == expected
    assert histogram[2 * 256] == expected


def test_joint_histogram_rounds_both_interpolation_weights_before_accumulating():
    # One sample at (1.15, 1.15, 1.15) in a unit cube. Use non-binary
    # fractions for the first two axes so the complement rounds in float32.
    fixed = np.zeros((2, 3, 3), dtype=np.uint8)
    moved = np.zeros_like(fixed)
    moved[0, 1, 1] = 1
    matrix = np.eye(4).ravel(order="F")
    step = np.ones(3, dtype=np.float32)
    ran = np.full(97, .15, dtype=np.float32)
    scratch = np.empty((get_num_threads(), 65536))
    histogram = np.empty(65536)
    joint_histogram(matrix, fixed, moved, step, ran, scratch, histogram)
    dx = np.float32(1.15) - np.float32(1)
    fraction = dx * dx
    assert float(np.float32(1) - fraction) != 1. - float(fraction)
    np.testing.assert_array_equal(histogram[:2], [np.float32(1) - fraction, fraction])
