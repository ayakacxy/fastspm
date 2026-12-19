import numpy as np
import pytest

from fast_spm_fmri.io import quantise_like
from fast_spm_fmri.preprocessing.realign import reslice_realign


def test_reslice_identity_preserves_values_and_mean():
    rng = np.random.default_rng(10)
    data = rng.integers(10, 500, size=(8, 9, 7, 4)).astype(np.float64)
    affine = np.diag([-3.0, 3.0, 4.0, 1.0])
    affines = np.repeat(affine[None], 4, axis=0)

    out = reslice_realign(data, affines, interpolation=4, mask=True, mean=True, which=2)
    assert out.resliced.shape == data.shape
    assert out.mask.all()
    np.testing.assert_allclose(out.resliced, data, atol=1e-10)
    np.testing.assert_allclose(out.mean, data.mean(axis=-1), atol=1e-10)


def test_reslice_common_mask_and_which_modes():
    shape = (8, 8, 6)
    data = np.ones((*shape, 3), dtype=np.float64) * 100.0
    base = np.diag([-2.0, 2.0, 2.0, 1.0])
    affines = np.repeat(base[None], 3, axis=0)
    # Shift frame 1 by +2 mm along X (1 voxel), leaving one edge slice outside FOV.
    affines[1, 0, 3] += 2.0

    out_masked = reslice_realign(data, affines, interpolation=1, mask=True, mean=True, which=2)
    assert not out_masked.mask[-1].any()
    assert out_masked.mask[:-1].all()
    assert np.isnan(out_masked.resliced[-1]).all()
    np.testing.assert_array_equal(quantise_like(out_masked.resliced[-1], np.int16), 0)

    out_mean_only = reslice_realign(data, affines, interpolation=1, mask=True, mean=True, which=0)
    assert out_mean_only.resliced is None
    assert out_mean_only.mean is not None

    out_skip_first = reslice_realign(data, affines, interpolation=1, mask=True, mean=False, which=1)
    assert out_skip_first.resliced.shape == (*shape, 2)
    assert out_skip_first.mean is None


def test_reslice_validation():
    data = np.ones((4, 4, 4, 2))
    affines = np.repeat(np.eye(4)[None], 2, axis=0)
    with pytest.raises(ValueError, match="interpolation"):
        reslice_realign(data, affines, interpolation=3)
    with pytest.raises(ValueError, match="which"):
        reslice_realign(data, affines, which=5)
    with pytest.raises(ValueError, match="affines"):
        reslice_realign(data, affines[:1])


@pytest.mark.parametrize("shape", [(8, 7, 1), (9, 1, 8), (1, 9, 7)])
def test_reslice_singleton_does_not_apply_extra_spline_gain(shape):
    data = np.random.default_rng(42).normal(size=(*shape, 2))
    affines = np.repeat(np.eye(4)[None], 2, axis=0)
    result = reslice_realign(data, affines, interpolation=4)
    np.testing.assert_allclose(result.resliced, data, atol=1e-10)


@pytest.mark.parametrize("degree", [2, 4])
def test_realign_two_pass_identical_frames(degree):
    from fast_spm_fmri.preprocessing.realign import estimate_realign
    a = np.random.default_rng(42).uniform(10, 50, (10, 11, 9))
    data = np.repeat(a[..., None], 3, axis=-1)
    result, = estimate_realign(data, np.eye(4), quality=1, interpolation=degree)
    np.testing.assert_allclose(result.motion_parameters, 0., atol=1e-9)


def test_quadratic_taps_match_mirror_at_both_edges():
    from fast_spm_fmri.preprocessing.realign import _quadratic_indices
    from fast_spm_fmri.kernels.bspline import mirror_idx

    for size in (1, 2, 3, 64):
        for start in range(-1, size - 1):
            assert _quadratic_indices(start, size) == tuple(mirror_idx(start+j, size) for j in range(3))


@pytest.mark.parametrize("start,stop,workers", [(0, 152, 10), (1, 152, 10), (1, 4, 10), (0, 9, 1)])
def test_frame_partitions_are_balanced_and_contiguous(start, stop, workers):
    from fast_spm_fmri.preprocessing.realign import _frame_range

    frames = [range(*_frame_range(worker, workers, start, stop)) for worker in range(workers)]
    assert [i for chunk in frames for i in chunk] == list(range(start, stop))
    lengths = list(map(len, frames))
    assert max(lengths) - min(lengths) <= 1


@pytest.mark.parametrize("shape", [(1, 4, 6), (3, 2, 2), (5, 7, 9)])
def test_padded_quadratic_matches_mirror_sampling(shape):
    from fast_spm_fmri.preprocessing.realign import _sample_padded_d2, _sample_point_d2

    rng = np.random.default_rng(42)
    c = rng.normal(size=shape)
    padded = np.pad(c, 1, mode="reflect")
    edge = np.array(shape[::-1]) - 1
    for xyz in [np.zeros(3), edge, *list(rng.random((20, 3)) * edge)]:
        assert _sample_padded_d2(padded, *xyz) == _sample_point_d2(c, *shape[::-1], *xyz)
