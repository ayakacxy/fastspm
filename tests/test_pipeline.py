import numpy as np
import pytest

from fast_spm_fmri.pipeline import _time_correct, preprocess
from fast_spm_fmri.preprocessing.segmentation.cleanup import clean_tissues, _grow
from fast_spm_fmri.preprocessing.slice_timing import correct_slice_timing


def test_bidirectional_slice_times():
    a = np.random.default_rng(42).normal(size=(3,4,5,12))
    assert _time_correct(a, {}, 2., None)[0] is a
    with pytest.raises(ValueError):
        _time_correct(a, {}, 2., .1)
    result, info = _time_correct(a, {"SliceTiming": [1., .5, 0.], "SliceEncodingDirection": "i-"}, 2., None)
    assert info["reference_seconds"] == 1.
    np.testing.assert_allclose(result, correct_slice_timing(a, 2., [0., .5, 1.], 1., slice_axis=0))


def test_existing_directory(tmp_path):
    with pytest.raises(FileExistsError):
        preprocess(None, None, None, tmp_path)


def test_mrf_and_cleanup():
    p = np.zeros((11,11,11,6), np.float32)
    p[...,1] = 1
    p[5,5,5,:2] = .5
    q = clean_tissues(p, np.eye(4), cleanup=0)
    np.testing.assert_array_equal(q[5,5,5,:2], [69,186])
    np.testing.assert_array_equal(clean_tissues(p, np.eye(4), mrf=0, cleanup=0)[5,5,5,:2], [128,128])
    p[:] = 0
    p[...,5] = 1
    p[5,5,5,[0,5]] = [.8,.2]
    np.testing.assert_array_equal(clean_tissues(p, np.eye(4))[5,5,5], [0,0,0,0,0,255])


def test_clean_gwc_boundary():
    a = np.full((5,5,3), 200, np.uint8)
    b = a.astype(np.int16)
    _grow(a,b,b.copy(),b.copy(),153)
    assert a[0,0,0] == 98
    assert a[2,2,0] == a[2,2,1] == 200


@pytest.mark.parametrize("order", ["C", "F"])
def test_stored_int16_matches_quantisation_rules(order):
    from fast_spm_fmri.pipeline import _stored
    from fast_spm_fmri.io import quantise_like

    values = np.array([np.nan, np.inf, -np.inf, -1e9, 1e9, -1.25, 0., .25, 1.25])
    data = np.resize(values, (65, 64, 16)).copy(order=order)
    np.testing.assert_array_equal(_stored(data, np.int16, .5, 1.),
                                  quantise_like(data, np.int16, .5, 1.))


def test_mrf_skipping_unchanged_neighbourhoods_matches_full_sweeps():
    from fast_spm_fmri.preprocessing.segmentation.cleanup import _sweep

    rng = np.random.default_rng(42)
    p = rng.dirichlet(np.full(6, .15), size=(11, 9, 12)).astype(np.float32)
    full = np.zeros_like(p, dtype=np.uint8)
    flags = np.empty(p.shape[:3], dtype=bool)
    weight = np.array([1., .25, 1.], dtype=np.float32)
    for _ in range(10):
        for parity in (0, 1):
            _sweep(p, full, weight, parity, flags, True)
    actual = clean_tissues(p, np.diag([1., 2., 1., 1.]), cleanup=0)
    np.testing.assert_array_equal(actual, full)
