import numpy as np
import pytest

from fast_spm_fmri.preprocessing.normalise import normalise_volume, resample_deformation, spm_output_grid
from fast_spm_fmri.preprocessing.smooth import smooth_volume, spatial_kernels


def identity_field(shape, affine):
    points = np.indices(shape).reshape(3, -1)
    return (affine[:3, :3] @ points + affine[:3, 3, None]).T.reshape(*shape, 3)


def test_spm_canonical_default_grid():
    shape, affine = spm_output_grid([[-78, -112, -70], [78, 76, 85]], [2, 2, 2])
    assert shape == (79, 95, 79)
    np.testing.assert_array_equal(affine, [[-2, 0, 0, 78], [0, 2, 0, -112],
                                          [0, 0, 2, -70], [0, 0, 0, 1]])


def test_normalise_identity_and_translated_deformation():
    shape = (6, 7, 5)
    affine = np.array([[-2., 0, 0, 10], [0, 2., 0, -4], [0, 0, 3., 7], [0, 0, 0, 1]])
    volume = np.random.default_rng(1).normal(size=shape)
    field = identity_field(shape, affine)
    np.testing.assert_allclose(normalise_volume(volume, affine, field, affine), volume, atol=1e-10)
    translated = field.copy()
    translated[..., 0] -= 2
    result = normalise_volume(volume, affine, translated, affine)
    np.testing.assert_allclose(result[:-1], volume[1:], atol=1e-10)
    assert np.isnan(result[-1]).all()


def test_deformation_grid_affine_and_boundary():
    shape = (4, 5, 6)
    affine = np.diag([2., 3., 4., 1.])
    field = identity_field(shape, affine)
    target = affine.copy()
    target[0, 3] = 1
    result = resample_deformation(field, affine, (3, 5, 6), target)
    np.testing.assert_allclose(result, identity_field((3, 5, 6), target), atol=1e-12)


def test_smooth_boundaries_nonfinite_and_axis_scales():
    volume = np.ones((9, 9, 3))
    kernels = spatial_kernels(np.diag([2., 2., 4., 1.]), (4, 4, 0))
    result = smooth_volume(volume, kernels)
    assert result[4, 4, 0] == pytest.approx(result[4, 4, 2])
    assert result[0, 0, 1] < result[4, 4, 1]
    volume[4, 4, 1] = np.nan
    assert np.isfinite(smooth_volume(volume, kernels)).all()
    np.testing.assert_allclose(smooth_volume(np.ones((4, 4, 3)), spatial_kernels(np.eye(4), 0)), 1)


def test_slice_timing_zero_shift_and_independent_reference():
    from fast_spm_fmri.preprocessing.slice_timing import correct_slice_timing

    data = np.random.default_rng(12).normal(size=(3, 2, 3, 8))
    result = correct_slice_timing(data, 2.0, [0, .5, 1], 0)
    np.testing.assert_allclose(result[:, :, 0], data[:, :, 0], atol=1e-12)
    nfft = 16
    vector = data[0, 0, 1]
    padded = np.concatenate((vector, np.linspace(vector[-1], vector[0], nfft - len(vector))))
    phi = np.zeros(nfft)
    phi[1:nfft//2 + 1] = -0.25 * 2 * np.pi * np.arange(1, nfft//2 + 1) / nfft
    phi[nfft//2 + 1:] = -phi[1:nfft//2][::-1]
    expected = np.fft.ifft(np.fft.fft(padded) * np.exp(1j * phi)).real[:len(vector)]
    np.testing.assert_allclose(result[0, 0, 1], expected, atol=1e-12)


def test_slice_timing_multiple_simultaneous_slices_and_validation():
    from fast_spm_fmri.preprocessing.slice_timing import correct_slice_timing

    data = np.tile(np.arange(5.0), (2, 3, 2, 1))
    result = correct_slice_timing(data, 1.0, [.2, .2], 0)
    np.testing.assert_allclose(result[:, :, 0], result[:, :, 1])
    with pytest.raises(ValueError):
        correct_slice_timing(data, 1.0, [0, 1.1], 0)


def test_normalise_cli_roundtrip_4d(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys

    import nibabel as nib

    shape = (6, 7, 5)
    affine = np.array([[-2., 0, 0, 10], [0, 2., 0, -4], [0, 0, 2., -2], [0, 0, 0, 1]])
    data = np.random.default_rng(8).normal(size=(*shape, 3)).astype(np.float32)
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm", "sec")
    image.header.set_zooms((2, 2, 2, 1.8))
    src = tmp_path / "src.nii"
    deformation = tmp_path / "y.nii"
    output = tmp_path / "result.nii.gz"
    nib.save(image, src)
    nib.save(nib.Nifti1Image(identity_field(shape, affine)[..., None, :].astype(np.float32), affine), deformation)
    source_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ, NUMBA_NUM_THREADS="2", PYTHONPATH=source_dir)
    subprocess.run([sys.executable, "-m", "fast_spm_fmri.cli", "normalise", str(src), str(deformation),
                    str(output), "--voxel-size", "2", "2", "2", "--bounding-box",
                    "0", "-4", "-2", "10", "8", "6"], env=env, check=True)
    actual = nib.load(output)
    np.testing.assert_allclose(actual.get_fdata(), data, atol=1e-5)
    np.testing.assert_array_equal(actual.affine, affine)
    assert actual.header.get_zooms()[3] == pytest.approx(1.8)


@pytest.mark.parametrize("order", ["C", "F"])
def test_smooth_streaming_matches_scalar_stencil_for_wide_kernels(order):
    from fast_spm_fmri.preprocessing.smooth import spatial_kernels, smooth_volume

    kernels = spatial_kernels(np.eye(4), (2., 4., 6.))
    values = np.random.default_rng(42).normal(size=(7, 8, 5)).copy(order=order)
    values[0, 0, 0] = np.nan
    expected = np.nan_to_num(values)
    for axis, kernel in enumerate(kernels):
        src = np.moveaxis(expected, axis, -1)
        dst = np.zeros_like(src)
        for pos in range(src.shape[-1]):
            mass = 0.
            for tap, w in enumerate(kernel):
                index = pos + len(kernel)//2 - tap
                if 0 <= index < src.shape[-1]:
                    dst[..., pos] += w * src[..., index]
                    mass += w
            if axis == 2:
                dst[..., pos] /= mass
        expected = np.moveaxis(dst, -1, axis)
    np.testing.assert_array_equal(smooth_volume(values, kernels), expected)
