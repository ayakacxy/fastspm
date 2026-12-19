import nibabel as nib
from nibabel.affines import apply_affine
import numpy as np
import pytest

import fast_spm_fmri.pipeline as pipeline
from fast_spm_fmri.io import quantise_like
from fast_spm_fmri.preprocessing.normalise import spm_output_grid


def test_quantise_like_follows_spm_file_array_assignment():
    values = np.array([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, np.nan, np.inf, -np.inf, 40000.0, -40000.0])
    stored = quantise_like(values, np.int16)
    assert stored.dtype == np.int16
    # Ties round away from zero; nonfinite becomes zero; out-of-range values saturate.
    np.testing.assert_array_equal(stored, [1, 2, 3, -1, -2, -3, 0, 0, 0, 32767, -32768])


def test_quantise_like_removes_intercept_and_divides_slope_before_rounding():
    stored = quantise_like(np.array([10.0, 11.0, 12.5]), np.int16, slope=2.0, intercept=10.0)
    np.testing.assert_array_equal(stored, [0, 1, 1])  # 0, 0.5 -> 1, 1.25 -> 1


def test_quantise_like_only_casts_floating_storage():
    values = np.array([0.5, np.nan, 1e-3])
    stored = quantise_like(values, np.float32)
    assert stored.dtype == np.float32
    np.testing.assert_array_equal(np.isnan(stored), [False, True, False])
    np.testing.assert_array_equal(stored[[0, 2]], np.array([0.5, 1e-3], dtype=np.float32))


def _write_identity_case(tmp_path, data):
    shape = data.shape[:3]
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    points = np.moveaxis(np.indices(shape, dtype=float), 0, -1)
    field = apply_affine(affine, points).astype(np.float32)
    source = tmp_path / "bold.nii"
    deformation = tmp_path / "y_t1.nii"
    nib.save(nib.Nifti1Image(data, affine), source)
    nib.save(nib.Nifti1Image(field[..., None, :], affine), deformation)
    return source, deformation, affine


def test_integer_input_keeps_dtype_and_writes_zero_outside_the_field(tmp_path):
    rng = np.random.default_rng(3)
    data = rng.integers(1, 100, size=(3, 4, 5, 2)).astype(np.int16)
    source, deformation, affine = _write_identity_case(tmp_path, data)
    output = tmp_path / "warped.nii"
    # A box larger than the source field of view forces voxels outside the deformation.
    box = ((-8, -2, -2), (0, 8, 10))
    pipeline.normalise_and_smooth(source, deformation, output, bounding_box=box)

    image = nib.load(output)
    assert image.get_data_dtype() == np.dtype(np.int16)
    result = np.asarray(image.dataobj)
    assert not np.any(np.isnan(result.astype(float)))
    shape, out_affine = spm_output_grid(box, (2, 2, 2))
    assert result.shape[:3] == shape
    inside = outside = 0
    for index in np.ndindex(shape):
        voxel = np.rint(np.linalg.solve(affine, out_affine @ [*index, 1])[:3]).astype(int)
        in_field = np.all(voxel >= 0) and np.all(voxel < data.shape[:3])
        if in_field:
            inside += 1
            np.testing.assert_array_equal(result[index], data[tuple(voxel)])
        else:
            outside += 1
            np.testing.assert_array_equal(result[index], 0)
    assert inside and outside


def test_float_output_dtype_keeps_nan_outside(tmp_path):
    data = np.random.default_rng(4).integers(1, 100, size=(3, 4, 5)).astype(np.int16)
    source, deformation, _ = _write_identity_case(tmp_path, data)
    output = tmp_path / "warped.nii"
    pipeline.normalise_and_smooth(source, deformation, output, bounding_box=((-8, -2, -2), (0, 8, 10)),
                                  output_dtype="float32")
    image = nib.load(output)
    assert image.get_data_dtype() == np.dtype(np.float32)
    assert np.isnan(np.asarray(image.dataobj)).any()


def test_smoothing_runs_on_the_rounded_normalised_values(tmp_path):
    # With a unit step edge, smoothing the stored integers differs from smoothing the raw
    # interpolation, so the two-stage rounding is observable in the first step's output.
    data = np.zeros((8, 8, 8), dtype=np.int16)
    data[4:] = 7
    source, deformation, _ = _write_identity_case(tmp_path, data)
    smoothed = tmp_path / "smoothed.nii"
    pipeline.normalise_and_smooth(source, deformation, smoothed, bounding_box=((-14, 0, 0), (0, 14, 14)),
                                  fwhm_mm=(4, 4, 4))
    result = np.asarray(nib.load(smoothed).dataobj)
    assert result.dtype == np.int16
    assert result.min() >= 0 and result.max() <= 7


def test_integer_output_preserves_nonunit_scaling(tmp_path):
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    image = nib.Nifti1Image(np.ones((3, 4, 5), dtype=np.int16), affine)
    image.header.set_data_dtype(np.int16)
    image.header.set_slope_inter(2.0, 0.0)
    source = tmp_path / "scaled.nii"
    nib.save(image, source)
    _, deformation, _ = _write_identity_case(tmp_path, np.ones((3, 4, 5), dtype=np.int16))
    pipeline.normalise_and_smooth(source, deformation, tmp_path / "out.nii",
                                  bounding_box=((-4, 0, 0), (0, 6, 8)))
    result = nib.load(tmp_path/"out.nii")
    assert result.dataobj.slope == 2 and result.get_data_dtype() == np.int16
    np.testing.assert_array_equal(result.get_fdata(), image.get_fdata()*2)


@pytest.mark.parametrize("dtype", [np.int16, np.float32])
def test_slice_output_is_reloaded_in_original_storage(tmp_path, dtype):
    raw = np.arange(3*4*5*8).reshape(3,4,5,8).astype(dtype)
    image = nib.Nifti1Image(raw, np.eye(4))
    image.header.set_slope_inter(2., -7.)
    image.header.set_xyzt_units("mm", "sec")
    image.header.set_zooms((1,1,1,2))
    image.header["slice_code"] = 5
    nib.save(image, tmp_path/"raw.nii")
    source = pipeline.load_nifti(tmp_path/"raw.nii")
    corrected = source.frames()+.25
    pipeline._save_bold(tmp_path/"a.nii", corrected, source, source.affine)
    a = pipeline.load_nifti(tmp_path/"a.nii")
    assert a.header["slice_code"] == 0
    assert a.data_dtype == dtype and a.tr_seconds == 2.
    assert (a.metadata.slope, a.metadata.intercept) == (2., -7.)
    np.testing.assert_array_equal(a.frames(), source.frames() if dtype == np.int16 else corrected)


@pytest.mark.parametrize("frames", [None, 3])
def test_save_normalised_before_smoothing(tmp_path, frames):
    shape = (8, 8, 8) if frames is None else (8, 8, 8, frames)
    data = np.random.default_rng(42).integers(0, 100, size=shape, dtype=np.int16)
    source, deformation, _ = _write_identity_case(tmp_path, data)
    box = ((-14, 0, 0), (0, 14, 14))
    pipeline.normalise_and_smooth(source, deformation, tmp_path/"s.nii", bounding_box=box,
                                  normalised_path=tmp_path/"w.nii", fwhm_mm=(4,4,4))
    pipeline.normalise_and_smooth(source, deformation, tmp_path/"ref.nii", bounding_box=box)
    np.testing.assert_array_equal(nib.load(tmp_path/"w.nii").dataobj, nib.load(tmp_path/"ref.nii").dataobj)


def test_native_spatial_groups_and_tail(tmp_path, monkeypatch):
    from fast_spm_fmri.kernels import spatial
    if spatial._kernel() is None:
        pytest.skip("Build spatial first")
    rng = np.random.default_rng(123)
    data = rng.integers(-32768, 32768, size=(9, 7, 5, 9), dtype=np.int16)
    source, field, _ = _write_identity_case(tmp_path, data)
    for flag in ("0", "1"):
        monkeypatch.setenv("FAST_SPM_SPATIAL", flag)
        pipeline.normalise_and_smooth(
            source, field, tmp_path/f"s{flag}.nii", bounding_box=((-18, -2, 0), (0, 14, 10)),
            normalised_path=tmp_path/f"w{flag}.nii", fwhm_mm=(3, 6, 4))
    for prefix in ("s", "w"):
        assert (tmp_path/f"{prefix}0.nii").read_bytes() == (tmp_path/f"{prefix}1.nii").read_bytes()
