import nibabel as nib
from nibabel.affines import apply_affine
import numpy as np
import pytest

from fast_spm_fmri.io import (
    load_deformation,
    load_nifti,
    nibabel_affine_to_spm,
    pull_affine,
    save_nifti,
    spm_affine_to_nibabel,
)


def _scaled_run(tmp_path):
    path = tmp_path / "bold.nii.gz"
    values = np.arange(24, dtype=np.int16).reshape(2, 3, 2, 2)
    qform = np.diag([-0.002, 0.003, 0.004, 1.0])
    sform = qform.copy()
    sform[0, 3] = 0.010
    image = nib.Nifti1Image(values, sform)
    image.set_sform(sform, "aligned")
    image.set_qform(qform, "scanner")
    image.header.set_xyzt_units("meter", "msec")
    image.header.set_zooms((0.002, 0.003, 0.004, 1750.0))
    image.header.set_slope_inter(2.5, -7.0)
    image.header.set_dim_info(freq=0, phase=1, slice=2)
    image.header["slice_code"] = 1
    image.header["slice_duration"] = 875.0
    nib.save(image, path)
    return path, values


def test_load_scaled_4d_run_with_units_and_form_override(tmp_path):
    path, values = _scaled_run(tmp_path)
    volume = load_nifti(path)
    qform = load_nifti(path, affine_preference="qform")
    assert volume.shape == (2, 3, 2, 2)
    assert volume.tr_seconds == 1.75
    assert volume.metadata.affine_source == "sform"
    assert qform.metadata.affine_source == "qform"
    assert volume.metadata.qform_code == 1
    assert volume.metadata.sform_code == 2
    assert volume.metadata.slope == 2.5
    assert volume.metadata.intercept == -7.0
    np.testing.assert_allclose(volume.metadata.sform[0, 3], 0.010)
    np.testing.assert_allclose(volume.affine[:3, :3], np.diag([-2.0, 3.0, 4.0]))
    np.testing.assert_allclose(volume.affine[:3, 3], (10.0, 0.0, 0.0))
    np.testing.assert_allclose(qform.affine[:3, 3], (0.0, 0.0, 0.0))
    frame = volume.frame(1, dtype=np.float32)
    assert frame.dtype == np.float32
    np.testing.assert_array_equal(frame, values[..., 1] * 2.5 - 7.0)
    np.testing.assert_array_equal(volume.frames(0, 2), values * 2.5 - 7.0)
    with pytest.raises(IndexError, match="Frame index"):
        volume.frame(2)
    with pytest.raises(IndexError, match="Frame range"):
        volume.frames(1, 3)


def test_qform_fallback_and_missing_tr(tmp_path):
    path = tmp_path / "t1.nii"
    image = nib.Nifti2Image(np.zeros((2, 3, 4), dtype=np.float32), np.eye(4))
    image.set_sform(None, 0)
    image.set_qform(np.eye(4), 1)
    nib.save(image, path)
    volume = load_nifti(path)
    assert volume.tr_seconds is None
    assert volume.metadata.affine_source == "qform"
    assert volume.metadata.sform is None
    np.testing.assert_array_equal(volume.frame(), np.zeros((2, 3, 4)))
    assert volume.frames().shape == (2, 3, 4, 1)
    with pytest.raises(ValueError, match="sform is missing or invalid"):
        load_nifti(path, affine_preference="sform")

    image.set_qform(None, 0)
    nib.save(image, path)
    volume = load_nifti(path)
    assert volume.metadata.affine_source == "fallback"
    np.testing.assert_array_equal(volume.affine, image.header.get_base_affine())


def test_output_preserves_timing_and_writes_authoritative_geometry(tmp_path):
    path, values = _scaled_run(tmp_path)
    volume = load_nifti(path)
    normalized = tmp_path / "output" / "bold.nii.gz"
    affine = volume.affine.copy()
    affine[0, 1] = 0.25
    scaled = values * 2.5 - 7.0
    save_nifti(normalized, scaled, affine=affine, like=volume, space_code=4)
    output = load_nifti(normalized)
    np.testing.assert_allclose(output.affine, affine, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(output.frames(), scaled)
    assert output.header.get_data_dtype() == np.dtype(np.float32)
    assert output.header.get_dim_info() == (None, None, None)
    assert output.header.get_xyzt_units() == ("mm", "msec")
    assert output.header["slice_code"] == 0
    assert output.metadata.qform_code == 0
    assert output.metadata.sform_code == 4
    assert output.metadata.slope == 1.0
    assert output.metadata.intercept == 0.0
    assert output.tr_seconds == volume.tr_seconds


def test_same_grid_output_keeps_transform_codes_and_nonstandard_timing(tmp_path):
    path, _ = _scaled_run(tmp_path)
    volume = load_nifti(path)
    target = tmp_path / "copy.nii"
    save_nifti(target, volume.frames(), affine=volume.affine, like=volume)
    output = load_nifti(target)
    assert output.metadata.qform_code == volume.metadata.qform_code
    assert output.metadata.sform_code == volume.metadata.sform_code
    assert output.header.get_dim_info() == (0, 1, 2)
    assert output.header["slice_duration"] == 875.0
    np.testing.assert_allclose(output.metadata.qform, volume.metadata.qform * [[1000], [1000], [1000], [1]])
    np.testing.assert_allclose(output.affine, volume.affine, rtol=0, atol=1e-6)


def test_failed_save_keeps_previous_target(tmp_path, monkeypatch):
    path = tmp_path / "image.nii"
    original = np.zeros((2, 2, 2))
    save_nifti(path, original, affine=np.eye(4))
    contents = path.read_bytes()

    def broken_save(image, destination):
        destination.write_bytes(b"partial file")
        raise OSError("simulated failure")

    monkeypatch.setattr(nib, "save", broken_save)
    with pytest.raises(OSError, match="simulated failure"):
        save_nifti(path, np.ones((2, 2, 2)), affine=np.eye(4))
    assert path.read_bytes() == contents
    assert list(tmp_path.iterdir()) == [path]


def test_spm_absolute_world_coordinates_and_grid_use_distinct_units(tmp_path):
    path = tmp_path / "y_t1.nii"
    coordinates = np.moveaxis(np.indices((2, 3, 4), dtype=np.float32), 0, -1) + 10
    grid = np.diag([0.002, 0.003, 0.004, 1.0])
    image = nib.Nifti1Image(coordinates[..., None, :], grid)
    image.header.set_xyzt_units("meter")
    nib.save(image, path)

    result, affine = load_deformation(path)
    np.testing.assert_array_equal(result, coordinates)
    np.testing.assert_allclose(affine, np.diag([2.0, 3.0, 4.0, 1.0]))
    with pytest.raises(ValueError, match="3D or 4D"):
        load_nifti(path)
    bad_path = tmp_path / "not_deformation.nii"
    nib.save(nib.Nifti1Image(np.zeros((2, 3, 4)), np.eye(4)), bad_path)
    with pytest.raises(ValueError, match="deformation"):
        load_deformation(bad_path)


def test_one_based_round_trip_and_pull_affine_match_explicit_world_mapping():
    source = np.array([[-2.0, 0.1, 0.0, 10.0], [0.0, 3.0, 0.3, 2.0],
                       [0.2, 0.0, 4.0, -5.0], [0.0, 0.0, 0.0, 1.0]])
    target = np.diag([1.5, 2.0, 1.0, 1.0])
    source_spm = nibabel_affine_to_spm(source)
    np.testing.assert_allclose(spm_affine_to_nibabel(source_spm), source, atol=1e-13)
    points = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 5.0]])
    np.testing.assert_allclose(apply_affine(source_spm, points + 1), apply_affine(source, points))
    moving_points = apply_affine(pull_affine(source, target), points)
    np.testing.assert_allclose(apply_affine(source, moving_points), apply_affine(target, points), atol=1e-13)
    with pytest.raises(ValueError, match="invertible"):
        pull_affine(np.diag([1.0, 0.0, 1.0, 1.0]), target)


def test_registered_copy_preserves_scanner_space_and_native_units(tmp_path):
    path, values = _scaled_run(tmp_path)
    original = load_nifti(path)
    registered = original.affine.copy()
    registered[:3, 3] += [1., 2., 3.]
    target = tmp_path/"registered.nii"
    original.save_registered(target, registered)
    actual = load_nifti(target)
    np.testing.assert_allclose(actual.affine, registered, atol=1e-6)
    np.testing.assert_allclose(actual.metadata.qform, original.metadata.qform)
    np.testing.assert_array_equal(nib.load(target).dataobj.get_unscaled(), values)
    np.testing.assert_array_equal(actual.frames(), original.frames())


def test_sidecar_tr_is_used_for_writing_when_header_unit_is_unknown(tmp_path):
    from fast_spm_fmri.pipeline import _with_repetition_time, _save_bold

    path, values = _scaled_run(tmp_path)
    with pytest.raises(ValueError, match="RepetitionTime"):
        _with_repetition_time(load_nifti(path), {"RepetitionTime": 2.})
    raw = tmp_path/"raw.nii"
    nib.save(nib.Nifti1Image(values, np.eye(4)), raw)
    bold = _with_repetition_time(load_nifti(raw), {"RepetitionTime": 1.25})
    _save_bold(tmp_path/"abold.nii", bold.frames(), bold, bold.affine)
    assert load_nifti(tmp_path/"abold.nii").tr_seconds == 1.25
