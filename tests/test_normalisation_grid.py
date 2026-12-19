import nibabel as nib
from nibabel.affines import apply_affine
import numpy as np
import pytest

import fast_spm_fmri.pipeline as pipeline
from fast_spm_fmri.preprocessing.normalise import (
    apply_normalisation,
    normalise_volume,
    prepare_normalisation,
)


def test_prepared_grid_reuses_fractional_points_and_boundary_mask():
    shape = (5, 6, 7)
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    points = np.moveaxis(np.indices(shape, dtype=float), 0, -1)
    points[..., 0] += 0.5
    field = apply_affine(affine, points).astype(np.float32)
    frames = np.random.default_rng(11).normal(size=(2, *shape))

    grid = prepare_normalisation(shape, affine, field, affine)
    assert grid.mask[:-1].all()
    assert not grid.mask[-1].any()
    for frame in frames:
        expected = normalise_volume(frame, affine, field, affine)
        np.testing.assert_array_equal(apply_normalisation(frame, grid), expected)
    with pytest.raises(ValueError, match="frame with shape"):
        apply_normalisation(frames[0, :-1], grid)


def test_normalisation_pipeline_prepares_sampling_once_for_all_frames(tmp_path, monkeypatch):
    shape = (3, 4, 5)
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    points = np.moveaxis(np.indices(shape, dtype=float), 0, -1)
    field = apply_affine(affine, points).astype(np.float32)
    data = np.random.default_rng(7).normal(size=(*shape, 3)).astype(np.float32)
    source = tmp_path / "bold.nii"
    deformation = tmp_path / "y_t1.nii"
    output = tmp_path / "warped.nii"
    nib.save(nib.Nifti1Image(data, affine), source)
    nib.save(nib.Nifti1Image(field[..., None, :], affine), deformation)

    grids = []

    def count_preparations(*args, **kwargs):
        grid = prepare_normalisation(*args, **kwargs)
        grids.append(grid)
        return grid

    monkeypatch.setattr(pipeline, "prepare_normalisation", count_preparations)
    pipeline.normalise_and_smooth(source, deformation, output,
                                  bounding_box=((-4, 0, 0), (0, 6, 8)))

    assert len(grids) == 1
    np.testing.assert_allclose(nib.load(output).get_fdata(), data, atol=1e-6, rtol=1e-6)
