import nibabel as nib
import numpy as np
import pytest

from fast_spm_fmri.io import load_deformation
from fast_spm_fmri.preprocessing.segmentation import segment_t1
from fast_spm_fmri.preprocessing.segmentation.atlas import TissueAtlas, _affine_from_parameters, _affine_parameters
from fast_spm_fmri.preprocessing.segmentation.numerics import (
    CosineTransform, cubic_coefficients, cubic_interpolate, cubic_interpolate_grid, linear_interpolate,
)
from fast_spm_fmri.preprocessing.segmentation.warp import (
    _adjoint_difference, _central_difference, interpolate_displacement, invert_displacement,
)


def test_cosine_transform_matches_orthogonal_basis():
    data = np.random.default_rng(42).normal(size=(5, 4, 3))
    transform = CosineTransform(data.shape)
    coords = np.arange(5)[None, :] + .5
    freq = np.arange(5)[:, None]
    basis = np.cos(np.pi * coords * freq / 5) * np.sqrt(2 / 5)
    basis[0] /= np.sqrt(2)
    np.testing.assert_allclose(CosineTransform((5,)).forward(data), np.einsum("ij,jkl->ikl", basis, data), atol=1e-13)
    np.testing.assert_allclose(transform.inverse(transform.forward(data)), data, atol=1e-13)


def test_linear_sampling_and_nonzero_inverse():
    x, y, z = np.indices((5, 6, 7))
    points = np.array([[1.25, 2.5, 3.75], [-1., 2., 3.]])
    np.testing.assert_allclose(linear_interpolate(2*x+3*y+4*z, points), [25., 18.])
    field = np.stack((x * .1, y * 0., z * 0.), axis=-1).astype(np.float32)
    recovered = invert_displacement(field, points)
    np.testing.assert_allclose(recovered + interpolate_displacement(field, recovered), points, atol=1e-4)


def test_cubic_displacement_recovers_coarse_samples_and_inverts():
    shape = (5, 6, 7)
    rng = np.random.default_rng(42)
    field = rng.normal(scale=.03, size=(*shape, 3)).astype(np.float32)
    grid = np.moveaxis(np.indices(shape, dtype=np.float64), 0, -1)
    coefficients = cubic_coefficients(field)
    np.testing.assert_allclose(cubic_interpolate(coefficients, grid), field, atol=1e-7)
    dense_shape = (9, 11, 22)
    stride = (2, 2, 3)
    dense = np.moveaxis(np.indices(dense_shape, dtype=np.float64), 0, -1) / stride
    np.testing.assert_allclose(cubic_interpolate_grid(coefficients, dense_shape, stride),
                               cubic_interpolate(coefficients, dense), atol=1e-7)
    points = np.array([[.25, 2.3, 5.81], [2.8, 1.6, .2]])
    recovered = invert_displacement(field, points, coefficients=coefficients)
    np.testing.assert_allclose(recovered + cubic_interpolate(coefficients, recovered), points, atol=1e-5)


def test_affine_parameters_preserve_rotation_and_stretch():
    parameters = np.array([9., -12., 6., .3, -.12, .18, -.1, .08, .02, .15, -.05, .02])
    matrix = _affine_from_parameters(parameters)
    np.testing.assert_allclose(_affine_parameters(matrix), parameters, atol=1e-12)


def test_elastic_cross_derivatives_are_adjoint_at_boundaries():
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, 4, 5, 7))
    for axis in range(3):
        np.testing.assert_allclose(
            np.vdot(_central_difference(a, axis), b), np.vdot(a, _adjoint_difference(b, axis)), atol=1e-12,
        )


def test_tpm_gradient_includes_probability_normalization():
    rng = np.random.default_rng(42)
    coefficients = np.log(rng.uniform(.05, .9, size=(6, 7, 8, 6))).astype(np.float32)
    atlas = TissueAtlas(coefficients, np.eye(4), np.ones(6), np.ones(6))
    points = np.array([[1.25, 2.2, 3.15], [3.18, 3.1, 4.21]])
    sampled, gradient = atlas.sample_with_gradient(points)
    np.testing.assert_allclose(sampled, atlas.sample(points))
    for axis in range(3):
        offset = 1e-3 * np.eye(3)[axis]
        finite_difference = (atlas.sample(points + offset) - atlas.sample(points - offset)) / 2e-3
        np.testing.assert_allclose(gradient[..., axis], finite_difference, atol=3e-5)
    np.testing.assert_allclose(gradient.sum(axis=1), 0, atol=1e-7)


@pytest.mark.parametrize("solver", ["fmg", "fmg-fast"])
def test_segment_writes_normaliser_compatible_fields_and_probabilities(tmp_path, solver):
    shape = (14, 13, 12)
    grid = np.indices(shape, dtype=np.float32)
    tissue = np.minimum((grid[0] * 6 / shape[0]).astype(int), 5)
    priors = (np.eye(6, dtype=np.float32)[tissue] + .003) / 1.018
    analogue = 60 + 25 * tissue + 4 * np.sin(grid[1])
    affine = np.diag([2., 2., 2., 1.])
    input_file, atlas_file = tmp_path / "t1.nii", tmp_path / "tpm.nii"
    nib.save(nib.Nifti1Image(analogue.astype(np.float32), affine), input_file)
    nib.save(nib.Nifti1Image(priors, affine), atlas_file)
    output = segment_t1(input_file, atlas_file, tmp_path / "out", initial_affine=np.eye(4),
                         iterations=3, sample_mm=2., warp_solver=solver)
    forward, fm = load_deformation(output / "y_t1.nii")
    reverse, rm = load_deformation(output / "iy_t1.nii")
    np.testing.assert_array_equal(fm, affine)
    np.testing.assert_array_equal(rm, affine)
    assert forward.shape == reverse.shape == (*shape, 3)
    assert np.isfinite(reverse).all()
    np.testing.assert_allclose(forward[6, 6, 6], [12, 12, 12], atol=2)
    maps = np.stack([nib.load(output / f"c{k}t1.nii").get_fdata() for k in range(1, 7)])
    np.testing.assert_allclose(maps.sum(axis=0), 1, atol=1e-6)
    assert np.mean(maps.argmax(axis=0) == tissue) > .8
    bias = nib.load(output / "BiasField_t1.nii").get_fdata()
    corrected = nib.load(output / "mt1.nii").get_fdata()
    np.testing.assert_allclose(corrected, analogue * bias, rtol=1e-6)


def test_fused_mixture_matches_vectorized_posterior_and_moments():
    from copy import deepcopy

    from fast_spm_fmri.preprocessing.segmentation.model import (
        BIAS_DERIVATIVES, LIKELIHOOD_ONLY, TISSUE_POSTERIOR, TissueMixture, logsumexp,
    )

    rng = np.random.default_rng(42)
    data = rng.uniform(0, 2, 4500)
    prior = rng.dirichlet(np.ones(6), size=data.size).astype(np.float32)
    mixture = TissueMixture.initialise(data, prior)
    mixture.split((1, 1, 2, 3, 4, 2))
    mixture.tissue_weights = np.arange(1, 7) / 21
    weighted = prior * mixture.tissue_weights
    weighted /= weighted.sum(axis=1, keepdims=True)
    logits = mixture.gaussian_log_density(data) + np.log(weighted[:, mixture.tissue])
    log_density = logsumexp(logits, axis=1, keepdims=True)
    expected = np.exp(logits - log_density)
    posterior, score = mixture.responsibilities(data, prior)
    np.testing.assert_allclose(posterior, expected, atol=1e-14)
    np.testing.assert_allclose(score, log_density.sum(), atol=1e-10)
    tissues, _ = mixture.responsibilities(data, prior, mode=TISSUE_POSTERIOR)
    np.testing.assert_allclose(tissues, np.column_stack([
        expected[:, mixture.tissue == k].sum(axis=1) for k in range(6)
    ]), atol=1e-14)
    empty, score_only = mixture.responsibilities(data, prior, mode=LIKELIHOOD_ONLY)
    assert empty.size == 0
    np.testing.assert_allclose(score_only, score, atol=1e-10)
    derivatives, bias_score = mixture.responsibilities(data, prior, mode=BIAS_DERIVATIVES)
    precision = expected / mixture.variances
    gradient = 1 + data * np.sum(precision * (mixture.means - data[:, None]), axis=1)
    curvature = 1 + data**2 * precision.sum(axis=1)
    np.testing.assert_allclose(derivatives, np.column_stack((gradient, curvature)), atol=1e-12)
    np.testing.assert_allclose(bias_score, score, atol=1e-10)
    mass = expected.sum(axis=0)
    means = (data @ expected) / mass
    variance = ((expected * (data[:, None] - means)**2).sum(axis=0) + mixture.variance_prior) / (mass + 1)
    fused = deepcopy(mixture)
    np.testing.assert_allclose(fused.em_step(data, prior), score, atol=1e-10)
    mixture.update(data, posterior, prior)
    for parameter in ("means", "variances", "weights", "tissue_weights"):
        np.testing.assert_allclose(getattr(fused, parameter), getattr(mixture, parameter),
                                   atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(mixture.means, means, atol=1e-13)
    np.testing.assert_allclose(mixture.variances, variance, atol=1e-13)


def test_far_tail_posterior_with_zero_prior_remains_finite():
    from fast_spm_fmri.preprocessing.segmentation.model import TissueMixture

    data = np.linspace(.5, 1.5, 30)
    mixture = TissueMixture.initialise(data, np.full((len(data), 6), 1 / 6))
    mixture.means[:] = np.arange(6)
    prior = np.array([[.5, .5, 0., 0., 0., 0.]])
    posterior, score = mixture.responsibilities(np.array([1000.]), prior)
    assert np.isfinite(score)
    np.testing.assert_allclose(posterior, [[0., 1., 0., 0., 0., 0.]])


def test_cell_gradient_bound_matches_edge_enumeration():
    from fast_spm_fmri.preprocessing.segmentation.warp import _maximum_gradient

    field = np.random.default_rng(42).normal(size=(5, 4, 6, 3)).astype(np.float32)
    bound = 0.
    for i, j, k in np.ndindex(4, 3, 5):
        cell = field[i:i+2, j:j+2, k:k+2]
        bound = max(bound, sum(np.max(np.sum(np.diff(cell, axis=axis)**2, axis=-1))
                               for axis in range(3)))
    np.testing.assert_allclose(_maximum_gradient(field), np.sqrt(bound), rtol=1e-6)


def test_matching_term_and_gradient_match_weighted_prior():
    from fast_spm_fmri.preprocessing.segmentation.warp import _matching_term

    rng = np.random.default_rng(42)
    prior = rng.dirichlet(np.ones(6), size=10)
    derivative = rng.normal(size=(10, 6, 3))
    likelihood = rng.uniform(size=(10, 6))
    weights = rng.dirichlet(np.ones(6))
    matrix = rng.normal(size=(4, 4))
    indices = np.arange(0, 20, 2)
    gradient = np.zeros((20, 3))
    score = _matching_term(prior, derivative, likelihood, weights, matrix, indices, gradient)
    observed = np.sum(prior * likelihood * weights, axis=1)
    joint = prior @ weights
    np.testing.assert_allclose(score, -np.log(observed / joint).sum())
    slope = np.einsum('ijk,ij->ik', derivative, likelihood * weights) / observed[:, None]
    slope -= np.einsum('ijk,j->ik', derivative, weights) / joint[:, None]
    np.testing.assert_allclose(gradient[indices], slope @ matrix[:3, :3], atol=1e-12)
    np.testing.assert_array_equal(gradient[1::2], 0)


def test_cleanup_matches_edge_padded_mean_field_in_nifti_order():
    from fast_spm_fmri.preprocessing.segmentation import _cleanup_probabilities

    rng = np.random.default_rng(42)
    source = rng.dirichlet(np.ones(6), size=(9, 7, 5)).astype(np.float32)
    result = np.empty_like(source, order="F")
    _cleanup_probabilities(source, 0., result)
    np.testing.assert_array_equal(result, source)
    padded = np.pad(source, ((1, 1), (1, 1), (1, 1), (0, 0)), mode="edge")
    neighbours = (padded[:-2, 1:-1, 1:-1] + padded[2:, 1:-1, 1:-1]
                  + padded[1:-1, :-2, 1:-1] + padded[1:-1, 2:, 1:-1]
                  + padded[1:-1, 1:-1, :-2] + padded[1:-1, 1:-1, 2:])
    expected = source * np.exp((.25 / 6) * neighbours)
    expected /= expected.sum(axis=-1, keepdims=True)
    _cleanup_probabilities(source, .25, result)
    np.testing.assert_allclose(result, expected, atol=2e-7, rtol=0)


def test_affine_histogram_excludes_sentinel_and_preserves_signed_samples():
    from fast_spm_fmri.preprocessing.segmentation.atlas import _affine_bins
    data = np.r_[0, np.nan, -3024, np.arange(-20, 21)]
    mask, bins = _affine_bins(data, 0)
    np.testing.assert_array_equal(mask, np.isfinite(data) & (data != 0))
    assert bins.min() == 0 and bins.max() == 255 and bins[1] < 5
    np.testing.assert_array_equal(_affine_bins(data, 1)[1], _affine_bins(data, 1)[1])


def test_warp_uses_last_accepted_energy_and_backtracks_without_gradient_cutoff(monkeypatch):
    from fast_spm_fmri.preprocessing.segmentation import warp

    class UniformAtlas:
        def sample(self, points):
            return np.full((len(points), 6), 1/6)

        def sample_with_gradient(self, points):
            return self.sample(points), np.zeros((len(points), 6, 3))

    field = np.zeros((2, 2, 2, 3), np.float32)
    step = field.copy()
    step[1, :, :, 0] = 2.
    # Full step costs 4 and the next trial costs 2.25. The previous penalty
    # was 3, so the 0.75 trial should be accepted even though its slope is 1.5.
    def solve(*args, **kwargs):
        return step, lambda candidate: float(candidate[1,0,0,0]**2)

    monkeypatch.setattr(warp, "_fmg_step", solve)
    updated, gain, _, penalty = warp.update_deformation(
        UniformAtlas(), np.eye(4), np.zeros((1,3)), field, np.array([0]),
        np.ones((1,6)), np.ones(3), 1., np.ones(6), 9, "fmg", 3.)
    np.testing.assert_array_equal(updated, step*.75)
    assert gain == pytest.approx(.75)
    assert penalty == pytest.approx(2.25)


def test_inverse_of_expanding_deformation_checks_forward_residual():
    field = np.zeros((13, 5, 5, 3), np.float32)
    field[..., 0] = 1.25*(np.arange(13)[:, None, None]-6)
    coefficients = cubic_coefficients(field)
    target = np.array([[7., 2., 2.], [5., 2., 2.]])
    restored = invert_displacement(field, target, coefficients=coefficients)
    np.testing.assert_allclose(restored+cubic_interpolate(coefficients, restored), target, atol=2e-6)


def test_single_channel_split_uses_spm_component_order_and_scales():
    from fast_spm_fmri.preprocessing.segmentation.model import TissueMixture

    model = TissueMixture.initialise(np.arange(6.), np.eye(6))
    model.variances[:] = 4.
    counts = np.array([1, 1, 2, 3, 4, 2])
    model.split(counts)
    np.testing.assert_array_equal(model.means[:2], [0., 1.])
    expected = [0.125332306475, .287676420359, -1.146471350681, 1.190915465643,
                1.189164201652, -.037633276593, .327292361409, .174639142821,
                -.186708577681, .725790548293, -.588316543014]
    scale = .5 * np.tanh(.125 * (counts[model.tissue] - 1))
    np.testing.assert_allclose((model.means[2:] - model.tissue[2:]) / (2 * scale[2:]), expected, atol=1e-12)
    np.testing.assert_allclose(model.variances, 4 * (1 - scale))
    np.testing.assert_allclose(np.bincount(model.tissue, weights=model.weights), 1.)


def test_mixture_does_not_inflate_rare_or_narrow_components():
    from fast_spm_fmri.preprocessing.segmentation.model import TissueMixture

    model = TissueMixture.initialise(np.arange(6.), np.eye(6))
    model.split([2, 1, 1, 1, 1, 1])
    mass = np.array([1e-9, 1e5, 0., 1., 1., 1., 1.])
    first = mass * model.means
    model._update_parameters(np.stack([mass, first, np.zeros(7)]), np.ones(6))
    np.testing.assert_allclose(model.weights[0], 1e-9 / (1e5 + 1e-9), atol=0)
    np.testing.assert_allclose(model.variances, model.variance_prior / (mass + 1), atol=1e-14)
    assert np.isfinite(model.means).all() and model.means[2] == 0.


def test_tpm_outside_grid_preserves_zero_probabilities():
    from fast_spm_fmri.preprocessing.segmentation.numerics import sample_tissues

    lower = np.array([0., .125, 0., 0., 0., .875])
    upper = np.array([0., 0., 0., 0., 0., 1.])
    points = np.array([[0., 0., -1.], [2., 0., 0.]])
    prior, gradient = sample_tissues(np.zeros((2, 2, 2, 6)), points, lower, upper, True)
    np.testing.assert_array_equal(prior, [lower, upper])
    np.testing.assert_array_equal(gradient, 0.)
