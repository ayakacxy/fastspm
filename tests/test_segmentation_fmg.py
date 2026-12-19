import ctypes

import numpy as np
import pytest

from fast_spm_fmri.preprocessing.segmentation.multigrid import ElasticRegularizer, solve_fmg
from tools.benchmarks.reference import reference_library_path, run_fmg_orig, run_momentum_orig


def test_fmg_recovers_constant_translation_on_anisotropic_grid():
    shape = (9, 8, 5)
    shift = np.array([.25, -.125, .5], dtype=np.float32)
    hessian = np.zeros((*shape, 6), dtype=np.float32)
    hessian[..., :3] = [1, 2, 4]
    rhs = hessian[..., :3] * shift
    recovered = solve_fmg(hessian, rhs, (2., 3., 4.), (0, 0, .1, .01, .04))
    np.testing.assert_allclose(recovered, np.broadcast_to(shift, rhs.shape), atol=1e-5, rtol=0)


@pytest.mark.parametrize("shape,cycles", [((35, 34, 32), 2), ((35, 34, 32), 1), ((1, 6, 3), 2)])
def test_fmg_matches_spm_c_delta_and_regularizer(shape, cycles):
    library = reference_library_path()
    if not library.is_file() or not hasattr(ctypes.CDLL(str(library)), "spm_fmg_orig"):
        pytest.skip("Run python -m tools.benchmarks.build_reference to enable the C FMG check.")

    rng = np.random.default_rng(42)
    field = rng.normal(size=(*shape, 3)).astype(np.float32)
    gradient = rng.normal(size=field.shape).astype(np.float32)
    gradient[..., 0, :] = 0
    gx, gy, gz = np.moveaxis(gradient, -1, 0)
    hessian = np.stack((gx*gx, gy*gy, gz*gz, gx*gy, gx*gz, gy*gz), axis=-1)
    spacing = (2., 3., 4.)
    weights = (0., 0., .1, .01, .04)

    actual_momentum = ElasticRegularizer(shape, spacing, weights).apply(field)
    reference_momentum = run_momentum_orig(field, spacing, weights)
    np.testing.assert_allclose(actual_momentum, reference_momentum, rtol=2e-6, atol=3e-7)

    rhs = gradient - reference_momentum
    actual_update = solve_fmg(hessian, rhs, spacing, weights, cycles=cycles, sweeps=cycles)
    reference_update = run_fmg_orig(hessian, rhs, spacing, weights, cycles=cycles, sweeps=cycles)
    np.testing.assert_allclose(actual_update, reference_update, rtol=3e-6, atol=2e-6)


def test_relaxation_thread_limit_preserves_values_and_restores_workers(monkeypatch):
    import fast_spm_fmri.preprocessing.segmentation.multigrid as mg

    shape = (26, 25, 24)
    rng = np.random.default_rng(42)
    rhs = rng.normal(size=(*shape, 3)).astype(np.float32)
    h = np.zeros((*shape, 6), np.float32)
    h[..., :3] = 1.
    op = mg.ElasticRegularizer(shape, np.ones(3), (0., 0., .1, .01, .04))
    level = mg._Level(h, rhs, op)
    workers = mg.get_num_threads()
    monkeypatch.setattr(mg, "_APPLE_ARM", False)
    level.relax(rhs, 2)
    expected = level.field.copy()
    level.field.fill(0)
    monkeypatch.setattr(mg, "_APPLE_ARM", True)
    level.relax(rhs, 2)
    assert mg.get_num_threads() == workers
    np.testing.assert_array_equal(level.field, expected)
