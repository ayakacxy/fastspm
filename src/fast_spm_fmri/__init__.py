"""Standalone Python implementation of SPM 26.10.01 volumetric fMRI workflows."""

import os

__version__ = "0.1.0"
__all__ = ["__version__"]

# Use Numba's native workqueue threading layer instead of its OpenMP pool, which calls
# deprecated omp_set_nested() and emits 'OMP: Info #276' even if numpy/matplotlib was
# imported before fast_spm_fmri. Also silence libomp info warnings defensively.
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault("KMP_WARNINGS", "0")
