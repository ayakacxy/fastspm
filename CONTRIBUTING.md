# Contributing to FastSPM

Thank you for your interest in contributing to **FastSPM** (`fast-spm-fmri`). The project aims to stay fast, accurate against SPM 26.10.01, and straightforward to read and maintain.

## Development Setup

Python 3.11 or newer is required. Install the package in editable mode with test dependencies:

```bash
python -m pip install -e '.[test]'
```

Run the full test suite locally before submitting a pull request:

```bash
python -m pytest -q
```

All tests are self-contained and use synthetic data, so they run quickly on any machine without external datasets or cloud runners.

## Architecture Guidelines

- **Keep domain logic separate from compute kernels**: High-level modules (`io/`, `pipeline.py`, `bids.py`, `preprocessing/`, `fieldmap/`, `qc/`, `denoise/`, `glm/`, `connectivity/`, `resting/`, `stats/`) handle orchestration, metadata, I/O, and statistical APIs. Place all Numba `@njit` kernels and optional native C bindings under `src/fast_spm_fmri/kernels/`.
- **Keep dependencies minimal**: Runtime dependencies are strictly `numpy`, `numba`, and `nibabel`. Avoid introducing SciPy, Matplotlib, or MATLAB dependencies in the core package.
- **Strict IEEE-754 floating-point semantics**: Do not enable `fastmath=True` in Numba or `-ffast-math` in C builds. Compile optional native C libraries with `-ffp-contract=off -Wall -Werror`.
- **Clean, warning-free execution**: Changes should pass `pytest` and CLI commands without compiler or runtime warnings.

## Optional Native Kernels (Apple Silicon)

On macOS `arm64`, optional C/NEON/OpenMP libraries can be built locally with:

```bash
python tools/build_native.py
```

Ensure pure NumPy/Numba fallback paths stay identical in API and numerically consistent with any native optimization.

## Submitting Changes

1. Open an issue describing the bug, feature, or numerical discrepancy before large refactors.
2. Keep pull requests focused and include unit or regression tests for new behavior.
3. Update both `README.md` and `README.zh-CN.md` if CLI flags or public APIs change.
4. Confirm `python -m pytest -q` and `fastspm --help` pass locally.
