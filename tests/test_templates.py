"""Tests for the bundled TPM template resolver and CLI version entry point."""

import subprocess
import sys

import numpy as np

from fast_spm_fmri import __version__
from fast_spm_fmri.io import load_nifti
from fast_spm_fmri.templates import default_tpm_path, resolve_tpm_path


def test_bundled_tpm_loads_six_tissue_volumes():
    path = default_tpm_path()
    assert path.is_file()
    assert resolve_tpm_path(None) == path
    vol = load_nifti(path)
    assert vol.shape == (121, 145, 121, 6)
    first = vol.frame(0, dtype=np.float32)
    assert np.isfinite(first).all()
    assert float(first.max()) > 0.5


def test_resolve_tpm_preserves_explicit_path(tmp_path):
    custom = tmp_path / "custom_TPM.nii"
    assert resolve_tpm_path(custom) == custom


def test_cli_version_reports_package_version():
    result = subprocess.run(
        [sys.executable, "-m", "fast_spm_fmri.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert __version__ in (result.stdout + result.stderr)
