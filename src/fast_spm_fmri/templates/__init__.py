"""Bundled SPM 26.10.01 tissue probability map (TPM) template resolver."""

import os
from pathlib import Path


def default_tpm_path() -> Path:
    """Return the path to the default 6-tissue TPM template.

    Checks the ``FAST_SPM_TPM`` environment variable first, then falls back to
    the bundled ``TPM.nii.gz`` shipped inside this package.
    """
    env_path = os.environ.get("FAST_SPM_TPM")
    if env_path:
        path = Path(env_path)
        if not path.is_file():
            raise FileNotFoundError(f"FAST_SPM_TPM points to a missing file: {path}")
        return path
    path = Path(__file__).with_name("TPM.nii.gz")
    if not path.is_file():
        raise FileNotFoundError(f"Bundled TPM template not found: {path}")
    return path


def resolve_tpm_path(tpm_path=None) -> Path:
    """Resolve an optional user-supplied TPM path, defaulting to the bundled template."""
    return default_tpm_path() if tpm_path is None else Path(tpm_path)


__all__ = ["default_tpm_path", "resolve_tpm_path"]
