"""Pure-NumPy head motion metrics, signal quality checks, and offline QC reports."""

from .motion import (
    compute_dvars,
    compute_tsnr,
    framewise_displacement,
    friston24,
    load_motion_parameters,
    summarize_qc,
)
from .report import render_qc_html, run_qc, write_motion_tsv

__all__ = [
    "compute_dvars",
    "compute_tsnr",
    "framewise_displacement",
    "friston24",
    "load_motion_parameters",
    "render_qc_html",
    "run_qc",
    "summarize_qc",
    "write_motion_tsv",
]
