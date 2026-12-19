"""Pure-NumPy second-level group statistics, multiple-comparison correction, and peak reporting."""

from .clusters import (
    cluster_threshold,
    extract_cluster_peaks,
    label_connected_components_3d,
    load_atlas_labels,
    load_covariates_table,
    render_stats_html,
    run_group_stats,
    write_cluster_peaks_tsv,
)
from .group import (
    bonferroni_fwe,
    fdr_bh,
    group_glm,
    norm_isf,
    one_sample_ttest,
    paired_ttest,
    regularized_incomplete_beta,
    sign_flip_permutation_fwe,
    student_t_sf,
    student_t_two_sided_p,
    two_sample_ttest,
)

__all__ = [
    "bonferroni_fwe",
    "cluster_threshold",
    "extract_cluster_peaks",
    "fdr_bh",
    "group_glm",
    "label_connected_components_3d",
    "load_atlas_labels",
    "load_covariates_table",
    "norm_isf",
    "one_sample_ttest",
    "paired_ttest",
    "regularized_incomplete_beta",
    "render_stats_html",
    "run_group_stats",
    "sign_flip_permutation_fwe",
    "student_t_sf",
    "student_t_two_sided_p",
    "two_sample_ttest",
    "write_cluster_peaks_tsv",
]
