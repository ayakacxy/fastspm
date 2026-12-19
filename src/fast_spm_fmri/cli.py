"""Command-line interface for fast-spm-fmri workflows."""

import argparse

from . import __version__
from .pipeline import normalise_and_smooth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    normalise = commands.add_parser("normalise", help="Apply an SPM deformation field to a BOLD image.")
    normalise.add_argument("image", help="Input NIfTI image in the source space.")
    normalise.add_argument("deformation", help="SPM y_ field mapping MNI grid points to source world coordinates.")
    normalise.add_argument("output", help="Output NIfTI path.")
    normalise.add_argument("--voxel-size", type=float, nargs=3, default=(2, 2, 2), metavar=("X", "Y", "Z"))
    normalise.add_argument("--bounding-box", type=float, nargs=6,
                           default=(-78, -112, -70, 78, 76, 85),
                           metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"))
    normalise.add_argument("--fwhm", type=float, nargs=3, metavar=("X", "Y", "Z"),
                           help="Optional smoothing FWHM in millimetres.")
    normalise.add_argument("--output-dtype", default="same",
                           help="'same' follows SPM and keeps the input storage type; or a NumPy dtype such as float32.")
    segment = commands.add_parser("segment", help="Fit a single-channel T1 segmentation and deformation fields.")
    segment.add_argument("image", help="Input T1 NIfTI.")
    segment.add_argument("output_directory", help="New output directory.")
    segment.add_argument("--tpm", default=None,
                         help="Optional 6-volume SPM tissue probability map (defaults to bundled TPM.nii.gz).")
    segment.add_argument("--sample-mm", type=float, default=3, help="Estimation grid spacing in mm.")
    segment.add_argument("--iterations", type=int, default=30, help="Maximum joint estimation iterations.")
    segment.add_argument("--warp-solver", choices=("fmg", "fmg-fast", "cg"), default="fmg",
                         help="Nonlinear solver ('fmg' matches SPM; 'fmg-fast' uses one cycle and one sweep).")
    run = commands.add_parser("preprocess", help="Process one raw T1 and one 4D BOLD run.")
    for name in ("t1", "bold", "output_directory"):
        run.add_argument(name)
    run.add_argument("--tpm", default=None,
                     help="Optional 6-volume SPM tissue probability map (defaults to bundled TPM.nii.gz).")
    run.add_argument("--metadata", help="BIDS JSON with SliceTiming in seconds.")
    run.add_argument("--reference-time", type=float, help="Slice reference in seconds (default TR/2).")
    run.add_argument("--center-t1", action="store_true", help="Align FOV centres before coregistration.")
    run.add_argument("--fwhm", type=float, nargs=3, default=(8, 8, 8))
    run.add_argument("--drop-first", type=int, default=0,
                     help="Discard the first N BOLD frames before processing (e.g. dummy scans).")
    run.add_argument("--drop-last", type=int, default=0,
                     help="Discard the last M BOLD frames before processing.")

    multi = commands.add_parser("preprocess-runs", help="Preprocess multiple BOLD runs sharing one T1 segmentation.")
    multi.add_argument("t1", help="Input 3D T1w NIfTI.")
    multi.add_argument("output_directory", help="Output subject directory.")
    multi.add_argument("--tpm", default=None,
                       help="Optional 6-volume SPM tissue probability map (defaults to bundled TPM.nii.gz).")
    multi.add_argument("--bold", nargs="+", required=True, help="One or more 4D BOLD NIfTI files.")
    multi.add_argument("--metadata", nargs="*", help="Optional BIDS JSON sidecars aligned with --bold.")
    multi.add_argument("--reference-time", type=float, help="Slice reference in seconds (default TR/2).")
    multi.add_argument("--center-t1", action="store_true", help="Align FOV centres before coregistration.")
    multi.add_argument("--fwhm", type=float, nargs=3, default=(8, 8, 8))
    multi.add_argument("--no-qc", action="store_true", help="Skip automatic per-run QC reports.")
    multi.add_argument("--fd-threshold", type=float, default=0.5, help="FD threshold in mm for QC reports.")
    multi.add_argument("--overwrite", action="store_true", help="Overwrite existing output directory.")
    multi.add_argument("--drop-first", type=int, default=0,
                       help="Discard the first N BOLD frames before processing (e.g. dummy scans).")
    multi.add_argument("--drop-last", type=int, default=0,
                       help="Discard the last M BOLD frames before processing.")

    bids = commands.add_parser("bids", help="Batch preprocess a BIDS dataset with concurrency and resume.")
    bids.add_argument("bids_root", help="Input BIDS dataset directory.")
    bids.add_argument("output_directory", help="Derivatives output directory.")
    bids.add_argument("--tpm", default=None,
                      help="Optional 6-volume SPM tissue probability map (defaults to bundled TPM.nii.gz).")
    bids.add_argument("--subjects", nargs="+", help="Optional subject IDs to include (e.g. S01 sub-S02).")
    bids.add_argument("--sessions", nargs="+", help="Optional session IDs to include.")
    bids.add_argument("--tasks", nargs="+", help="Optional task names to include (e.g. rest flanker).")
    bids.add_argument("--workers", type=int, default=1, help="Number of concurrent subject worker processes.")
    bids.add_argument("--threads-per-worker", type=int, help="Threads per worker (defaults to CPU/workers).")
    bids.add_argument("--reference-time", type=float, help="Slice reference in seconds (default TR/2).")
    bids.add_argument("--center-t1", action="store_true", help="Align FOV centres before coregistration.")
    bids.add_argument("--fwhm", type=float, nargs=3, default=(8, 8, 8))
    bids.add_argument("--no-qc", action="store_true", help="Skip automatic per-run QC reports.")
    bids.add_argument("--fd-threshold", type=float, default=0.5, help="FD threshold in mm for QC reports.")
    bids.add_argument("--overwrite", action="store_true", help="Reprocess already completed subjects.")
    bids.add_argument("--dry-run", action="store_true", help="Preview discovered subjects/runs without executing.")
    bids.add_argument("--cleanup-intermediates", action="store_true",
                      help="Remove large intermediate abold.nii/rbold.nii after completion.")
    bids.add_argument("--drop-first", type=int, default=0,
                      help="Discard the first N BOLD frames before processing (e.g. dummy scans).")
    bids.add_argument("--drop-last", type=int, default=0,
                      help="Discard the last M BOLD frames before processing.")

    qc = commands.add_parser("qc", help="Compute head motion, DVARS, tSNR, and offline HTML/SVG QC report.")
    qc.add_argument("run_directory", help="Preprocessed output directory containing rp_bold.txt and BOLD.")
    qc.add_argument("--output-dir", help="Destination QC directory (default: <run_directory>/qc).")
    qc.add_argument("--bold", help="Optional explicit 4D BOLD NIfTI path.")
    qc.add_argument("--motion", help="Optional explicit rp_*.txt motion file.")
    qc.add_argument("--mask", help="Optional explicit 3D brain mask NIfTI.")
    qc.add_argument("--anat-dir", help="Optional directory containing shared t1.nii / c1t1.nii for EPI-T1 overlay.")
    qc.add_argument("--tpm", help="Optional SPM TPM.nii for BOLD-to-MNI overlay.")
    qc.add_argument("--radius-mm", type=float, default=50.0, help="Head radius in mm for Power FD.")
    qc.add_argument("--fd-threshold", type=float, default=0.5, help="FD scrubbing threshold in mm.")

    denoise = commands.add_parser("denoise", help="Run confound regression and temporal filtering.")
    denoise.add_argument("run_directory", help="Preprocessed output directory.")
    denoise.add_argument("--output", help="Output denoised 4D NIfTI path.")
    denoise.add_argument("--bold", help="Optional explicit 4D BOLD NIfTI path.")
    denoise.add_argument("--tr", type=float, help="Repetition time in seconds (defaults to NIfTI header).")
    denoise.add_argument("--motion-model", choices=("friston24", "6p", "none"), default="friston24")
    denoise.add_argument("--acompcor", type=int, default=5, help="Number of WM/CSF aCompCor components each.")
    denoise.add_argument("--highpass", type=float, default=128.0, help="SPM DCT high-pass cutoff in seconds.")
    denoise.add_argument("--bandpass", type=float, nargs=2, metavar=("LOW_HZ", "HIGH_HZ"),
                         default=(0.01, 0.08), help="Bandpass frequency range in Hz.")
    denoise.add_argument("--no-bandpass", action="store_true", help="Disable FFT bandpass filtering.")
    denoise.add_argument("--include-global", action="store_true", help="Include global signal regressor.")
    denoise.add_argument("--scrub-fd", type=float, help="Optional FD threshold (mm) for spike regressors.")

    glm = commands.add_parser("glm", help="Run SPM-aligned first-level GLM with optional AR(1) ReML.")
    glm.add_argument("bold", help="Input 4D BOLD NIfTI (or first run when --extra-bold is set).")
    glm.add_argument("events", help="BIDS events.tsv file (or first run when --extra-events is set).")
    glm.add_argument("output_directory", help="Output directory for beta, ResMS, and contrast maps.")
    glm.add_argument("--extra-bold", nargs="*", help="Additional 4D BOLD runs for multi-session GLM.")
    glm.add_argument("--extra-events", nargs="*", help="Additional events.tsv files matching --extra-bold.")
    glm.add_argument("--extra-motion", nargs="*", help="Additional rp_*.txt files matching --extra-bold.")
    glm.add_argument("--tr", type=float, help="Repetition time in seconds (defaults to NIfTI header).")
    glm.add_argument("--motion", help="Optional rp_*.txt motion file.")
    glm.add_argument("--mask", help="Optional 3D mask NIfTI.")
    glm.add_argument("--highpass", type=float, default=128.0, help="SPM DCT high-pass cutoff in seconds.")
    glm.add_argument("--derivatives", type=int, choices=(0, 1, 2), default=0,
                     help="HRF derivatives: 0=canonical, 1=+time, 2=+time+dispersion.")
    glm.add_argument("--no-ar1", action="store_true", help="Use OLS without SPM AR(1) ReML pre-whitening.")
    glm.add_argument("--dropped-first", type=int, default=0,
                     help="Leading frames already discarded during preprocessing; shifts event onsets by -N * TR.")
    glm.add_argument("--onset-shift", type=float, default=None,
                     help="Explicit offset in seconds subtracted from event onsets (mutually exclusive with --dropped-first).")

    fc = commands.add_parser("fc", help="Compute ROI-to-ROI connectome and/or seed-to-voxel connectivity.")
    fc.add_argument("bold", help="Input 4D denoised BOLD NIfTI.")
    fc.add_argument("output_directory", help="Output directory for connectivity matrices, maps, and report.")
    fc.add_argument("--atlas", help="3D integer-label atlas NIfTI for ROI-to-ROI connectivity.")
    fc.add_argument("--inverse-deformation",
                    help="Optional SPM iy_t1.nii to nonlinearly warp an MNI atlas into native BOLD space.")
    fc.add_argument("--seed", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="MNI/world seed coordinates in mm for seed-to-voxel connectivity.")
    fc.add_argument("--radius", type=float, default=6.0, help="Spherical seed radius in mm (default: 6.0).")
    fc.add_argument("--seed-mask", help="Optional 3D binary seed mask NIfTI (overrides --seed).")
    fc.add_argument("--mask", help="Optional 3D brain mask NIfTI.")
    fc.add_argument("--tpm", help="Optional SPM TPM.nii to automatically derive an MNI brain mask.")

    resting = commands.add_parser("resting", help="Compute resting-state ALFF, fALFF, ReHo, and optional DC maps.")
    resting.add_argument("bold", help="Input 4D BOLD NIfTI (unbandpassed preferred for fALFF).")
    resting.add_argument("output_directory", help="Output directory for resting-state metric NIfTIs.")
    resting.add_argument("--tr", type=float, help="Repetition time in seconds (defaults to NIfTI header).")
    resting.add_argument("--band", type=float, nargs=2, default=(0.01, 0.08), metavar=("LOW_HZ", "HIGH_HZ"))
    resting.add_argument("--neighbors", type=int, choices=(7, 19, 27), default=27, help="ReHo neighborhood size.")
    resting.add_argument("--dc", action="store_true", help="Also compute voxelwise Degree Centrality.")
    resting.add_argument("--dc-threshold", type=float, default=0.25, help="Positive r threshold for DC.")
    resting.add_argument("--mask", help="Optional 3D brain mask NIfTI.")
    resting.add_argument("--tpm", help="Optional SPM TPM.nii to derive an MNI brain mask.")

    stats = commands.add_parser("stats", help="Run second-level group statistics, FDR/FWE correction, and peak tables.")
    stats.add_argument("output_directory", help="Output directory for T/Z/p/q maps and peak report.")
    stats.add_argument("--design", choices=("one-sample", "two-sample", "paired"), default="one-sample")
    stats.add_argument("--maps", nargs="+", required=True, help="Group A (or single-group) 3D NIfTI maps.")
    stats.add_argument("--maps-b", nargs="+", help="Group B (or condition B) 3D NIfTI maps.")
    stats.add_argument("--covariates", help="Optional TSV/CSV file (e.g. participants.tsv) with covariates.")
    stats.add_argument("--cov-cols", nargs="+", help="Numeric column names in --covariates to include.")
    stats.add_argument("--mask", help="Optional 3D brain mask NIfTI.")
    stats.add_argument("--tpm", help="Optional SPM TPM.nii to derive an MNI brain mask.")
    stats.add_argument("--alpha", type=float, default=0.05, help="FDR/FWE significance level.")
    stats.add_argument("--t-threshold", type=float, default=3.0, help="Cluster-forming |T| threshold.")
    stats.add_argument("--min-cluster", type=int, default=10, help="Minimum cluster extent k in voxels.")
    stats.add_argument("--two-sided", action="store_true", help="Evaluate two-sided p-values and +/- clusters.")
    stats.add_argument("--atlas", help="Optional MNI atlas NIfTI for peak region annotation.")
    stats.add_argument("--atlas-labels", help="Optional label text file matching --atlas.")
    stats.add_argument("--permutations", type=int, default=0, help="Optional sign-flip permutations for FWE.")

    fmap = commands.add_parser("fieldmap", help="Apply SPM-aligned susceptibility distortion correction (VDM / dual-echo).")
    fmap.add_argument("bold", help="Input 3D or 4D EPI NIfTI.")
    fmap.add_argument("output_directory", help="Output directory for fieldmap, VDM, and unwarped EPI.")
    fmap.add_argument("--vdm", help="Precomputed Voxel Displacement Map NIfTI.")
    fmap.add_argument("--phasediff", help="Dual-echo phase difference NIfTI.")
    fmap.add_argument("--magnitude", help="Magnitude image NIfTI matching --phasediff.")
    fmap.add_argument("--delta-te", type=float, help="Echo time difference in seconds (e.g. 0.00246).")
    fmap.add_argument("--total-readout-time", type=float, help="EPI total readout time in seconds (e.g. 0.032).")
    fmap.add_argument("--pe-dir", default="j-", help="BIDS PhaseEncodingDirection (default: j-).")
    fmap.add_argument("--smooth-fwhm", type=float, default=4.0, help="Fieldmap Gaussian smoothing FWHM in mm.")
    fmap.add_argument("--no-jacobian", action="store_true", help="Disable Jacobian intensity modulation.")
    fmap.add_argument("--drop-first", type=int, default=0,
                      help="Discard the first N BOLD frames before processing (e.g. dummy scans).")
    fmap.add_argument("--drop-last", type=int, default=0,
                      help="Discard the last M BOLD frames before processing.")

    args = parser.parse_args()
    if args.command == "preprocess":
        from .pipeline import preprocess
        print(preprocess(args.t1, args.bold, args.tpm, args.output_directory, metadata=args.metadata,
                         reference_time=args.reference_time, center_t1=args.center_t1, fwhm_mm=args.fwhm,
                         drop_first=args.drop_first, drop_last=args.drop_last))
        return
    if args.command == "preprocess-runs":
        from .pipeline import preprocess_runs
        metas = args.metadata or []
        run_specs = [
            (b, metas[i] if i < len(metas) else None)
            for i, b in enumerate(args.bold)
        ]
        print(preprocess_runs(args.t1, run_specs, args.tpm, args.output_directory,
                              reference_time=args.reference_time, center_t1=args.center_t1,
                              fwhm_mm=args.fwhm, generate_qc=not args.no_qc,
                              fd_threshold=args.fd_threshold, overwrite=args.overwrite,
                              drop_first=args.drop_first, drop_last=args.drop_last))
        return
    if args.command == "bids":
        import json
        from .bids import run_bids
        summary = run_bids(args.bids_root, args.output_directory, args.tpm,
                           subjects=args.subjects, sessions=args.sessions, tasks=args.tasks,
                           workers=args.workers, threads_per_worker=args.threads_per_worker,
                           fwhm_mm=args.fwhm, center_t1=args.center_t1,
                           reference_time=args.reference_time, generate_qc=not args.no_qc,
                           fd_threshold=args.fd_threshold, overwrite=args.overwrite,
                           dry_run=args.dry_run, cleanup_intermediates=args.cleanup_intermediates,
                           drop_first=args.drop_first, drop_last=args.drop_last)
        print(json.dumps(summary, indent=2))
        return
    if args.command == "segment":
        from .preprocessing.segmentation import segment_t1

        print(segment_t1(args.image, args.tpm, args.output_directory,
                         sample_mm=args.sample_mm, iterations=args.iterations, warp_solver=args.warp_solver))
        return
    if args.command == "qc":
        from .qc import run_qc

        print(run_qc(args.run_directory, output_dir=args.output_dir, bold_path=args.bold,
                     motion_path=args.motion, mask_path=args.mask,
                     anat_dir=args.anat_dir, tpm_path=args.tpm,
                     radius_mm=args.radius_mm, fd_threshold=args.fd_threshold))
        return
    if args.command == "denoise":
        from .denoise import denoise_run

        bp = None if args.no_bandpass else tuple(args.bandpass)
        print(denoise_run(args.run_directory, output_path=args.output, bold_path=args.bold,
                          tr_seconds=args.tr, motion_model=args.motion_model,
                          acompcor_components=args.acompcor, highpass_cutoff=args.highpass,
                          bandpass=bp, include_global=args.include_global,
                          scrub_fd_threshold=args.scrub_fd))
        return
    if args.command == "glm":
        from .glm import run_glm, run_glm_multisession

        if args.extra_bold:
            bolds = [args.bold] + list(args.extra_bold)
            events = [args.events] + list(args.extra_events or [])
            motions = ([args.motion] + list(args.extra_motion or [])) if (args.motion or args.extra_motion) else None
            print(run_glm_multisession(bolds, events, args.output_directory, tr_seconds=args.tr,
                                       motion_paths=motions, mask_path=args.mask,
                                       highpass_cutoff=args.highpass, derivatives=args.derivatives,
                                       ar1=not args.no_ar1, dropped_first=args.dropped_first,
                                       onset_shift_seconds=args.onset_shift))
        else:
            print(run_glm(args.bold, args.events, args.output_directory, tr_seconds=args.tr,
                          motion_path=args.motion, mask_path=args.mask,
                          highpass_cutoff=args.highpass, derivatives=args.derivatives,
                          ar1=not args.no_ar1, dropped_first=args.dropped_first,
                          onset_shift_seconds=args.onset_shift))
        return
    if args.command == "fc":
        from .connectivity import run_fc

        print(run_fc(args.bold, args.output_directory, atlas_path=args.atlas,
                     inverse_deformation_path=args.inverse_deformation,
                     seed_mm=args.seed, radius_mm=args.radius,
                     seed_mask_path=args.seed_mask, mask_path=args.mask, tpm_path=args.tpm))
        return
    if args.command == "resting":
        from .resting import run_resting

        print(run_resting(args.bold, args.output_directory, tr_seconds=args.tr,
                          low_hz=args.band[0], high_hz=args.band[1], neighbors=args.neighbors,
                          compute_dc=args.dc, dc_threshold=args.dc_threshold,
                          mask_path=args.mask, tpm_path=args.tpm))
        return
    if args.command == "stats":
        from .stats import load_covariates_table, run_group_stats

        covs = None
        if args.covariates:
            if not args.cov_cols:
                raise SystemExit("--covariates requires --cov-cols")
            covs = load_covariates_table(args.covariates, args.cov_cols)
        print(run_group_stats(args.maps, args.output_directory, design=args.design,
                              maps_b=args.maps_b, covariates=covs, mask_path=args.mask, tpm_path=args.tpm,
                              alpha=args.alpha, cluster_t_threshold=args.t_threshold,
                              min_cluster_size=args.min_cluster, two_sided=args.two_sided,
                              atlas_path=args.atlas, atlas_labels_path=args.atlas_labels,
                              n_permutations=args.permutations))
        return
    if args.command == "fieldmap":
        from .fieldmap import run_fieldmap

        print(run_fieldmap(args.bold, args.output_directory, vdm_path=args.vdm,
                           phasediff_path=args.phasediff, magnitude_path=args.magnitude,
                           delta_te_seconds=args.delta_te,
                           total_readout_time_seconds=args.total_readout_time,
                           pe_direction=args.pe_dir, smooth_fwhm_mm=args.smooth_fwhm,
                           jacobian_modulation=not args.no_jacobian,
                           drop_first=args.drop_first, drop_last=args.drop_last))
        return
    normalise_and_smooth(args.image, args.deformation, args.output,
                         bounding_box=(args.bounding_box[:3], args.bounding_box[3:]),
                         voxel_size=args.voxel_size, fwhm_mm=args.fwhm, output_dtype=args.output_dtype)
    print(args.output)


if __name__ == "__main__":
    main()
