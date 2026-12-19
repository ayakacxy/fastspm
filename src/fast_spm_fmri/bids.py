"""BIDS dataset discovery, multi-process batch execution, resume support, and cohort QC summary."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import multiprocessing
import operator
import os
from pathlib import Path
from time import perf_counter


@dataclass(frozen=True)
class BidsRun:
    """One BOLD run discovered under a BIDS subject/session."""

    name: str
    bold_path: Path
    metadata_path: Path | None


@dataclass(frozen=True)
class BidsUnit:
    """One subject (or subject/session) preprocessing unit with shared T1w and >=1 BOLD runs."""

    subject: str
    session: str | None
    t1_path: Path
    runs: tuple[BidsRun, ...]

    @property
    def label(self):
        return f"{self.subject}_{self.session}" if self.session else self.subject

    def output_subdir(self, output_root):
        base = Path(output_root) / self.subject
        return base / self.session if self.session else base


def _strip_nii_ext(path):
    name = Path(path).name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return Path(path).stem


def _find_nii(directory, suffix):
    if not directory.is_dir():
        return []
    matches = []
    for ext in (f"*{suffix}.nii.gz", f"*{suffix}.nii"):
        matches.extend(sorted(directory.glob(ext)))
    # Deduplicate if both .nii and .nii.gz exist with same stem (prefer .nii.gz first).
    seen = set()
    unique = []
    for p in matches:
        stem = _strip_nii_ext(p)
        if stem not in seen:
            seen.add(stem)
            unique.append(p)
    return unique


def _parse_bids_entities(stem):
    """Parse BIDS key-value entities and suffix from a filename stem."""
    parts = stem.split("_")
    suffix = parts[-1]
    entities = {}
    for tok in parts[:-1]:
        if "-" in tok:
            k, v = tok.split("-", 1)
            entities[k] = v
    return entities, suffix


def resolve_bids_metadata(bids_root, bold_path):
    """Resolve BIDS Inheritance Principle JSON metadata from bids_root down to bold_path."""
    root = Path(bids_root).resolve()
    bpath = Path(bold_path).resolve()
    target_entities, target_suffix = _parse_bids_entities(_strip_nii_ext(bpath))

    # Build ancestor directory chain from bids_root down to bpath.parent
    dirs = []
    cur = bpath.parent
    while True:
        dirs.append(cur)
        if cur == root or cur.parent == cur:
            break
        cur = cur.parent
    dirs.reverse()

    merged = {}
    sources = []
    for d in dirs:
        candidates = sorted(d.glob(f"*{target_suffix}.json"))
        # Apply less-specific JSONs before more-specific JSONs within the same directory
        matching = []
        for cand in candidates:
            ent, suf = _parse_bids_entities(cand.stem)
            if suf != target_suffix:
                continue
            if all(target_entities.get(k) == v for k, v in ent.items()):
                matching.append((len(ent), cand))
        matching.sort(key=lambda item: (item[0], str(item[1])))
        for _, cand in matching:
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict):
                merged.update(data)
                sources.append(str(cand))
    return merged, sources


def _normalize_filter(values, prefix):
    if not values:
        return None
    out = set()
    for v in values:
        s = str(v).strip()
        if not s:
            continue
        out.add(s if s.startswith(prefix) else f"{prefix}{s}")
    return out


def discover_bids_subjects(bids_root, *, subjects=None, sessions=None, tasks=None):
    """Scan a BIDS directory and return ordered BidsUnit objects ready for preprocessing."""
    root = Path(bids_root)
    if not root.is_dir():
        raise FileNotFoundError(f"BIDS directory not found: {root}")

    sub_filter = _normalize_filter(subjects, "sub-")
    ses_filter = _normalize_filter(sessions, "ses-")
    task_tokens = {f"_task-{t.removeprefix('task-')}_" for t in tasks} if tasks else None

    units = []
    for sub_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("sub-")):
        sub_id = sub_dir.name
        if sub_filter is not None and sub_id not in sub_filter:
            continue

        ses_dirs = sorted(p for p in sub_dir.iterdir() if p.is_dir() and p.name.startswith("ses-"))
        if ses_dirs:
            # Find any fallback T1w across sessions in case a session only has func/.
            fallback_t1 = None
            for sd in ses_dirs:
                t1s = _find_nii(sd / "anat", "_T1w")
                if t1s:
                    fallback_t1 = t1s[0]
                    break
            containers = [(sd.name, sd, fallback_t1) for sd in ses_dirs]
        else:
            containers = [(None, sub_dir, None)]

        for ses_id, container, fallback_t1 in containers:
            if ses_filter is not None and ses_id not in ses_filter:
                continue
            t1s = _find_nii(container / "anat", "_T1w")
            t1_path = t1s[0] if t1s else fallback_t1
            if t1_path is None:
                continue

            bold_files = _find_nii(container / "func", "_bold")
            runs = []
            for bf in bold_files:
                stem = _strip_nii_ext(bf)
                if task_tokens is not None and not any(tok in f"{stem}_" for tok in task_tokens):
                    continue
                sidecar = bf.parent / f"{stem}.json"
                runs.append(BidsRun(name=stem, bold_path=bf, metadata_path=sidecar if sidecar.is_file() else None))
            if runs:
                units.append(BidsUnit(subject=sub_id, session=ses_id, t1_path=t1_path, runs=tuple(runs)))

    return units


def _is_completed(unit_dir):
    summary_file = Path(unit_dir) / "subject_summary.json"
    if not summary_file.is_file():
        return False
    try:
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        return data.get("status") == "completed"
    except (OSError, json.JSONDecodeError):
        return False


def _run_unit_worker(payload):
    """Top-level picklable worker entry point for multi-process BIDS execution."""
    threads = payload.get("threads_per_worker")
    if threads is not None:
        os.environ["NUMBA_NUM_THREADS"] = str(int(threads))
        os.environ["OMP_NUM_THREADS"] = str(int(threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("KMP_WARNINGS", "0")

    from .pipeline import preprocess_runs

    t0 = perf_counter()
    try:
        out_dir = preprocess_runs(
            payload["t1_path"],
            payload["bold_runs"],
            payload["tpm_path"],
            payload["output_dir"],
            reference_time=payload["reference_time"],
            center_t1=payload["center_t1"],
            fwhm_mm=tuple(payload["fwhm_mm"]),
            generate_qc=payload["generate_qc"],
            fd_threshold=payload["fd_threshold"],
            overwrite=payload["overwrite"],
            cleanup_intermediates=payload["cleanup_intermediates"],
            drop_first=payload["drop_first"],
            drop_last=payload["drop_last"],
        )
        return {
            "label": payload["label"],
            "subject": payload["subject"],
            "session": payload["session"],
            "status": "completed",
            "output_dir": str(out_dir),
            "elapsed_seconds": perf_counter() - t0,
        }
    except Exception as exc:
        return {
            "label": payload["label"],
            "subject": payload["subject"],
            "session": payload["session"],
            "status": "failed",
            "output_dir": str(payload["output_dir"]),
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": perf_counter() - t0,
        }


def _write_cohort_qc_tsv(output_root, units):
    """Aggregate per-run QC metrics across all completed BIDS units into one TSV table."""
    cols = [
        "subject", "session", "run", "n_frames", "max_trans_mm", "max_rot_deg",
        "fd_mean_mm", "fd_max_mm", "frac_over_fd", "tsnr_median", "qc_report",
    ]
    lines = ["\t".join(cols)]
    for unit in units:
        udir = unit.output_subdir(output_root)
        summary_file = udir / "subject_summary.json"
        if not summary_file.is_file():
            continue
        try:
            data = json.loads(summary_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for run_info in data.get("runs", ()):
            qc = run_info.get("qc")
            if not qc:
                continue
            rname = run_info["name"]
            report_rel = str((udir / "runs" / rname / "qc" / "qc_report.html").relative_to(output_root))
            lines.append("\t".join([
                unit.subject,
                unit.session or "",
                rname,
                str(qc.get("n_frames", "")),
                f"{qc['max_abs_translation_mm']:.4f}" if "max_abs_translation_mm" in qc else "",
                f"{qc['max_abs_rotation_deg']:.4f}" if "max_abs_rotation_deg" in qc else "",
                f"{qc['fd_mean_mm']:.4f}" if "fd_mean_mm" in qc else "",
                f"{qc['fd_max_mm']:.4f}" if "fd_max_mm" in qc else "",
                f"{qc['fraction_over_threshold']:.4f}" if "fraction_over_threshold" in qc else "",
                f"{qc['tsnr_median']:.2f}" if "tsnr_median" in qc else "",
                report_rel,
            ]))
    out_path = Path(output_root) / "bids_qc_summary.tsv"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_bids(bids_root, output_dir, tpm_path=None, *, subjects=None, sessions=None, tasks=None,
             workers=1, threads_per_worker=None, fwhm_mm=(8, 8, 8), center_t1=False,
             reference_time=None, generate_qc=True, fd_threshold=0.5, overwrite=False,
             dry_run=False, cleanup_intermediates=False, drop_first=0, drop_last=0):
    """Run batch multi-run preprocessing across a BIDS dataset with resume, inheritance & dry-run."""
    drop_first = operator.index(drop_first)
    drop_last = operator.index(drop_last)
    if drop_first < 0 or drop_last < 0:
        raise ValueError(f"drop_first ({drop_first}) and drop_last ({drop_last}) must be non-negative integers.")
    from .templates import resolve_tpm_path
    tpm_path = resolve_tpm_path(tpm_path)
    out_root = Path(output_dir)
    units = discover_bids_subjects(bids_root, subjects=subjects, sessions=sessions, tasks=tasks)

    workers = max(1, int(workers))
    if threads_per_worker is None and workers > 1:
        total_cpus = os.cpu_count() or 4
        threads_per_worker = max(1, total_cpus // workers)

    results = []
    pending_payloads = []
    for unit in units:
        udir = unit.output_subdir(out_root)
        if not overwrite and _is_completed(udir):
            results.append({
                "label": unit.label,
                "subject": unit.subject,
                "session": unit.session,
                "status": "skipped",
                "output_dir": str(udir),
                "runs": [r.name for r in unit.runs],
                "elapsed_seconds": 0.0,
            })
            continue
        run_entries = []
        for r in unit.runs:
            meta_dict, meta_sources = resolve_bids_metadata(bids_root, r.bold_path)
            run_entries.append({
                "bold": str(r.bold_path),
                "metadata": meta_dict if meta_dict else None,
                "metadata_sources": meta_sources,
                "name": r.name,
            })
        pending_payloads.append({
            "label": unit.label,
            "subject": unit.subject,
            "session": unit.session,
            "t1_path": str(unit.t1_path),
            "bold_runs": run_entries,
            "tpm_path": str(tpm_path),
            "output_dir": str(udir),
            "reference_time": reference_time,
            "center_t1": center_t1,
            "fwhm_mm": list(fwhm_mm),
            "generate_qc": generate_qc,
            "fd_threshold": fd_threshold,
            "overwrite": overwrite,
            "cleanup_intermediates": bool(cleanup_intermediates),
            "drop_first": int(drop_first),
            "drop_last": int(drop_last),
            "threads_per_worker": threads_per_worker,
        })

    if dry_run:
        planned = results + [
            {
                "label": p["label"],
                "subject": p["subject"],
                "session": p["session"],
                "status": "planned",
                "t1": p["t1_path"],
                "runs": [r["name"] for r in p["bold_runs"]],
                "output_dir": p["output_dir"],
            }
            for p in pending_payloads
        ]
        planned.sort(key=lambda r: r["label"])
        return {
            "dry_run": True,
            "bids_root": str(bids_root),
            "output_dir": str(out_root),
            "total_units": len(units),
            "planned": len(pending_payloads),
            "skipped": len(results),
            "workers": workers,
            "threads_per_worker": threads_per_worker,
            "cleanup_intermediates": bool(cleanup_intermediates),
            "drop_first": int(drop_first),
            "drop_last": int(drop_last),
            "units": planned,
        }

    out_root.mkdir(parents=True, exist_ok=True)
    t_batch = perf_counter()
    if pending_payloads:
        if workers == 1:
            for payload in pending_payloads:
                results.append(_run_unit_worker(payload))
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                fut_map = {pool.submit(_run_unit_worker, p): p["label"] for p in pending_payloads}
                for fut in as_completed(fut_map):
                    results.append(fut.result())

    results.sort(key=lambda r: r["label"])
    qc_tsv = _write_cohort_qc_tsv(out_root, units) if generate_qc else None

    summary = {
        "bids_root": str(bids_root),
        "output_dir": str(out_root),
        "tpm_path": str(tpm_path),
        "workers": workers,
        "threads_per_worker": threads_per_worker,
        "drop_first": int(drop_first),
        "drop_last": int(drop_last),
        "total_units": len(units),
        "completed": sum(1 for r in results if r["status"] == "completed"),
        "skipped": sum(1 for r in results if r["status"] == "skipped"),
        "failed": sum(1 for r in results if r["status"] == "failed"),
        "elapsed_seconds": perf_counter() - t_batch,
        "qc_summary_tsv": str(qc_tsv) if qc_tsv else None,
        "units": results,
    }
    (out_root / "bids_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
