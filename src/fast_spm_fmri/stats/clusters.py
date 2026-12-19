"""3D connected-component cluster thresholding, SPM-style peak tables, and group stats runner."""

from collections import deque
from html import escape
import json
from pathlib import Path

import numpy as np

from ..connectivity.fc import brain_mask_from_tpm, resample_atlas_nearest
from ..io import load_nifti, save_nifti
from .group import (
    bonferroni_fwe,
    fdr_bh,
    one_sample_ttest,
    paired_ttest,
    sign_flip_permutation_fwe,
    two_sample_ttest,
)


def _connectivity_offsets(connectivity):
    if connectivity not in (6, 18, 26):
        raise ValueError("connectivity must be 6, 18, or 26.")
    max_sq = {6: 1, 18: 2, 26: 3}[connectivity]
    return [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if 0 < dx * dx + dy * dy + dz * dz <= max_sq
    ]


def label_connected_components_3d(binary_mask, *, connectivity=18):
    """Label 3D connected components (default SPM 18-connectivity) using BFS over active voxels."""
    mask = np.asarray(binary_mask, dtype=bool)
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D boolean mask, got shape {mask.shape}")
    labels = np.zeros(mask.shape, dtype=np.int32)
    coords = np.argwhere(mask)
    if coords.size == 0:
        return labels, 0

    nx, ny, nz = mask.shape
    offsets = _connectivity_offsets(connectivity)
    current = 0
    for x0, y0, z0 in coords:
        x0, y0, z0 = int(x0), int(y0), int(z0)
        if labels[x0, y0, z0] != 0:
            continue
        current += 1
        labels[x0, y0, z0] = current
        queue = deque([(x0, y0, z0)])
        while queue:
            cx, cy, cz = queue.popleft()
            for dx, dy, dz in offsets:
                xx, yy, zz = cx + dx, cy + dy, cz + dz
                if 0 <= xx < nx and 0 <= yy < ny and 0 <= zz < nz:
                    if mask[xx, yy, zz] and labels[xx, yy, zz] == 0:
                        labels[xx, yy, zz] = current
                        queue.append((xx, yy, zz))
    return labels, current


def cluster_threshold(stat_map, threshold, *, min_cluster_size=10, connectivity=18, two_sided=False):
    """Apply voxel threshold + minimum cluster extent k, returning (thresholded_map, label_map)."""
    stat = np.asarray(stat_map, dtype=np.float64)
    thr = float(threshold)
    min_k = max(1, int(min_cluster_size))

    out_stat = np.zeros(stat.shape, dtype=np.float32)
    out_labels = np.zeros(stat.shape, dtype=np.int32)
    next_id = 1

    signs = (1, -1) if two_sided else (1,)
    for sign in signs:
        active = (stat >= thr) if sign > 0 else (stat <= -thr)
        lbl, n_comp = label_connected_components_3d(active, connectivity=connectivity)
        if n_comp == 0:
            continue
        counts = np.bincount(lbl.ravel(), minlength=n_comp + 1)
        for cid in range(1, n_comp + 1):
            if counts[cid] >= min_k:
                comp_mask = lbl == cid
                out_stat[comp_mask] = stat[comp_mask].astype(np.float32)
                out_labels[comp_mask] = next_id
                next_id += 1

    return out_stat, out_labels


def load_covariates_table(table_path, columns):
    """Load numeric covariate columns from a TSV/CSV file (e.g. BIDS participants.tsv)."""
    import csv

    path = Path(table_path)
    text = path.read_text(encoding="utf-8")
    dialect_delim = "\t" if path.suffix.lower() == ".tsv" else ","
    reader = csv.DictReader(text.splitlines(), delimiter=dialect_delim)
    if reader.fieldnames is None:
        raise ValueError(f"Empty covariate table: {path}")
    missing = [c for c in columns if c not in reader.fieldnames]
    if missing:
        raise ValueError(f"Missing covariate columns {missing} in {path}; available: {reader.fieldnames}")
    rows = []
    for row in reader:
        rows.append([float(row[c]) for c in columns])
    if not rows:
        raise ValueError(f"No data rows found in {path}")
    return np.asarray(rows, dtype=np.float64)


def load_atlas_labels(label_txt_path):
    """Parse common atlas label text files (AAL3 '<id> <name> ...' or TSV/CSV '<id> <name>')."""
    mapping = {}
    if label_txt_path is None:
        return mapping
    path = Path(label_txt_path)
    if not path.is_file():
        return mapping
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().replace(",", " ").replace("\t", " ").split()
        if len(parts) < 2:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        mapping[idx] = parts[1]
    return mapping


def extract_cluster_peaks(stat_map, affine, *, threshold=3.0, min_cluster_size=10,
                          connectivity=18, two_sided=False, atlas_vol=None,
                          atlas_affine=None, label_names=None):
    """Extract SPM-style cluster peak coordinate table with optional atlas region annotation."""
    stat = np.asarray(stat_map, dtype=np.float64)
    aff = np.asarray(affine, dtype=np.float64)
    thresh_map, label_map = cluster_threshold(
        stat, threshold, min_cluster_size=min_cluster_size,
        connectivity=connectivity, two_sided=two_sided,
    )

    resampled_atlas = None
    if atlas_vol is not None and atlas_affine is not None:
        resampled_atlas = resample_atlas_nearest(atlas_vol, atlas_affine, stat.shape, aff)

    n_clusters = int(label_map.max())
    rows = []
    for cid in range(1, n_clusters + 1):
        coords = np.argwhere(label_map == cid)
        vals = stat[coords[:, 0], coords[:, 1], coords[:, 2]]
        peak_local = int(np.argmax(np.abs(vals)))
        pi, pj, pk = (int(coords[peak_local, 0]), int(coords[peak_local, 1]), int(coords[peak_local, 2]))
        peak_val = float(vals[peak_local])
        world = aff[:3, :3] @ np.array([pi, pj, pk], dtype=np.float64) + aff[:3, 3]

        atlas_id = 0
        region = ""
        if resampled_atlas is not None:
            atlas_id = int(resampled_atlas[pi, pj, pk])
            if atlas_id > 0:
                region = (label_names or {}).get(atlas_id, f"ROI_{atlas_id}")

        rows.append({
            "cluster_id": cid,
            "sign": "+" if peak_val >= 0 else "-",
            "voxels": int(coords.shape[0]),
            "peak_stat": peak_val,
            "mni_x": float(world[0]),
            "mni_y": float(world[1]),
            "mni_z": float(world[2]),
            "atlas_id": atlas_id,
            "region": region,
        })

    rows.sort(key=lambda r: (r["voxels"], abs(r["peak_stat"])), reverse=True)
    for new_id, r in enumerate(rows, start=1):
        r["cluster_id"] = new_id
    return rows, thresh_map, label_map


def write_cluster_peaks_tsv(path, rows):
    """Write SPM-style cluster peak coordinate table to TSV."""
    cols = ["cluster_id", "sign", "voxels", "peak_stat", "mni_x", "mni_y", "mni_z", "atlas_id", "region"]
    lines = ["\t".join(cols)]
    for r in rows:
        lines.append("\t".join([
            str(r["cluster_id"]),
            r["sign"],
            str(r["voxels"]),
            f"{r['peak_stat']:.4f}",
            f"{r['mni_x']:.1f}",
            f"{r['mni_y']:.1f}",
            f"{r['mni_z']:.1f}",
            str(r["atlas_id"]),
            r["region"],
        ]))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_stats_html(summary, peak_rows, *, title="Second-Level Group Statistics Report"):
    """Render a standalone offline HTML report with summary cards and cluster peak table."""
    cards = [
        ("Design", summary["design"]),
        ("Subjects", str(summary["n_subjects"])),
        ("Degrees of Freedom", str(summary["df"])),
        ("Mask Voxels", str(summary["n_voxels"])),
        ("FDR < 0.05 Voxels", str(summary["fdr_significant_voxels"])),
        ("Clusters Found", str(len(peak_rows))),
    ]
    card_html = "\n".join(
        f'<div class="card"><div class="label">{escape(k)}</div><div class="val">{escape(v)}</div></div>'
        for k, v in cards
    )
    table_rows = "\n".join(
        f"<tr><td>{r['cluster_id']}</td><td>{escape(r['sign'])}</td><td>{r['voxels']}</td>"
        f"<td>{r['peak_stat']:.3f}</td><td>({r['mni_x']:.1f}, {r['mni_y']:.1f}, {r['mni_z']:.1f})</td>"
        f"<td>{escape(r['region'] or '-')}</td></tr>"
        for r in peak_rows
    )
    if not table_rows:
        table_rows = '<tr><td colspan="6" style="text-align:center;color:#6b7280;">No clusters survived thresholding.</td></tr>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #f3f4f6; color: #111827; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 920px; margin: 0 auto; }}
  h1 {{ font-size: 20px; margin: 0 0 16px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .card {{ background: #fff; border-radius: 8px; padding: 12px 14px; box-shadow: 0 1px 2px rgba(0,0,0,.06); }}
  .card .label {{ font-size: 11px; color: #6b7280; text-transform: uppercase; letter-spacing: .04em; }}
  .card .val {{ font-size: 17px; font-weight: 600; margin-top: 4px; }}
  .panel {{ background: #fff; border-radius: 8px; padding: 18px; box-shadow: 0 1px 2px rgba(0,0,0,.06); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e5e7eb; text-align: left; }}
  th {{ background: #f9fafb; font-weight: 600; color: #374151; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{escape(title)}</h1>
  <div class="cards">{card_html}</div>
  <div class="panel">
    <h2 style="font-size:15px;margin:0 0 12px;">Cluster Peak Coordinates (|T| &ge; {summary['cluster_t_threshold']:.2f}, k &ge; {summary['min_cluster_size']})</h2>
    <table>
      <thead><tr><th>Cluster</th><th>Sign</th><th>Voxels (k)</th><th>Peak T</th><th>MNI (mm)</th><th>Atlas Region</th></tr></thead>
      <tbody>{table_rows}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""


def _load_map_stack(paths):
    imgs = [load_nifti(p) for p in paths]
    if not imgs:
        raise ValueError("Provide at least one input 3D NIfTI map.")
    ref = imgs[0]
    arrs = []
    for img, p in zip(imgs, paths):
        if img.shape[:3] != ref.shape[:3]:
            raise ValueError(f"Map {p} shape {img.shape[:3]} does not match reference {ref.shape[:3]}.")
        arrs.append(img.frame(dtype=np.float64))
    return np.stack(arrs, axis=0), ref


def run_group_stats(maps_a, output_dir, *, design="one-sample", maps_b=None, covariates=None,
                    mask_path=None, tpm_path=None, alpha=0.05, cluster_t_threshold=3.0,
                    min_cluster_size=10, two_sided=False, atlas_path=None,
                    atlas_labels_path=None, n_permutations=0, seed=42):
    """Run second-level group statistics, multiple-comparison correction, and peak reporting."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    stack_a, ref_img = _load_map_stack(maps_a)
    mask = None
    if mask_path is not None:
        mask = load_nifti(mask_path).frame() > 0
    elif tpm_path is not None:
        mask = brain_mask_from_tpm(tpm_path, ref_img.shape[:3], ref_img.affine)

    if design == "one-sample":
        res = one_sample_ttest(stack_a, covariates=covariates, mask=mask)
        n_sub = stack_a.shape[0]
    elif design == "two-sample":
        if not maps_b:
            raise ValueError("two-sample design requires maps_b.")
        stack_b, _ = _load_map_stack(maps_b)
        res = two_sample_ttest(stack_a, stack_b, covariates=covariates, mask=mask)
        n_sub = stack_a.shape[0] + stack_b.shape[0]
    elif design == "paired":
        if not maps_b or len(maps_b) != len(maps_a):
            raise ValueError("paired design requires maps_b with the same length as maps_a.")
        stack_b, _ = _load_map_stack(maps_b)
        res = paired_ttest(stack_a, stack_b, mask=mask)
        n_sub = stack_a.shape[0]
    else:
        raise ValueError(f"Unknown design: {design}")

    p_for_corr = res["p_two_sided"] if two_sided else res["p_one_sided"]
    q_fdr, fdr_reject = fdr_bh(p_for_corr, mask=res["mask"], alpha=alpha)
    p_bonf, bonf_reject = bonferroni_fwe(p_for_corr, mask=res["mask"], alpha=alpha)

    atlas_vol = None
    atlas_aff = None
    label_names = {}
    if atlas_path is not None:
        aimg = load_nifti(atlas_path)
        atlas_vol = aimg.frame(dtype=np.float64)
        atlas_aff = aimg.affine
        lbl_path = Path(atlas_labels_path) if atlas_labels_path is not None else Path(f"{atlas_path}.txt")
        label_names = load_atlas_labels(lbl_path)

    peaks, thresh_t, cluster_lbl = extract_cluster_peaks(
        res["t"], ref_img.affine,
        threshold=cluster_t_threshold, min_cluster_size=min_cluster_size,
        two_sided=two_sided, atlas_vol=atlas_vol, atlas_affine=atlas_aff,
        label_names=label_names,
    )

    for fname, arr in (
        ("con_0001.nii", res["con"]),
        ("ResMS.nii", res["resms"]),
        ("spmT_0001.nii", res["t"]),
        ("spmZ_0001.nii", res["z"]),
        ("p_uncorrected.nii", p_for_corr),
        ("q_fdr.nii", q_fdr),
        ("p_bonferroni.nii", p_bonf),
        ("thresholded_t.nii", thresh_t),
    ):
        save_nifti(out / fname, arr, affine=ref_img.affine, like=ref_img, dtype=np.float32, space_code=2)
    save_nifti(out / "cluster_labels.nii", cluster_lbl, affine=ref_img.affine, like=ref_img,
               dtype=np.int16, space_code=2)

    perm_info = None
    if n_permutations > 0 and design in ("one-sample", "paired"):
        perm_data = stack_a if design == "one-sample" else (stack_a - stack_b)
        perm_res = sign_flip_permutation_fwe(
            perm_data, n_permutations=n_permutations, mask=res["mask"],
            two_sided=two_sided, seed=seed,
        )
        save_nifti(out / "p_perm_fwe.nii", perm_res["p_fwe"], affine=ref_img.affine, like=ref_img,
                   dtype=np.float32, space_code=2)
        perm_info = {
            "n_permutations": int(n_permutations),
            "t_fwe_05": perm_res["t_fwe_05"],
            "significant_voxels": int(np.count_nonzero((perm_res["p_fwe"] <= alpha) & res["mask"])),
        }

    write_cluster_peaks_tsv(out / "cluster_peaks.tsv", peaks)
    summary = {
        "design": design,
        "n_subjects": int(n_sub),
        "df": res["df"],
        "n_voxels": res["n_voxels"],
        "alpha": float(alpha),
        "two_sided": bool(two_sided),
        "fdr_significant_voxels": int(np.count_nonzero(fdr_reject)),
        "bonferroni_significant_voxels": int(np.count_nonzero(bonf_reject)),
        "cluster_t_threshold": float(cluster_t_threshold),
        "min_cluster_size": int(min_cluster_size),
        "n_clusters": len(peaks),
        "permutation_fwe": perm_info,
    }
    (out / "stats_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    html = render_stats_html(summary, peaks, title=f"Group Statistics ({design}) — {out.name}")
    (out / "stats_report.html").write_text(html, encoding="utf-8")
    return out
