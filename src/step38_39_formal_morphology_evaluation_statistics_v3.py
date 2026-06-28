# -*- coding: utf-8 -*-
"""
Step38_39 v3: Formal Morphology Evaluation + Multi-realisation Statistics

Purpose
-------
Evaluate Step37 v3 structure-preserving reconstructions and aggregate
multi-realisation statistics.

Input
-----
    <PROJECT_ROOT>/results/results_1/step32_multilevel_pyramid_template/multilevel_template_config.json
    <PROJECT_ROOT>/results/results_1/step37_formal_multirealisation_reconstruction_v3/step37_multirealisation_manifest.json

Output
------
    <PROJECT_ROOT>/results/results_1/step38_39_formal_morphology_evaluation_statistics_v3

Metrics
-------
    1. phase fraction error
    2. interface / surface area density error
    3. sampled triple-phase-boundary density error
    4. connected components
    5. largest connected component ratio error
    6. x/y/z percolation match
    7. sampled S2 / TPCF error
    8. mean ± std across realisations

Server path handling
--------------------
Set environment variable MICROREC_PROJECT_ROOT if running on Linux server:

    export MICROREC_PROJECT_ROOT=/home/ubuntu/microstructure-reconstruction
"""

import argparse
import csv
import json
import math
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

try:
    from scipy import ndimage as ndi
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


# ============================================================
# Project root
# ============================================================

def resolve_project_root() -> Path:
    env_root = os.environ.get("MICROREC_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()

    win_root = Path(r"D:\microstructure-reconstruction")
    if win_root.exists():
        return win_root

    return Path.cwd().resolve()


PROJECT_ROOT = resolve_project_root()
RESULTS_ROOT = PROJECT_ROOT / "results" / "results_1"

STEP32_CONFIG_PATH = (
    RESULTS_ROOT
    / "step32_multilevel_pyramid_template"
    / "multilevel_template_config.json"
)

STEP37_MANIFEST_PATH = (
    RESULTS_ROOT
    / "step37_formal_multirealisation_reconstruction_v3"
    / "step37_multirealisation_manifest.json"
)

OUTPUT_DIR = RESULTS_ROOT / "step38_39_formal_morphology_evaluation_statistics_v3"

OUTPUT_MANIFEST_JSON = OUTPUT_DIR / "step38_39_morphology_statistics_manifest.json"
OUTPUT_PER_REALISATION_CSV = OUTPUT_DIR / "step38_per_realisation_morphology_metrics.csv"
OUTPUT_STATISTICS_CSV = OUTPUT_DIR / "step39_multirealisation_statistics.csv"
OUTPUT_SUMMARY_TXT = OUTPUT_DIR / "step38_39_morphology_statistics_summary.txt"

CASES = ["WF1", "OI", "WF2", "GI"]


# ============================================================
# Utilities
# ============================================================

def now_string() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def seconds_to_hms(seconds: float) -> str:
    seconds = int(round(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def ensure_dir(path: Path, clean: bool = False) -> None:
    if clean and path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSON not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_builtin(data), f, indent=2, ensure_ascii=False)


def to_builtin(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def parse_cases(cases_arg: str) -> List[str]:
    if cases_arg == "ALL":
        return CASES
    out = [x.strip() for x in cases_arg.split(",") if x.strip()]
    for c in out:
        if c not in CASES:
            raise ValueError(f"Unsupported case: {c}")
    return out


def parse_distances(s: str) -> List[int]:
    out = [int(x.strip()) for x in s.split(",") if x.strip()]
    out = sorted(set(out))
    if not out:
        raise ValueError("No S2 distances provided.")
    return out


def phase_counts(volume: np.ndarray, n_phases: int) -> np.ndarray:
    return np.bincount(volume.reshape(-1), minlength=n_phases).astype(np.int64)


def phase_fractions_from_counts(counts: np.ndarray) -> np.ndarray:
    return counts.astype(np.float64) / max(float(np.sum(counts)), 1.0)


def mean_std(values: List[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0


# ============================================================
# Reference and recon collection
# ============================================================

def get_reference_high_volume_path(step32_config: Dict[str, Any], case_name: str) -> Path:
    case_cfg = step32_config["cases"][case_name]
    level_cfg = case_cfg["levels"]["high_256"]
    return Path(level_cfg["volume_labels_path"])


def collect_reconstruction_records(
    step37_manifest: Dict[str, Any],
    case_name: str,
    max_realisations: int,
) -> List[Dict[str, Any]]:
    realisations = step37_manifest["cases"][case_name]["realisations"]

    records = []
    for realisation_name in sorted(realisations.keys()):
        rec = realisations[realisation_name]
        records.append({
            "case": case_name,
            "realisation": realisation_name,
            "realisation_index": int(rec["realisation_index"]),
            "volume_path": str(rec["final_high_256_path"]),
            "source_record": rec,
        })

    if max_realisations > 0:
        records = records[:max_realisations]

    return records


# ============================================================
# Morphology metrics
# ============================================================

def compute_surface_metrics(volume: np.ndarray, n_phases: int) -> Dict[str, Any]:
    total_voxels = int(volume.size)

    dx = volume[:, :, 1:] != volume[:, :, :-1]
    dy = volume[:, 1:, :] != volume[:, :-1, :]
    dz = volume[1:, :, :] != volume[:-1, :, :]

    total_interface_faces = int(np.count_nonzero(dx) + np.count_nonzero(dy) + np.count_nonzero(dz))
    interface_area_density = float(total_interface_faces / total_voxels)

    phase_surface_faces = np.zeros((n_phases,), dtype=np.int64)

    for p in range(n_phases):
        b = volume == p
        phase_surface_faces[p] += int(np.count_nonzero(b[:, :, 1:] != b[:, :, :-1]))
        phase_surface_faces[p] += int(np.count_nonzero(b[:, 1:, :] != b[:, :-1, :]))
        phase_surface_faces[p] += int(np.count_nonzero(b[1:, :, :] != b[:-1, :, :]))

    return {
        "interface_faces": total_interface_faces,
        "interface_area_density": interface_area_density,
        "phase_surface_faces": {str(p): int(phase_surface_faces[p]) for p in range(n_phases)},
        "phase_surface_area_density": {
            str(p): float(phase_surface_faces[p] / total_voxels)
            for p in range(n_phases)
        },
    }


def compute_sampled_tpb_density(
    volume: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    z_size, y_size, x_size = volume.shape

    if z_size < 2 or y_size < 2 or x_size < 2:
        return {
            "tpb_sample_count": 0,
            "tpb_like_blocks": 0,
            "tpb_density_sampled": 0.0,
        }

    z = rng.integers(0, z_size - 1, size=n_samples)
    y = rng.integers(0, y_size - 1, size=n_samples)
    x = rng.integers(0, x_size - 1, size=n_samples)

    count = 0

    for i in range(n_samples):
        block = volume[
            z[i]:z[i] + 2,
            y[i]:y[i] + 2,
            x[i]:x[i] + 2,
        ]
        if len(np.unique(block)) >= 3:
            count += 1

    return {
        "tpb_sample_count": int(n_samples),
        "tpb_like_blocks": int(count),
        "tpb_density_sampled": float(count / max(n_samples, 1)),
    }


def percolates_axis(labeled: np.ndarray, axis: int) -> bool:
    if axis == 0:
        a = labeled[0, :, :]
        b = labeled[-1, :, :]
    elif axis == 1:
        a = labeled[:, 0, :]
        b = labeled[:, -1, :]
    elif axis == 2:
        a = labeled[:, :, 0]
        b = labeled[:, :, -1]
    else:
        raise ValueError(axis)

    la = np.unique(a)
    lb = np.unique(b)

    la = la[la != 0]
    lb = lb[lb != 0]

    if la.size == 0 or lb.size == 0:
        return False

    common = np.intersect1d(la, lb, assume_unique=False)
    return bool(common.size > 0)


def compute_connected_components(volume: np.ndarray, n_phases: int) -> Dict[str, Any]:
    if not SCIPY_AVAILABLE:
        raise RuntimeError(
            "scipy is required for connected component analysis. "
            "Install scipy in the microrec environment."
        )

    structure = ndi.generate_binary_structure(rank=3, connectivity=1)
    out = {}

    for p in range(n_phases):
        mask = volume == p
        phase_count = int(np.count_nonzero(mask))

        if phase_count == 0:
            out[str(p)] = {
                "phase_count": 0,
                "n_components": 0,
                "largest_component_size": 0,
                "largest_component_ratio_within_phase": 0.0,
                "percolates_x": False,
                "percolates_y": False,
                "percolates_z": False,
            }
            continue

        labeled, n_components = ndi.label(mask, structure=structure)
        n_components = int(n_components)

        if n_components == 0:
            largest_size = 0
        else:
            comp_counts = np.bincount(labeled.reshape(-1))
            comp_counts[0] = 0
            largest_size = int(np.max(comp_counts))

        out[str(p)] = {
            "phase_count": phase_count,
            "n_components": n_components,
            "largest_component_size": largest_size,
            "largest_component_ratio_within_phase": float(largest_size / max(phase_count, 1)),
            "percolates_x": bool(percolates_axis(labeled, axis=2)),
            "percolates_y": bool(percolates_axis(labeled, axis=1)),
            "percolates_z": bool(percolates_axis(labeled, axis=0)),
        }

    return out


def compute_sampled_s2(
    volume: np.ndarray,
    n_phases: int,
    distances: List[int],
    pairs_per_distance: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    z_size, y_size, x_size = volume.shape

    result: Dict[str, Any] = {}

    axes = {
        "x": 2,
        "y": 1,
        "z": 0,
    }

    for axis_name, axis in axes.items():
        result[axis_name] = {}

        for d in distances:
            if d <= 0:
                continue

            if axis == 2 and x_size <= d:
                continue
            if axis == 1 and y_size <= d:
                continue
            if axis == 0 and z_size <= d:
                continue

            if axis == 2:
                z = rng.integers(0, z_size, size=pairs_per_distance)
                y = rng.integers(0, y_size, size=pairs_per_distance)
                x = rng.integers(0, x_size - d, size=pairs_per_distance)
                a = volume[z, y, x]
                b = volume[z, y, x + d]

            elif axis == 1:
                z = rng.integers(0, z_size, size=pairs_per_distance)
                y = rng.integers(0, y_size - d, size=pairs_per_distance)
                x = rng.integers(0, x_size, size=pairs_per_distance)
                a = volume[z, y, x]
                b = volume[z, y + d, x]

            else:
                z = rng.integers(0, z_size - d, size=pairs_per_distance)
                y = rng.integers(0, y_size, size=pairs_per_distance)
                x = rng.integers(0, x_size, size=pairs_per_distance)
                a = volume[z, y, x]
                b = volume[z + d, y, x]

            per_phase = {}

            for p in range(n_phases):
                per_phase[str(p)] = float(np.mean((a == p) & (b == p)))

            result[axis_name][str(d)] = per_phase

    return result


def compute_volume_metrics(
    volume_path: Path,
    case_name: str,
    volume_role: str,
    realisation: str,
    n_phases: int,
    args: argparse.Namespace,
    seed_offset: int,
) -> Dict[str, Any]:
    start = time.time()

    volume = np.load(volume_path).astype(np.uint8)

    if volume.ndim != 3:
        raise RuntimeError(f"Volume must be 3D: {volume_path}")

    rng = np.random.default_rng(int(args.seed) + int(seed_offset))

    counts = phase_counts(volume, n_phases)
    fractions = phase_fractions_from_counts(counts)

    surface = compute_surface_metrics(volume, n_phases)

    tpb = compute_sampled_tpb_density(
        volume=volume,
        n_samples=int(args.tpb_samples),
        rng=rng,
    )

    if args.skip_connected:
        connected = {}
    else:
        connected = compute_connected_components(volume, n_phases)

    s2 = compute_sampled_s2(
        volume=volume,
        n_phases=n_phases,
        distances=parse_distances(args.s2_distances),
        pairs_per_distance=int(args.s2_pairs_per_distance),
        rng=rng,
    )

    elapsed = time.time() - start

    return {
        "case": case_name,
        "volume_role": volume_role,
        "realisation": realisation,
        "volume_path": str(volume_path),
        "shape": list(volume.shape),
        "n_phases": int(n_phases),
        "phase_counts": {str(p): int(counts[p]) for p in range(n_phases)},
        "phase_fractions": {str(p): float(fractions[p]) for p in range(n_phases)},
        "interface_area_density": surface["interface_area_density"],
        "phase_surface_area_density": surface["phase_surface_area_density"],
        "tpb_density_sampled": tpb["tpb_density_sampled"],
        "connected_components": connected,
        "s2_sampled": s2,
        "elapsed_seconds": float(elapsed),
        "elapsed_hms": seconds_to_hms(elapsed),
    }


# ============================================================
# Comparison metrics
# ============================================================

def compare_s2(ref_s2: Dict[str, Any], rec_s2: Dict[str, Any], n_phases: int) -> Dict[str, float]:
    diffs = []

    for axis_name in ref_s2.keys():
        for d in ref_s2[axis_name].keys():
            if axis_name not in rec_s2 or d not in rec_s2[axis_name]:
                continue
            for p in range(n_phases):
                a = float(ref_s2[axis_name][d][str(p)])
                b = float(rec_s2[axis_name][d][str(p)])
                diffs.append(b - a)

    if not diffs:
        return {
            "s2_mae": 0.0,
            "s2_rmse": 0.0,
            "s2_max_abs_error": 0.0,
        }

    arr = np.asarray(diffs, dtype=np.float64)

    return {
        "s2_mae": float(np.mean(np.abs(arr))),
        "s2_rmse": float(np.sqrt(np.mean(arr ** 2))),
        "s2_max_abs_error": float(np.max(np.abs(arr))),
    }


def compare_connected(ref_conn: Dict[str, Any], rec_conn: Dict[str, Any], n_phases: int) -> Dict[str, float]:
    if not ref_conn or not rec_conn:
        return {
            "largest_component_ratio_mae": 0.0,
            "component_count_log_mae": 0.0,
            "percolation_match_fraction": 0.0,
        }

    largest_diffs = []
    comp_log_diffs = []
    percolation_matches = []

    for p in range(n_phases):
        rp = ref_conn[str(p)]
        cp = rec_conn[str(p)]

        largest_diffs.append(
            abs(
                float(cp["largest_component_ratio_within_phase"])
                - float(rp["largest_component_ratio_within_phase"])
            )
        )

        comp_log_diffs.append(
            abs(
                math.log1p(float(cp["n_components"]))
                - math.log1p(float(rp["n_components"]))
            )
        )

        for axis_name in ["x", "y", "z"]:
            r_key = f"percolates_{axis_name}"
            percolation_matches.append(bool(cp[r_key]) == bool(rp[r_key]))

    return {
        "largest_component_ratio_mae": float(np.mean(largest_diffs)),
        "component_count_log_mae": float(np.mean(comp_log_diffs)),
        "percolation_match_fraction": float(np.mean(percolation_matches)) if percolation_matches else 0.0,
    }


def compare_metrics(
    ref: Dict[str, Any],
    rec: Dict[str, Any],
    n_phases: int,
) -> Dict[str, Any]:
    ref_frac = np.asarray([ref["phase_fractions"][str(p)] for p in range(n_phases)], dtype=np.float64)
    rec_frac = np.asarray([rec["phase_fractions"][str(p)] for p in range(n_phases)], dtype=np.float64)

    phase_fraction_l1 = float(np.sum(np.abs(rec_frac - ref_frac)))
    phase_fraction_linf = float(np.max(np.abs(rec_frac - ref_frac)))

    interface_abs_error = float(abs(rec["interface_area_density"] - ref["interface_area_density"]))
    tpb_abs_error = float(abs(rec["tpb_density_sampled"] - ref["tpb_density_sampled"]))

    phase_surface_diffs = []
    for p in range(n_phases):
        phase_surface_diffs.append(
            abs(
                float(rec["phase_surface_area_density"][str(p)])
                - float(ref["phase_surface_area_density"][str(p)])
            )
        )

    s2_cmp = compare_s2(ref["s2_sampled"], rec["s2_sampled"], n_phases)
    conn_cmp = compare_connected(ref["connected_components"], rec["connected_components"], n_phases)

    out = {
        "phase_fraction_l1": phase_fraction_l1,
        "phase_fraction_linf": phase_fraction_linf,
        "interface_area_density_abs_error": interface_abs_error,
        "phase_surface_area_density_mae": float(np.mean(phase_surface_diffs)),
        "phase_surface_area_density_max_abs_error": float(np.max(phase_surface_diffs)),
        "tpb_density_abs_error": tpb_abs_error,
    }

    out.update(s2_cmp)
    out.update(conn_cmp)

    return out


# ============================================================
# Writers
# ============================================================

def write_per_realisation_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "case",
        "realisation",
        "volume_path",
        "phase_fraction_l1",
        "phase_fraction_linf",
        "interface_area_density_abs_error",
        "phase_surface_area_density_mae",
        "phase_surface_area_density_max_abs_error",
        "tpb_density_abs_error",
        "s2_mae",
        "s2_rmse",
        "s2_max_abs_error",
        "largest_component_ratio_mae",
        "component_count_log_mae",
        "percolation_match_fraction",
        "evaluation_elapsed_hms",
    ]

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def aggregate_statistics(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    metrics = [
        "phase_fraction_l1",
        "phase_fraction_linf",
        "interface_area_density_abs_error",
        "phase_surface_area_density_mae",
        "phase_surface_area_density_max_abs_error",
        "tpb_density_abs_error",
        "s2_mae",
        "s2_rmse",
        "s2_max_abs_error",
        "largest_component_ratio_mae",
        "component_count_log_mae",
        "percolation_match_fraction",
    ]

    out_rows = []

    cases = sorted(set(row["case"] for row in rows))

    for case_name in cases:
        case_rows = [r for r in rows if r["case"] == case_name]

        summary = {
            "case": case_name,
            "n_realisations": len(case_rows),
        }

        for m in metrics:
            values = [float(r[m]) for r in case_rows]
            mu, sd = mean_std(values)
            summary[f"{m}_mean"] = mu
            summary[f"{m}_std"] = sd
            summary[f"{m}_min"] = float(np.min(values))
            summary[f"{m}_max"] = float(np.max(values))

        out_rows.append(summary)

    return out_rows


def write_statistics_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_txt(manifest: Dict[str, Any], statistics_rows: List[Dict[str, Any]], path: Path) -> None:
    lines = []

    lines.append("=" * 120)
    lines.append("Step38_39 v3 Formal Morphology Evaluation + Multi-realisation Statistics Summary")
    lines.append("=" * 120)
    lines.append(f"Created at: {manifest['created_at']}")
    lines.append(f"Finished at: {manifest.get('finished_at')}")
    lines.append(f"Formal mainline: {manifest['formal_mainline']}")
    lines.append(f"Debug or postprocess: {manifest['debug_or_postprocess']}")
    lines.append(f"Output dir: {manifest['output_dir']}")
    lines.append(f"Total elapsed: {manifest.get('total_elapsed_hms')}")
    lines.append("")

    lines.append("Policy")
    lines.append("-" * 120)
    for k, v in manifest["policy"].items():
        lines.append(f"{k}: {v}")
    lines.append("")

    lines.append("Case-level mean ± std")
    lines.append("-" * 120)
    lines.append(
        "case | n | phase_L1 | S2_MAE | interface_err | surface_MAE | "
        "TPB_err | largest_comp_MAE | percolation_match"
    )

    for row in statistics_rows:
        lines.append(
            f"{row['case']} | "
            f"{row['n_realisations']} | "
            f"{row['phase_fraction_l1_mean']:.8f} ± {row['phase_fraction_l1_std']:.8f} | "
            f"{row['s2_mae_mean']:.8f} ± {row['s2_mae_std']:.8f} | "
            f"{row['interface_area_density_abs_error_mean']:.8f} ± {row['interface_area_density_abs_error_std']:.8f} | "
            f"{row['phase_surface_area_density_mae_mean']:.8f} ± {row['phase_surface_area_density_mae_std']:.8f} | "
            f"{row['tpb_density_abs_error_mean']:.8f} ± {row['tpb_density_abs_error_std']:.8f} | "
            f"{row['largest_component_ratio_mae_mean']:.8f} ± {row['largest_component_ratio_mae_std']:.8f} | "
            f"{row['percolation_match_fraction_mean']:.8f} ± {row['percolation_match_fraction_std']:.8f}"
        )

    lines.append("")
    lines.append("Output files")
    lines.append("-" * 120)
    lines.append(f"Manifest: {OUTPUT_MANIFEST_JSON}")
    lines.append(f"Per-realisation CSV: {OUTPUT_PER_REALISATION_CSV}")
    lines.append(f"Statistics CSV: {OUTPUT_STATISTICS_CSV}")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================
# Main build
# ============================================================

def build_step38_39(args: argparse.Namespace) -> Dict[str, Any]:
    ensure_dir(OUTPUT_DIR, clean=args.clean)

    start_all = time.time()

    requested_cases = parse_cases(args.cases)

    step32_config = load_json(STEP32_CONFIG_PATH)
    step37_manifest = load_json(STEP37_MANIFEST_PATH)

    manifest: Dict[str, Any] = {
        "step": "Step38_39",
        "name": "formal_morphology_evaluation_and_multirealisation_statistics_v3",
        "created_at": now_string(),
        "formal_mainline": True,
        "debug_or_postprocess": False,
        "project_root": str(PROJECT_ROOT),
        "results_root": str(RESULTS_ROOT),
        "input_step32_config": str(STEP32_CONFIG_PATH),
        "input_step37_manifest": str(STEP37_MANIFEST_PATH),
        "output_dir": str(OUTPUT_DIR),
        "policy": {
            "cases": requested_cases,
            "level": "high_256",
            "max_realisations": int(args.max_realisations),
            "s2_distances": parse_distances(args.s2_distances),
            "s2_pairs_per_distance": int(args.s2_pairs_per_distance),
            "tpb_samples": int(args.tpb_samples),
            "skip_connected": bool(args.skip_connected),
            "connected_components_exact": not bool(args.skip_connected),
            "seed": int(args.seed),
            "combined_step38_and_step39": True,
            "evaluates_step37_v3": True,
        },
        "references": {},
        "reconstructions": {},
        "statistics": {},
    }

    per_realisation_rows: List[Dict[str, Any]] = []

    for case_idx, case_name in enumerate(requested_cases):
        print("")
        print("=" * 120)
        print(f"[Step38_39-v3] Case: {case_name}")
        print("=" * 120)

        n_phases = int(step32_config["cases"][case_name]["n_phases"])
        reference_path = get_reference_high_volume_path(step32_config, case_name)

        print(f"[Step38_39-v3] Evaluating reference: {reference_path}")

        ref_metrics = compute_volume_metrics(
            volume_path=reference_path,
            case_name=case_name,
            volume_role="reference",
            realisation="reference",
            n_phases=n_phases,
            args=args,
            seed_offset=case_idx * 100000,
        )

        manifest["references"][case_name] = ref_metrics
        manifest["reconstructions"][case_name] = {}

        records = collect_reconstruction_records(
            step37_manifest=step37_manifest,
            case_name=case_name,
            max_realisations=int(args.max_realisations),
        )

        for rec_idx, rec in enumerate(records, start=1):
            realisation = rec["realisation"]
            volume_path = Path(rec["volume_path"])

            print(
                f"[Step38_39-v3] {case_name} {realisation} "
                f"({rec_idx}/{len(records)}): {volume_path}"
            )

            rec_metrics = compute_volume_metrics(
                volume_path=volume_path,
                case_name=case_name,
                volume_role="reconstruction",
                realisation=realisation,
                n_phases=n_phases,
                args=args,
                seed_offset=case_idx * 100000 + rec_idx * 1000,
            )

            cmp_metrics = compare_metrics(
                ref=ref_metrics,
                rec=rec_metrics,
                n_phases=n_phases,
            )

            row = {
                "case": case_name,
                "realisation": realisation,
                "volume_path": str(volume_path),
                "evaluation_elapsed_hms": rec_metrics["elapsed_hms"],
            }
            row.update(cmp_metrics)

            per_realisation_rows.append(row)

            manifest["reconstructions"][case_name][realisation] = {
                "metrics": rec_metrics,
                "comparison_to_reference": cmp_metrics,
            }

            write_per_realisation_csv(per_realisation_rows, OUTPUT_PER_REALISATION_CSV)
            save_json(manifest, OUTPUT_MANIFEST_JSON)

    statistics_rows = aggregate_statistics(per_realisation_rows)

    for row in statistics_rows:
        manifest["statistics"][row["case"]] = row

    elapsed = time.time() - start_all

    manifest["finished_at"] = now_string()
    manifest["total_elapsed_seconds"] = float(elapsed)
    manifest["total_elapsed_hms"] = seconds_to_hms(elapsed)

    save_json(manifest, OUTPUT_MANIFEST_JSON)
    write_per_realisation_csv(per_realisation_rows, OUTPUT_PER_REALISATION_CSV)
    write_statistics_csv(statistics_rows, OUTPUT_STATISTICS_CSV)
    write_summary_txt(manifest, statistics_rows, OUTPUT_SUMMARY_TXT)

    return manifest


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step38_39 v3: morphology evaluation and multi-realisation statistics."
    )

    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--cases", type=str, default="ALL")
    parser.add_argument(
        "--max-realisations",
        type=int,
        default=0,
        help="0 means all realisations.",
    )

    parser.add_argument(
        "--s2-distances",
        type=str,
        default="1,2,4,8,16,24,32,48,64",
    )

    parser.add_argument(
        "--s2-pairs-per-distance",
        type=int,
        default=20000,
    )

    parser.add_argument(
        "--tpb-samples",
        type=int,
        default=100000,
    )

    parser.add_argument(
        "--skip-connected",
        action="store_true",
        help="Skip exact connected component analysis.",
    )

    parser.add_argument("--seed", type=int, default=20260623)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.s2_pairs_per_distance <= 0:
        raise ValueError("--s2-pairs-per-distance must be positive.")

    if args.tpb_samples <= 0:
        raise ValueError("--tpb-samples must be positive.")

    print("=" * 120)
    print("Step38_39 v3: Formal Morphology Evaluation + Multi-realisation Statistics")
    print("=" * 120)
    print(f"Project root          : {PROJECT_ROOT}")
    print(f"Results root          : {RESULTS_ROOT}")
    print(f"Input Step32          : {STEP32_CONFIG_PATH}")
    print(f"Input Step37 v3       : {STEP37_MANIFEST_PATH}")
    print(f"Output dir            : {OUTPUT_DIR}")
    print(f"Cases                 : {args.cases}")
    print(f"Max realisations       : {args.max_realisations}")
    print(f"S2 distances           : {args.s2_distances}")
    print(f"S2 pairs per distance  : {args.s2_pairs_per_distance}")
    print(f"TPB samples            : {args.tpb_samples}")
    print(f"Skip connected         : {args.skip_connected}")
    print(f"Seed                   : {args.seed}")
    print("=" * 120)

    manifest = build_step38_39(args)

    print("")
    print("=" * 120)
    print("Step38_39 v3 finished")
    print("=" * 120)
    print(f"Manifest saved to         : {OUTPUT_MANIFEST_JSON}")
    print(f"Per-realisation CSV saved : {OUTPUT_PER_REALISATION_CSV}")
    print(f"Statistics CSV saved      : {OUTPUT_STATISTICS_CSV}")
    print(f"Summary saved to          : {OUTPUT_SUMMARY_TXT}")
    print(f"Total elapsed             : {manifest['total_elapsed_hms']}")
    print("=" * 120)


if __name__ == "__main__":
    main()
