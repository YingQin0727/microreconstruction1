# -*- coding: utf-8 -*-
"""
Step37 v3: Formal Multi-realisation Hierarchical Reconstruction

Purpose
-------
Run Step36 v3 multiple times with different seeds.

This version is designed for the structure-preserving Step36 v3:
    src/step36_formal_hierarchical_gibbs_reconstruction.py

Output
------
    <PROJECT_ROOT>/results/results_1/step37_formal_multirealisation_reconstruction_v3

Recommended smoke test
----------------------
    python src/step37_formal_multirealisation_reconstruction_v3.py --clean --cases ALL --n-realisations 2

Formal run
----------
    python src/step37_formal_multirealisation_reconstruction_v3.py --cases ALL --n-realisations 30

Server path handling
--------------------
Set environment variable MICROREC_PROJECT_ROOT if running on Linux server:

    export MICROREC_PROJECT_ROOT=/home/ubuntu/microstructure-reconstruction

If not set, the script will try:
    1. D:/microstructure-reconstruction
    2. current working directory
"""

import argparse
import csv
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import torch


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
SRC_ROOT = PROJECT_ROOT / "src"
RESULTS_ROOT = PROJECT_ROOT / "results" / "results_1"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import step36_formal_hierarchical_gibbs_reconstruction as step36  # noqa: E402


# Patch Step36 module paths so the same Step36 code works on server.
step36.PROJECT_ROOT = PROJECT_ROOT
step36.SRC_ROOT = SRC_ROOT
step36.RESULTS_ROOT = RESULTS_ROOT
step36.STEP32_CONFIG_PATH = (
    RESULTS_ROOT
    / "step32_multilevel_pyramid_template"
    / "multilevel_template_config.json"
)
step36.STEP34_MANIFEST_PATH = (
    RESULTS_ROOT
    / "step34_formal_multilevel_senn_models"
    / "step34_training_manifest.json"
)

STEP37_OUTPUT_DIR = RESULTS_ROOT / "step37_formal_multirealisation_reconstruction_v3"

OUTPUT_MANIFEST_JSON = STEP37_OUTPUT_DIR / "step37_multirealisation_manifest.json"
OUTPUT_SUMMARY_TXT = STEP37_OUTPUT_DIR / "step37_multirealisation_summary.txt"
OUTPUT_FLAT_CSV = STEP37_OUTPUT_DIR / "step37_multirealisation_flat.csv"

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


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSON not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_builtin(data), f, indent=2, ensure_ascii=False)


def ensure_dir(path: Path, clean: bool = False) -> None:
    if clean and path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def parse_cases(cases_arg: str) -> List[str]:
    if cases_arg == "ALL":
        return CASES
    out = [x.strip() for x in cases_arg.split(",") if x.strip()]
    for c in out:
        if c not in CASES:
            raise ValueError(f"Unsupported case: {c}")
    return out


def make_step36_args(args: argparse.Namespace, case_name: str, seed: int) -> SimpleNamespace:
    return SimpleNamespace(
        cases=case_name,
        clean=False,

        low_sweeps=args.low_sweeps,
        middle_sweeps=args.middle_sweeps,
        high_sweeps=args.high_sweeps,

        low_update_fraction=args.low_update_fraction,
        middle_update_fraction=args.middle_update_fraction,
        high_update_fraction=args.high_update_fraction,

        low_max_updates=args.low_max_updates,
        middle_max_updates=args.middle_max_updates,
        high_max_updates=args.high_max_updates,

        low_temperature=args.low_temperature,
        middle_temperature=args.middle_temperature,
        high_temperature=args.high_temperature,

        composition_strength=args.composition_strength,
        rare_boost_strength=args.rare_boost_strength,
        count_soft_tolerance_fraction=args.count_soft_tolerance_fraction,

        max_correction_candidates=args.max_correction_candidates,
        max_correction_changes=args.max_correction_changes,

        low_smoothness_strength=args.low_smoothness_strength,
        middle_smoothness_strength=args.middle_smoothness_strength,
        high_smoothness_strength=args.high_smoothness_strength,

        low_interface_penalty_strength=args.low_interface_penalty_strength,
        middle_interface_penalty_strength=args.middle_interface_penalty_strength,
        high_interface_penalty_strength=args.high_interface_penalty_strength,

        correction_smoothness_strength=args.correction_smoothness_strength,

        batch_size=args.batch_size,
        seed=seed,
        cpu=args.cpu,
    )


def expected_case_done(realisation_dir: Path, case_name: str) -> bool:
    meta = realisation_dir / f"case_{case_name}" / "case_reconstruction_metadata.json"
    high = realisation_dir / f"case_{case_name}" / "reconstructed_high_256.npy"
    return meta.exists() and high.exists()


# ============================================================
# One realisation
# ============================================================

def run_one_realisation(
    case_name: str,
    realisation_index: int,
    args: argparse.Namespace,
    step32_config: Dict[str, Any],
    grouped_models: Dict[Any, Any],
    device: torch.device,
) -> Dict[str, Any]:
    realisation_name = f"R{realisation_index:03d}"
    realisation_dir = STEP37_OUTPUT_DIR / f"case_{case_name}" / realisation_name

    seed = int(args.seed + realisation_index * 1000 + CASES.index(case_name) * 100000)

    if expected_case_done(realisation_dir, case_name) and not args.recompute_existing:
        case_meta_path = realisation_dir / f"case_{case_name}" / "case_reconstruction_metadata.json"
        case_meta = load_json(case_meta_path)
        return {
            "case": case_name,
            "realisation": realisation_name,
            "realisation_index": int(realisation_index),
            "seed": int(seed),
            "status": "skipped_existing",
            "output_dir": str(realisation_dir),
            "case_metadata_json": str(case_meta_path),
            "final_high_256_path": case_meta["final_high_256_path"],
            "final_high_256_phase_fraction_l1": case_meta["final_high_256_phase_fraction_l1"],
            "final_high_256_phase_fractions": case_meta["final_high_256_phase_fractions"],
            "elapsed_seconds": 0.0,
            "elapsed_hms": "00:00:00",
        }

    if realisation_dir.exists() and args.recompute_existing:
        shutil.rmtree(realisation_dir)
    realisation_dir.mkdir(parents=True, exist_ok=True)

    step36_args = make_step36_args(args, case_name=case_name, seed=seed)

    old_output_dir = step36.STEP36_OUTPUT_DIR
    step36.STEP36_OUTPUT_DIR = realisation_dir

    start = time.time()

    try:
        case_meta = step36.reconstruct_one_case(
            case_name=case_name,
            step32_case=step32_config["cases"][case_name],
            model_grouped=grouped_models,
            args=step36_args,
            device=device,
        )
    finally:
        step36.STEP36_OUTPUT_DIR = old_output_dir

    elapsed = time.time() - start

    return {
        "case": case_name,
        "realisation": realisation_name,
        "realisation_index": int(realisation_index),
        "seed": int(seed),
        "status": "finished",
        "output_dir": str(realisation_dir),
        "case_metadata_json": case_meta["case_metadata_json"],
        "final_high_256_path": case_meta["final_high_256_path"],
        "final_high_256_phase_fraction_l1": case_meta["final_high_256_phase_fraction_l1"],
        "final_high_256_phase_fractions": case_meta["final_high_256_phase_fractions"],
        "elapsed_seconds": float(elapsed),
        "elapsed_hms": seconds_to_hms(elapsed),
    }


# ============================================================
# Writers
# ============================================================

def write_flat_csv(manifest: Dict[str, Any], path: Path) -> None:
    rows = []

    for case_name, case in manifest["cases"].items():
        for realisation_name, rec in case["realisations"].items():
            rows.append({
                "case": case_name,
                "realisation": realisation_name,
                "realisation_index": rec["realisation_index"],
                "seed": rec["seed"],
                "status": rec["status"],
                "final_high_256_phase_fraction_l1": rec["final_high_256_phase_fraction_l1"],
                "elapsed_hms": rec["elapsed_hms"],
                "output_dir": rec["output_dir"],
                "final_high_256_path": rec["final_high_256_path"],
                "case_metadata_json": rec["case_metadata_json"],
            })

    if not rows:
        return

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary_txt(manifest: Dict[str, Any], path: Path) -> None:
    lines = []

    lines.append("=" * 120)
    lines.append("Step37 v3 Formal Multi-realisation Reconstruction Summary")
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

    lines.append("case | realisation | seed | status | final_high_L1 | elapsed | high_path")

    for case_name, case in manifest["cases"].items():
        for realisation_name, rec in case["realisations"].items():
            lines.append(
                f"{case_name} | "
                f"{realisation_name} | "
                f"{rec['seed']} | "
                f"{rec['status']} | "
                f"{rec['final_high_256_phase_fraction_l1']:.8f} | "
                f"{rec['elapsed_hms']} | "
                f"{rec['final_high_256_path']}"
            )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================
# Build
# ============================================================

def build_step37(args: argparse.Namespace) -> Dict[str, Any]:
    ensure_dir(STEP37_OUTPUT_DIR, clean=args.clean)

    requested_cases = parse_cases(args.cases)

    step32_config = step36.load_json(step36.STEP32_CONFIG_PATH)
    step34_manifest = step36.load_json(step36.STEP34_MANIFEST_PATH)
    grouped_models = step36.collect_model_records_by_case_level(step34_manifest)

    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    manifest = {
        "step": "Step37",
        "name": "formal_multirealisation_hierarchical_reconstruction_v3_structure_preserving",
        "created_at": now_string(),
        "formal_mainline": True,
        "debug_or_postprocess": False,
        "project_root": str(PROJECT_ROOT),
        "results_root": str(RESULTS_ROOT),
        "output_dir": str(STEP37_OUTPUT_DIR),
        "policy": {
            "cases": requested_cases,
            "n_realisations": int(args.n_realisations),
            "device": str(device),
            "uses_step36_v3": True,
            "resume_enabled": True,
            "seed": int(args.seed),
            "low_sweeps": int(args.low_sweeps),
            "middle_sweeps": int(args.middle_sweeps),
            "high_sweeps": int(args.high_sweeps),
            "low_update_fraction": float(args.low_update_fraction),
            "middle_update_fraction": float(args.middle_update_fraction),
            "high_update_fraction": float(args.high_update_fraction),
            "composition_strength": float(args.composition_strength),
            "rare_boost_strength": float(args.rare_boost_strength),
            "count_soft_tolerance_fraction": float(args.count_soft_tolerance_fraction),
            "low_smoothness_strength": float(args.low_smoothness_strength),
            "middle_smoothness_strength": float(args.middle_smoothness_strength),
            "high_smoothness_strength": float(args.high_smoothness_strength),
            "low_interface_penalty_strength": float(args.low_interface_penalty_strength),
            "middle_interface_penalty_strength": float(args.middle_interface_penalty_strength),
            "high_interface_penalty_strength": float(args.high_interface_penalty_strength),
            "correction_smoothness_strength": float(args.correction_smoothness_strength),
            "final_random_count_adjustment": False,
            "per_sweep_structure_aware_count_correction": True,
            "local_smoothness_prior": True,
            "structure_safe_acceptance": True,
        },
        "cases": {
            c: {
                "case": c,
                "realisations": {},
            }
            for c in requested_cases
        },
    }

    if OUTPUT_MANIFEST_JSON.exists() and not args.clean:
        try:
            old = load_json(OUTPUT_MANIFEST_JSON)
            if old.get("step") == "Step37":
                manifest = old
        except Exception:
            pass

    start_all = time.time()

    for case_name in requested_cases:
        manifest["cases"].setdefault(case_name, {"case": case_name, "realisations": {}})

        for realisation_index in range(1, int(args.n_realisations) + 1):
            realisation_name = f"R{realisation_index:03d}"

            print("")
            print("=" * 120)
            print(f"[Step37-v3] case={case_name} realisation={realisation_name}/{args.n_realisations}")
            print("=" * 120)

            rec = run_one_realisation(
                case_name=case_name,
                realisation_index=realisation_index,
                args=args,
                step32_config=step32_config,
                grouped_models=grouped_models,
                device=device,
            )

            manifest["cases"][case_name]["realisations"][realisation_name] = rec

            save_json(manifest, OUTPUT_MANIFEST_JSON)
            write_flat_csv(manifest, OUTPUT_FLAT_CSV)
            write_summary_txt(manifest, OUTPUT_SUMMARY_TXT)

    elapsed = time.time() - start_all

    manifest["finished_at"] = now_string()
    manifest["total_elapsed_seconds"] = float(elapsed)
    manifest["total_elapsed_hms"] = seconds_to_hms(elapsed)

    save_json(manifest, OUTPUT_MANIFEST_JSON)
    write_flat_csv(manifest, OUTPUT_FLAT_CSV)
    write_summary_txt(manifest, OUTPUT_SUMMARY_TXT)

    return manifest


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step37 v3: formal multi-realisation hierarchical reconstruction."
    )

    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--cases", type=str, default="ALL")
    parser.add_argument("--n-realisations", type=int, default=30)

    parser.add_argument("--low-sweeps", type=int, default=6)
    parser.add_argument("--middle-sweeps", type=int, default=4)
    parser.add_argument("--high-sweeps", type=int, default=2)

    parser.add_argument("--low-update-fraction", type=float, default=0.08)
    parser.add_argument("--middle-update-fraction", type=float, default=0.02)
    parser.add_argument("--high-update-fraction", type=float, default=0.001)

    parser.add_argument("--low-max-updates", type=int, default=50000)
    parser.add_argument("--middle-max-updates", type=int, default=50000)
    parser.add_argument("--high-max-updates", type=int, default=20000)

    parser.add_argument("--low-temperature", type=float, default=0.75)
    parser.add_argument("--middle-temperature", type=float, default=0.60)
    parser.add_argument("--high-temperature", type=float, default=0.50)

    parser.add_argument("--composition-strength", type=float, default=2.0)
    parser.add_argument("--rare-boost-strength", type=float, default=1.5)
    parser.add_argument("--count-soft-tolerance-fraction", type=float, default=0.001)

    parser.add_argument("--max-correction-candidates", type=int, default=50000)
    parser.add_argument("--max-correction-changes", type=int, default=50000)

    parser.add_argument("--low-smoothness-strength", type=float, default=1.10)
    parser.add_argument("--middle-smoothness-strength", type=float, default=0.85)
    parser.add_argument("--high-smoothness-strength", type=float, default=0.65)

    parser.add_argument("--low-interface-penalty-strength", type=float, default=0.95)
    parser.add_argument("--middle-interface-penalty-strength", type=float, default=0.80)
    parser.add_argument("--high-interface-penalty-strength", type=float, default=0.65)

    parser.add_argument("--correction-smoothness-strength", type=float, default=1.25)

    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260623)

    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--recompute-existing", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.n_realisations <= 0:
        raise ValueError("--n-realisations must be positive.")

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    print("=" * 120)
    print("Step37 v3: Formal Multi-realisation Hierarchical Reconstruction")
    print("=" * 120)
    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Results root       : {RESULTS_ROOT}")
    print(f"Output dir         : {STEP37_OUTPUT_DIR}")
    print(f"Cases              : {args.cases}")
    print(f"N realisations     : {args.n_realisations}")
    print(f"Clean              : {args.clean}")
    print(f"Seed               : {args.seed}")
    print("=" * 120)

    manifest = build_step37(args)

    print("")
    print("=" * 120)
    print("Step37 v3 finished")
    print("=" * 120)
    print(f"Manifest: {OUTPUT_MANIFEST_JSON}")
    print(f"Summary : {OUTPUT_SUMMARY_TXT}")
    print(f"CSV     : {OUTPUT_FLAT_CSV}")
    print(f"Elapsed : {manifest['total_elapsed_hms']}")
    print("=" * 120)


if __name__ == "__main__":
    main()
