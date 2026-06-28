# -*- coding: utf-8 -*-
"""
Step36 v3: Formal Hierarchical Gibbs Reconstruction with Structure Preservation

Project:
    D:\microstructure-reconstruction

This replaces Step36 v2.

Why v3:
    Step36 v2 fixed phase-fraction drift with composition-aware Gibbs and
    CPDF-aware correction, but Step38_39 showed that reconstructed morphology
    was still too fragmented:
        - high interface error
        - large largest-component-ratio error
        - imperfect percolation match

Main changes from v2:
    1. Keep composition-aware Gibbs:
        P_final = P_SENN * W_count * W_rare

    2. Add local smoothness prior:
        P_final *= exp(lambda * local_same_phase_neighbour_fraction)

    3. Add structure-safe acceptance:
        reject many proposed updates that increase local interface energy.

    4. Add structure-aware CPDF correction:
        count correction prefers donor voxels that are locally isolated
        and whose conversion is supported by CPDF and local neighbourhood.

    5. Preserve all previous logs:
        before_correction_l1
        after_correction_l1
        correction_changed_fraction_volume
        accepted_changed_fraction_volume

Input:
    Step32 config:
        D:\microstructure-reconstruction\results\results_1
        \step32_multilevel_pyramid_template
        \multilevel_template_config.json

    Step34 manifest:
        D:\microstructure-reconstruction\results\results_1
        \step34_formal_multilevel_senn_models
        \step34_training_manifest.json

Output:
    D:\microstructure-reconstruction\results\results_1
    \step36_formal_hierarchical_gibbs_reconstruction

Recommended first run:
    python step36_formal_hierarchical_gibbs_reconstruction.py --clean --cases WF1
"""

import argparse
import csv
import json
import math
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(r"D:\microstructure-reconstruction")
SRC_ROOT = PROJECT_ROOT / "src"
RESULTS_ROOT = PROJECT_ROOT / "results" / "results_1"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from step34_formal_multilevel_senn_train import SENNMLP  # noqa: E402


STEP32_CONFIG_PATH = (
    RESULTS_ROOT
    / "step32_multilevel_pyramid_template"
    / "multilevel_template_config.json"
)

STEP34_MANIFEST_PATH = (
    RESULTS_ROOT
    / "step34_formal_multilevel_senn_models"
    / "step34_training_manifest.json"
)

STEP36_OUTPUT_DIR = RESULTS_ROOT / "step36_formal_hierarchical_gibbs_reconstruction"

OUTPUT_MANIFEST_JSON = STEP36_OUTPUT_DIR / "step36_reconstruction_manifest.json"
OUTPUT_SUMMARY_TXT = STEP36_OUTPUT_DIR / "step36_reconstruction_summary.txt"
OUTPUT_FLAT_CSV = STEP36_OUTPUT_DIR / "step36_reconstruction_flat.csv"

CASES = ["WF1", "OI", "WF2", "GI"]
LEVELS = ["low_64", "middle_128", "high_256"]

EXPECTED_MODEL_COUNT = 126


def ensure_clean_dir(path: Path, clean: bool) -> None:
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


def now_string() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def seconds_to_hms(seconds: float) -> str:
    seconds = int(round(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def phase_counts(volume: np.ndarray, n_phases: int) -> np.ndarray:
    return np.bincount(volume.reshape(-1), minlength=n_phases).astype(np.int64)


def phase_fractions(volume: np.ndarray, n_phases: int) -> Dict[str, float]:
    counts = phase_counts(volume, n_phases).astype(np.float64)
    total = float(volume.size)
    return {str(i): float(counts[i] / total) for i in range(n_phases)}


def l1_fraction_error_from_counts(current_counts: np.ndarray, target_counts: np.ndarray) -> float:
    current = current_counts.astype(np.float64) / max(float(np.sum(current_counts)), 1.0)
    target = target_counts.astype(np.float64) / max(float(np.sum(target_counts)), 1.0)
    return float(np.sum(np.abs(current - target)))


def l1_fraction_error(volume: np.ndarray, target_counts: np.ndarray, n_phases: int) -> float:
    return l1_fraction_error_from_counts(phase_counts(volume, n_phases), target_counts)


def get_level_shape(level_config: Dict[str, Any]) -> Tuple[int, int, int]:
    if "shape_zyx" in level_config:
        return tuple(int(x) for x in level_config["shape_zyx"])
    if "shape" in level_config:
        return tuple(int(x) for x in level_config["shape"])
    volume = np.load(level_config["volume_labels_path"])
    return tuple(int(x) for x in volume.shape)


def get_target_counts_from_step32_level(level_config: Dict[str, Any], n_phases: int) -> np.ndarray:
    if "phase_counts" in level_config:
        out = np.zeros((n_phases,), dtype=np.int64)
        for p in range(n_phases):
            out[p] = int(level_config["phase_counts"][str(p)])
        return out
    volume = np.load(level_config["volume_labels_path"]).astype(np.uint8)
    return phase_counts(volume, n_phases)


def upsample_nearest(volume: np.ndarray, factor: int = 2) -> np.ndarray:
    return np.repeat(
        np.repeat(
            np.repeat(volume, factor, axis=0),
            factor,
            axis=1,
        ),
        factor,
        axis=2,
    ).astype(np.uint8)


def initialize_random_volume_from_counts(
    shape: Tuple[int, int, int],
    target_counts: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    total = int(np.prod(shape))
    if int(np.sum(target_counts)) != total:
        raise ValueError(
            f"target_counts sum {np.sum(target_counts)} does not match volume size {total}"
        )

    labels = []
    for phase, count in enumerate(target_counts):
        labels.append(np.full((int(count),), int(phase), dtype=np.uint8))

    flat = np.concatenate(labels, axis=0)
    rng.shuffle(flat)
    return flat.reshape(shape).astype(np.uint8)


def coarse_to_target_counts_by_random_relabel(
    volume: np.ndarray,
    target_counts: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Used only for constructing middle/high initial volumes after upsampling.
    This is not used after Gibbs sweeps.
    """
    out = volume.copy().astype(np.uint8)
    flat = out.reshape(-1)
    n_phases = len(target_counts)

    current = np.bincount(flat, minlength=n_phases).astype(np.int64)
    target = target_counts.astype(np.int64)

    for _ in range(10000):
        diff = target - current
        if np.all(diff == 0):
            break

        deficits = [p for p in range(n_phases) if diff[p] > 0]
        surplus = [p for p in range(n_phases) if diff[p] < 0]

        if not deficits or not surplus:
            break

        p_def = max(deficits, key=lambda p: diff[p])
        p_sur = min(surplus, key=lambda p: diff[p])

        need = int(min(diff[p_def], -diff[p_sur]))
        donor_idx = np.flatnonzero(flat == p_sur)

        if donor_idx.size == 0:
            break

        take = min(need, donor_idx.size)
        chosen = rng.choice(donor_idx, size=take, replace=False)

        flat[chosen] = p_def
        current[p_sur] -= take
        current[p_def] += take

    return out.astype(np.uint8)


def select_update_coords(
    shape: Tuple[int, int, int],
    update_fraction: float,
    max_updates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    total = int(np.prod(shape))
    n_update = int(round(total * float(update_fraction)))

    if max_updates > 0:
        n_update = min(n_update, int(max_updates))

    n_update = max(1, min(total, n_update))
    selected = rng.choice(np.arange(total), size=n_update, replace=False)

    z_size, y_size, x_size = shape
    z = selected // (y_size * x_size)
    rem = selected % (y_size * x_size)
    y = rem // x_size
    x = rem % x_size

    return np.stack([z, y, x], axis=1).astype(np.uint16)


def flat_indices_to_coords(flat_indices: np.ndarray, shape: Tuple[int, int, int]) -> np.ndarray:
    z_size, y_size, x_size = shape
    z = flat_indices // (y_size * x_size)
    rem = flat_indices % (y_size * x_size)
    y = rem // x_size
    x = rem % x_size
    return np.stack([z, y, x], axis=1).astype(np.uint16)


def iterate_batches(coords: np.ndarray, batch_size: int) -> Iterator[np.ndarray]:
    for start in range(0, coords.shape[0], int(batch_size)):
        yield coords[start:start + int(batch_size)]


class DynamicMultilevelFeatureExtractor:
    """
    Extract Step34-compatible features from dynamic reconstruction volume.
    """

    def __init__(
        self,
        metadata: Dict[str, Any],
        current_volume: np.ndarray,
        condition_volume: Optional[np.ndarray],
    ):
        self.metadata = metadata
        self.n_phases = int(metadata["n_phases"])
        self.template_phase = int(metadata["template_phase"])
        self.plane = str(metadata["plane"])
        self.current_radius = int(metadata["current_radius"])
        self.condition_radius = (
            int(metadata["condition_radius"])
            if metadata.get("condition_radius", None) is not None
            else None
        )
        self.expected_input_dim = int(metadata["expected_input_dim"])
        self.current_volume = current_volume.astype(np.uint8, copy=False)
        self.condition_volume = (
            condition_volume.astype(np.uint8, copy=False)
            if condition_volume is not None
            else None
        )
        self.current_binary_padded = self._make_padded_binary(
            self.current_volume,
            self.template_phase,
            self.current_radius,
        )
        if self.condition_volume is not None:
            if self.condition_radius is None:
                raise RuntimeError("condition_radius is required when condition_volume is provided.")
            self.condition_binary_padded = self._make_padded_binary(
                self.condition_volume,
                self.template_phase,
                self.condition_radius,
            )
        else:
            self.condition_binary_padded = None

    @staticmethod
    def _make_padded_binary(volume: np.ndarray, phase: int, radius: int) -> np.ndarray:
        binary = (volume == int(phase)).astype(np.float32)
        r = int(radius)
        if r <= 0:
            return binary
        return np.pad(binary, pad_width=((r, r), (r, r), (r, r)), mode="edge")

    def extract_batch(self, coords_current: np.ndarray) -> np.ndarray:
        pieces = []

        current_features = self._extract_plane_binary_features(
            padded_binary=self.current_binary_padded,
            coords=coords_current,
            radius=self.current_radius,
            plane=self.plane,
        )
        pieces.append(current_features)

        if self.condition_volume is not None:
            coords_condition = (coords_current // 2).astype(np.uint16)
            center_onehot = self._extract_condition_center_onehot(coords_condition)
            condition_features = self._extract_plane_binary_features(
                padded_binary=self.condition_binary_padded,
                coords=coords_condition,
                radius=int(self.condition_radius),
                plane=self.plane,
            )
            pieces.append(center_onehot)
            pieces.append(condition_features)

        x = np.concatenate(pieces, axis=1).astype(np.float32)

        if x.shape[1] != self.expected_input_dim:
            raise RuntimeError(
                f"Feature dim mismatch for {self.metadata['dataset_key']}: "
                f"expected {self.expected_input_dim}, got {x.shape[1]}"
            )

        return x

    def _extract_condition_center_onehot(self, coords_condition: np.ndarray) -> np.ndarray:
        labels = self.condition_volume[
            coords_condition[:, 0],
            coords_condition[:, 1],
            coords_condition[:, 2],
        ].astype(np.int64)

        out = np.zeros((labels.shape[0], self.n_phases), dtype=np.float32)
        out[np.arange(labels.shape[0]), labels] = 1.0
        return out

    @staticmethod
    def _extract_plane_binary_features(
        padded_binary: np.ndarray,
        coords: np.ndarray,
        radius: int,
        plane: str,
    ) -> np.ndarray:
        r = int(radius)
        side = int(2 * r + 1)
        full_dim = int(side * side)
        out_dim = int(full_dim - 1)
        n = int(coords.shape[0])

        if r <= 0:
            return np.zeros((n, 0), dtype=np.float32)

        out = np.empty((n, out_dim), dtype=np.float32)
        center_index = full_dim // 2

        for i in range(n):
            z, y, x = [int(v) for v in coords[i]]
            zp = z + r
            yp = y + r
            xp = x + r

            if plane == "xy":
                patch = padded_binary[zp, yp - r: yp + r + 1, xp - r: xp + r + 1]
            elif plane == "yz":
                patch = padded_binary[zp - r: zp + r + 1, yp - r: yp + r + 1, xp]
            elif plane == "zx":
                patch = padded_binary[zp - r: zp + r + 1, yp, xp - r: xp + r + 1]
            else:
                raise ValueError(f"Unsupported plane: {plane}")

            flat = patch.reshape(-1)

            if flat.shape[0] != full_dim:
                raise RuntimeError(
                    f"Patch size mismatch. plane={plane}, r={r}, "
                    f"expected={full_dim}, got={flat.shape[0]}"
                )

            out[i, :] = np.concatenate([flat[:center_index], flat[center_index + 1:]])

        return out


def load_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    return ckpt


def build_model_from_checkpoint(ckpt: Dict[str, Any], device: torch.device) -> SENNMLP:
    model = SENNMLP(
        input_dim=int(ckpt["input_dim"]),
        n_classes=int(ckpt["n_classes"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        dropout=float(ckpt.get("dropout", 0.1)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


class LevelModelEnsemble:
    """
    Loaded models for one case-level.
    """

    def __init__(self, model_records: List[Dict[str, Any]], device: torch.device):
        self.device = device
        self.items: List[Dict[str, Any]] = []

        for rec in sorted(model_records, key=lambda r: (str(r["plane"]), int(r["template_phase"]))):
            ckpt = load_checkpoint(Path(rec["model_path"]), device=device)
            metadata = ckpt["metadata"]
            model = build_model_from_checkpoint(ckpt, device=device)

            self.items.append({
                "record": rec,
                "metadata": metadata,
                "model": model,
            })

        self.n_phases = int(self.items[0]["metadata"]["n_phases"])

    @torch.no_grad()
    def integrated_probs(
        self,
        current_volume: np.ndarray,
        condition_volume: Optional[np.ndarray],
        coords: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        prob_sum = np.zeros((coords.shape[0], self.n_phases), dtype=np.float32)

        for item in self.items:
            metadata = item["metadata"]
            model = item["model"]

            extractor = DynamicMultilevelFeatureExtractor(
                metadata=metadata,
                current_volume=current_volume,
                condition_volume=condition_volume,
            )

            chunks = []
            for batch_coords in iterate_batches(coords, batch_size):
                x_np = extractor.extract_batch(batch_coords)
                x = torch.from_numpy(x_np).to(self.device)
                logits = model(x)
                probs = F.softmax(logits, dim=1).detach().cpu().numpy().astype(np.float32)
                chunks.append(probs)

            probs_all = np.concatenate(chunks, axis=0)
            if probs_all.shape != prob_sum.shape:
                raise RuntimeError(f"Integrated prob shape mismatch: {probs_all.shape} vs {prob_sum.shape}")
            prob_sum += probs_all

        out = prob_sum / float(len(self.items))
        out = out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)
        return out.astype(np.float32)


def collect_model_records_by_case_level(step34_manifest: Dict[str, Any]) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    models = step34_manifest.get("models", {})
    if len(models) != EXPECTED_MODEL_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_MODEL_COUNT} models, got {len(models)}")
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for _, rec in models.items():
        case = str(rec["case"])
        level = str(rec["level"])
        grouped.setdefault((case, level), []).append(rec)
    return grouped


def composition_weights(
    current_counts: np.ndarray,
    target_counts: np.ndarray,
    strength: float,
    rare_boost_strength: float,
) -> np.ndarray:
    cur = current_counts.astype(np.float64)
    tgt = target_counts.astype(np.float64)

    ratio = (tgt + 1.0) / (cur + 1.0)
    weights = np.power(ratio, float(strength))

    target_frac = tgt / max(float(np.sum(tgt)), 1.0)
    rare_factor = np.ones_like(weights)

    for p in range(len(weights)):
        if target_frac[p] < 0.03:
            rare_factor[p] = 1.0 + float(rare_boost_strength) * (0.03 - target_frac[p]) / 0.03

    weights = weights * rare_factor
    weights = np.clip(weights, 0.05, 20.0)
    return weights.astype(np.float64)


def apply_composition_control(
    probs: np.ndarray,
    current_counts: np.ndarray,
    target_counts: np.ndarray,
    strength: float,
    rare_boost_strength: float,
) -> np.ndarray:
    w = composition_weights(current_counts, target_counts, strength, rare_boost_strength)
    out = probs.astype(np.float64) * w.reshape(1, -1)
    out = out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)
    return out.astype(np.float32)


def get_neighbor_labels_6(volume: np.ndarray, z: int, y: int, x: int) -> np.ndarray:
    z_size, y_size, x_size = volume.shape
    labels = []
    if z > 0:
        labels.append(volume[z - 1, y, x])
    if z < z_size - 1:
        labels.append(volume[z + 1, y, x])
    if y > 0:
        labels.append(volume[z, y - 1, x])
    if y < y_size - 1:
        labels.append(volume[z, y + 1, x])
    if x > 0:
        labels.append(volume[z, y, x - 1])
    if x < x_size - 1:
        labels.append(volume[z, y, x + 1])
    return np.asarray(labels, dtype=np.uint8)


def local_same_neighbor_count(
    volume: np.ndarray,
    coords: np.ndarray,
    n_phases: int,
) -> np.ndarray:
    out = np.zeros((coords.shape[0], n_phases), dtype=np.float32)
    for i in range(coords.shape[0]):
        z, y, x = [int(v) for v in coords[i]]
        neigh = get_neighbor_labels_6(volume, z, y, x)
        if neigh.size == 0:
            continue
        counts = np.bincount(neigh, minlength=n_phases).astype(np.float32)
        out[i, :] = counts[:n_phases]
    return out


def apply_local_smoothness_prior(
    probs: np.ndarray,
    volume: np.ndarray,
    coords: np.ndarray,
    n_phases: int,
    smoothness_strength: float,
) -> np.ndarray:
    """
    P_new(phase) = P_senn(phase) * exp(lambda * local_same_phase_fraction)
    """
    if smoothness_strength <= 0:
        return probs
    neighbour_counts = local_same_neighbor_count(volume, coords, n_phases)
    neighbour_fraction = neighbour_counts / 6.0
    weights = np.exp(float(smoothness_strength) * neighbour_fraction)
    weights = np.clip(weights, 0.25, 10.0)
    out = probs.astype(np.float64) * weights.astype(np.float64)
    out = out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)
    return out.astype(np.float32)


def local_interface_energy_for_labels(
    volume: np.ndarray,
    coords: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    energy = np.zeros((coords.shape[0],), dtype=np.float32)
    for i in range(coords.shape[0]):
        z, y, x = [int(v) for v in coords[i]]
        cand = int(labels[i])
        neigh = get_neighbor_labels_6(volume, z, y, x)
        if neigh.size == 0:
            energy[i] = 0.0
        else:
            energy[i] = float(np.sum(neigh != cand))
    return energy


def sample_labels_from_probs(
    probs: np.ndarray,
    temperature: float,
    rng: np.random.Generator,
) -> np.ndarray:
    p = probs.astype(np.float64)
    temp = max(float(temperature), 1e-6)
    if abs(temp - 1.0) > 1e-8:
        p = np.power(np.maximum(p, 1e-12), 1.0 / temp)
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    cumulative = np.cumsum(p, axis=1)
    r = rng.random((p.shape[0], 1))
    sampled = np.sum(r > cumulative, axis=1).astype(np.uint8)
    return sampled


def structure_safe_accept_updates(
    volume: np.ndarray,
    coords: np.ndarray,
    old_labels: np.ndarray,
    proposed_labels: np.ndarray,
    current_counts: np.ndarray,
    target_counts: np.ndarray,
    soft_tolerance: int,
    interface_penalty_strength: float,
    rng: np.random.Generator,
) -> np.ndarray:
    accepted = old_labels.copy().astype(np.uint8)
    counts = current_counts.astype(np.int64).copy()
    target = target_counts.astype(np.int64)

    old_energy = local_interface_energy_for_labels(volume, coords, old_labels)
    new_energy = local_interface_energy_for_labels(volume, coords, proposed_labels)

    order = np.arange(old_labels.shape[0])
    rng.shuffle(order)

    for idx in order:
        old = int(old_labels[idx])
        new = int(proposed_labels[idx])
        if old == new:
            continue

        old_surplus = counts[old] > target[old]
        new_deficit = counts[new] < target[new]
        new_not_too_surplus = counts[new] < target[new] + soft_tolerance
        delta_energy = float(new_energy[idx] - old_energy[idx])

        helps_composition = old_surplus and new_deficit
        acceptable_composition = new_deficit or new_not_too_surplus
        smoother_or_equal = delta_energy <= 0.0

        accept = False
        if helps_composition and delta_energy <= 2.0:
            accept = True
        elif acceptable_composition and smoother_or_equal:
            accept = True
        elif acceptable_composition:
            p_accept = math.exp(-float(interface_penalty_strength) * max(delta_energy, 0.0))
            accept = bool(rng.random() < p_accept)
        else:
            accept = bool(rng.random() < 0.005)

        if accept:
            accepted[idx] = new
            counts[old] -= 1
            counts[new] += 1

    return accepted.astype(np.uint8)


def structure_aware_count_correction(
    volume: np.ndarray,
    condition_volume: Optional[np.ndarray],
    target_counts: np.ndarray,
    ensemble: LevelModelEnsemble,
    batch_size: int,
    rng: np.random.Generator,
    max_candidates_per_pair: int,
    max_changes: int,
    correction_smoothness_strength: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    out = volume.copy().astype(np.uint8)
    n_phases = int(len(target_counts))
    shape = out.shape
    changed_total = 0
    pair_logs = []

    for _round in range(50):
        counts = phase_counts(out, n_phases)
        diff = target_counts.astype(np.int64) - counts.astype(np.int64)
        if np.all(diff == 0):
            break

        deficits = [p for p in range(n_phases) if diff[p] > 0]
        surplus = [p for p in range(n_phases) if diff[p] < 0]
        if not deficits or not surplus:
            break

        p_def = max(deficits, key=lambda p: diff[p])
        p_sur = min(surplus, key=lambda p: diff[p])

        need = int(diff[p_def])
        available_surplus = int(-diff[p_sur])
        n_change = min(need, available_surplus)

        if max_changes > 0:
            n_change = min(n_change, int(max_changes) - changed_total)
        if n_change <= 0:
            break

        flat = out.reshape(-1)
        donor_flat = np.flatnonzero(flat == p_sur)
        if donor_flat.size == 0:
            break

        candidate_count = min(int(max_candidates_per_pair), int(donor_flat.size))
        candidate_flat = rng.choice(donor_flat, size=candidate_count, replace=False)
        candidate_coords = flat_indices_to_coords(candidate_flat, shape)

        probs = ensemble.integrated_probs(
            current_volume=out,
            condition_volume=condition_volume,
            coords=candidate_coords,
            batch_size=batch_size,
        )

        neighbour_counts = local_same_neighbor_count(out, candidate_coords, n_phases)
        local_def_support = neighbour_counts[:, p_def] / 6.0
        local_sur_support = neighbour_counts[:, p_sur] / 6.0

        cpdf_score = probs[:, p_def] - probs[:, p_sur]
        structure_score = float(correction_smoothness_strength) * (local_def_support - local_sur_support)
        scores = cpdf_score + structure_score

        order = np.argsort(scores)[::-1]
        take = min(n_change, candidate_count)
        chosen_local = order[:take]
        chosen_flat = candidate_flat[chosen_local]

        flat[chosen_flat] = p_def
        changed_total += int(take)

        pair_logs.append({
            "round": int(_round + 1),
            "surplus_phase": int(p_sur),
            "deficit_phase": int(p_def),
            "requested_changes": int(n_change),
            "candidate_count": int(candidate_count),
            "applied_changes": int(take),
            "mean_cpdf_score_selected": float(np.mean(cpdf_score[chosen_local])) if take > 0 else 0.0,
            "mean_structure_score_selected": float(np.mean(structure_score[chosen_local])) if take > 0 else 0.0,
            "mean_total_score_selected": float(np.mean(scores[chosen_local])) if take > 0 else 0.0,
        })

        if max_changes > 0 and changed_total >= int(max_changes):
            break

    final_counts = phase_counts(out, n_phases)
    final_l1 = l1_fraction_error_from_counts(final_counts, target_counts)

    log = {
        "correction_changed_voxels": int(changed_total),
        "correction_changed_fraction_volume": float(changed_total / out.size),
        "after_correction_counts": {str(i): int(final_counts[i]) for i in range(n_phases)},
        "after_correction_phase_fraction_l1": float(final_l1),
        "pair_logs": pair_logs,
    }
    return out.astype(np.uint8), log


def gibbs_reconstruct_level_v3(
    case_name: str,
    level_name: str,
    initial_volume: np.ndarray,
    condition_volume: Optional[np.ndarray],
    target_counts: np.ndarray,
    model_records: List[Dict[str, Any]],
    sweeps: int,
    update_fraction: float,
    max_updates_per_sweep: int,
    batch_size: int,
    temperature: float,
    composition_strength: float,
    rare_boost_strength: float,
    count_soft_tolerance_fraction: float,
    max_correction_candidates: int,
    max_correction_changes: int,
    smoothness_strength: float,
    interface_penalty_strength: float,
    correction_smoothness_strength: float,
    seed: int,
    device: torch.device,
    output_dir: Path,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    rng = np.random.default_rng(int(seed))
    volume = initial_volume.copy().astype(np.uint8)
    n_phases = int(len(target_counts))
    ensemble = LevelModelEnsemble(model_records, device=device)

    level_dir = output_dir / f"case_{case_name}" / f"level_{level_name}"
    level_dir.mkdir(parents=True, exist_ok=True)

    soft_tolerance = max(1, int(round(volume.size * float(count_soft_tolerance_fraction))))
    log_rows = []
    start_time = time.time()

    for sweep in range(1, int(sweeps) + 1):
        sweep_start = time.time()
        coords = select_update_coords(volume.shape, update_fraction, max_updates_per_sweep, rng)

        old_values = volume[coords[:, 0], coords[:, 1], coords[:, 2]].copy()
        proposed_values_all = np.empty_like(old_values)
        accepted_values_all = np.empty_like(old_values)

        offset = 0
        for batch_coords in iterate_batches(coords, batch_size=batch_size):
            current_counts = phase_counts(volume, n_phases)

            probs = ensemble.integrated_probs(
                current_volume=volume,
                condition_volume=condition_volume,
                coords=batch_coords,
                batch_size=batch_size,
            )

            probs = apply_composition_control(
                probs=probs,
                current_counts=current_counts,
                target_counts=target_counts,
                strength=composition_strength,
                rare_boost_strength=rare_boost_strength,
            )

            probs = apply_local_smoothness_prior(
                probs=probs,
                volume=volume,
                coords=batch_coords,
                n_phases=n_phases,
                smoothness_strength=smoothness_strength,
            )

            proposed = sample_labels_from_probs(probs, temperature, rng)
            old_batch = volume[batch_coords[:, 0], batch_coords[:, 1], batch_coords[:, 2]].copy()

            accepted = structure_safe_accept_updates(
                volume=volume,
                coords=batch_coords,
                old_labels=old_batch,
                proposed_labels=proposed,
                current_counts=current_counts,
                target_counts=target_counts,
                soft_tolerance=soft_tolerance,
                interface_penalty_strength=interface_penalty_strength,
                rng=rng,
            )

            n_batch = int(accepted.shape[0])
            proposed_values_all[offset:offset + n_batch] = proposed
            accepted_values_all[offset:offset + n_batch] = accepted

            volume[batch_coords[:, 0], batch_coords[:, 1], batch_coords[:, 2]] = accepted
            offset += n_batch

        before_counts = phase_counts(volume, n_phases)
        before_l1 = l1_fraction_error_from_counts(before_counts, target_counts)

        volume, correction_log = structure_aware_count_correction(
            volume=volume,
            condition_volume=condition_volume,
            target_counts=target_counts,
            ensemble=ensemble,
            batch_size=batch_size,
            rng=rng,
            max_candidates_per_pair=max_correction_candidates,
            max_changes=max_correction_changes,
            correction_smoothness_strength=correction_smoothness_strength,
        )

        after_counts = phase_counts(volume, n_phases)
        after_l1 = l1_fraction_error_from_counts(after_counts, target_counts)

        proposed_changed = int(np.sum(old_values != proposed_values_all))
        accepted_changed = int(np.sum(old_values != accepted_values_all))

        row = {
            "sweep": int(sweep),
            "updates": int(coords.shape[0]),
            "proposed_changed_updates": int(proposed_changed),
            "accepted_changed_updates": int(accepted_changed),
            "accepted_changed_fraction_updates": float(accepted_changed / max(coords.shape[0], 1)),
            "accepted_changed_fraction_volume": float(accepted_changed / volume.size),
            "before_correction_counts": {str(i): int(before_counts[i]) for i in range(n_phases)},
            "before_correction_phase_fraction_l1": float(before_l1),
            "after_correction_counts": {str(i): int(after_counts[i]) for i in range(n_phases)},
            "after_correction_phase_fraction_l1": float(after_l1),
            "correction_changed_voxels": int(correction_log["correction_changed_voxels"]),
            "correction_changed_fraction_volume": float(correction_log["correction_changed_fraction_volume"]),
            "elapsed_seconds": float(time.time() - sweep_start),
        }
        log_rows.append(row)

        print(
            f"[Step36-v3] {case_name} {level_name} sweep {sweep}/{sweeps} | "
            f"updates={coords.shape[0]} "
            f"accepted={accepted_changed / max(coords.shape[0], 1):.4f} "
            f"before_L1={before_l1:.6f} after_L1={after_l1:.6f} "
            f"corr={correction_log['correction_changed_voxels']} "
            f"time={seconds_to_hms(row['elapsed_seconds'])}"
        )

    final_counts = phase_counts(volume, n_phases)
    final_l1 = l1_fraction_error_from_counts(final_counts, target_counts)

    volume_path = level_dir / "reconstructed_volume.npy"
    log_csv_path = level_dir / "gibbs_log.csv"
    metadata_path = level_dir / "reconstruction_metadata.json"

    np.save(volume_path, volume.astype(np.uint8))
    write_gibbs_log(log_rows, log_csv_path)

    elapsed = time.time() - start_time
    metadata = {
        "case": case_name,
        "level": level_name,
        "shape": list(volume.shape),
        "n_phases": int(n_phases),
        "sweeps": int(sweeps),
        "update_fraction": float(update_fraction),
        "max_updates_per_sweep": int(max_updates_per_sweep),
        "batch_size": int(batch_size),
        "temperature": float(temperature),
        "composition_strength": float(composition_strength),
        "rare_boost_strength": float(rare_boost_strength),
        "count_soft_tolerance_fraction": float(count_soft_tolerance_fraction),
        "soft_tolerance_voxels": int(soft_tolerance),
        "smoothness_strength": float(smoothness_strength),
        "interface_penalty_strength": float(interface_penalty_strength),
        "correction_smoothness_strength": float(correction_smoothness_strength),
        "target_counts": {str(i): int(target_counts[i]) for i in range(n_phases)},
        "final_counts": {str(i): int(final_counts[i]) for i in range(n_phases)},
        "final_phase_fractions": phase_fractions(volume, n_phases),
        "final_phase_fraction_l1": float(final_l1),
        "model_count": int(len(model_records)),
        "conditioned_on_lower_level": condition_volume is not None,
        "volume_path": str(volume_path),
        "gibbs_log_csv": str(log_csv_path),
        "metadata_json": str(metadata_path),
        "elapsed_seconds": float(elapsed),
        "elapsed_hms": seconds_to_hms(elapsed),
        "sweep_log": log_rows,
    }
    save_json(metadata, metadata_path)
    return volume, metadata


def write_gibbs_log(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fieldnames = [
        "sweep",
        "updates",
        "proposed_changed_updates",
        "accepted_changed_updates",
        "accepted_changed_fraction_updates",
        "accepted_changed_fraction_volume",
        "before_correction_counts",
        "before_correction_phase_fraction_l1",
        "after_correction_counts",
        "after_correction_phase_fraction_l1",
        "correction_changed_voxels",
        "correction_changed_fraction_volume",
        "elapsed_seconds",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            r = dict(row)
            r["before_correction_counts"] = json.dumps(r["before_correction_counts"], ensure_ascii=False)
            r["after_correction_counts"] = json.dumps(r["after_correction_counts"], ensure_ascii=False)
            writer.writerow(r)


def reconstruct_one_case(
    case_name: str,
    step32_case: Dict[str, Any],
    model_grouped: Dict[Tuple[str, str], List[Dict[str, Any]]],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    print("")
    print("=" * 120)
    print(f"[Step36-v3] Reconstructing case: {case_name}")
    print("=" * 120)

    rng = np.random.default_rng(int(args.seed) + 100003 * CASES.index(case_name))
    case_dir = STEP36_OUTPUT_DIR / f"case_{case_name}"
    case_dir.mkdir(parents=True, exist_ok=True)

    n_phases = int(step32_case["n_phases"])
    target_counts_by_level = {}
    shapes_by_level = {}

    for level_name in LEVELS:
        level_config = step32_case["levels"][level_name]
        target_counts_by_level[level_name] = get_target_counts_from_step32_level(level_config, n_phases)
        shapes_by_level[level_name] = get_level_shape(level_config)

    low_initial = initialize_random_volume_from_counts(
        shape=shapes_by_level["low_64"],
        target_counts=target_counts_by_level["low_64"],
        rng=rng,
    )

    low_volume, low_meta = gibbs_reconstruct_level_v3(
        case_name=case_name,
        level_name="low_64",
        initial_volume=low_initial,
        condition_volume=None,
        target_counts=target_counts_by_level["low_64"],
        model_records=model_grouped[(case_name, "low_64")],
        sweeps=int(args.low_sweeps),
        update_fraction=float(args.low_update_fraction),
        max_updates_per_sweep=int(args.low_max_updates),
        batch_size=int(args.batch_size),
        temperature=float(args.low_temperature),
        composition_strength=float(args.composition_strength),
        rare_boost_strength=float(args.rare_boost_strength),
        count_soft_tolerance_fraction=float(args.count_soft_tolerance_fraction),
        max_correction_candidates=int(args.max_correction_candidates),
        max_correction_changes=int(args.max_correction_changes),
        smoothness_strength=float(args.low_smoothness_strength),
        interface_penalty_strength=float(args.low_interface_penalty_strength),
        correction_smoothness_strength=float(args.correction_smoothness_strength),
        seed=int(args.seed) + 11 + CASES.index(case_name) * 1000,
        device=device,
        output_dir=STEP36_OUTPUT_DIR,
    )

    middle_initial = upsample_nearest(low_volume, factor=2)
    if middle_initial.shape != shapes_by_level["middle_128"]:
        raise RuntimeError(
            f"{case_name} middle initial shape mismatch. "
            f"Expected {shapes_by_level['middle_128']}, got {middle_initial.shape}"
        )
    middle_initial = coarse_to_target_counts_by_random_relabel(
        middle_initial, target_counts_by_level["middle_128"], rng=rng
    )

    middle_volume, middle_meta = gibbs_reconstruct_level_v3(
        case_name=case_name,
        level_name="middle_128",
        initial_volume=middle_initial,
        condition_volume=low_volume,
        target_counts=target_counts_by_level["middle_128"],
        model_records=model_grouped[(case_name, "middle_128")],
        sweeps=int(args.middle_sweeps),
        update_fraction=float(args.middle_update_fraction),
        max_updates_per_sweep=int(args.middle_max_updates),
        batch_size=int(args.batch_size),
        temperature=float(args.middle_temperature),
        composition_strength=float(args.composition_strength),
        rare_boost_strength=float(args.rare_boost_strength),
        count_soft_tolerance_fraction=float(args.count_soft_tolerance_fraction),
        max_correction_candidates=int(args.max_correction_candidates),
        max_correction_changes=int(args.max_correction_changes),
        smoothness_strength=float(args.middle_smoothness_strength),
        interface_penalty_strength=float(args.middle_interface_penalty_strength),
        correction_smoothness_strength=float(args.correction_smoothness_strength),
        seed=int(args.seed) + 22 + CASES.index(case_name) * 1000,
        device=device,
        output_dir=STEP36_OUTPUT_DIR,
    )

    high_initial = upsample_nearest(middle_volume, factor=2)
    if high_initial.shape != shapes_by_level["high_256"]:
        raise RuntimeError(
            f"{case_name} high initial shape mismatch. "
            f"Expected {shapes_by_level['high_256']}, got {high_initial.shape}"
        )
    high_initial = coarse_to_target_counts_by_random_relabel(
        high_initial, target_counts_by_level["high_256"], rng=rng
    )

    high_volume, high_meta = gibbs_reconstruct_level_v3(
        case_name=case_name,
        level_name="high_256",
        initial_volume=high_initial,
        condition_volume=middle_volume,
        target_counts=target_counts_by_level["high_256"],
        model_records=model_grouped[(case_name, "high_256")],
        sweeps=int(args.high_sweeps),
        update_fraction=float(args.high_update_fraction),
        max_updates_per_sweep=int(args.high_max_updates),
        batch_size=int(args.batch_size),
        temperature=float(args.high_temperature),
        composition_strength=float(args.composition_strength),
        rare_boost_strength=float(args.rare_boost_strength),
        count_soft_tolerance_fraction=float(args.count_soft_tolerance_fraction),
        max_correction_candidates=int(args.max_correction_candidates),
        max_correction_changes=int(args.max_correction_changes),
        smoothness_strength=float(args.high_smoothness_strength),
        interface_penalty_strength=float(args.high_interface_penalty_strength),
        correction_smoothness_strength=float(args.correction_smoothness_strength),
        seed=int(args.seed) + 33 + CASES.index(case_name) * 1000,
        device=device,
        output_dir=STEP36_OUTPUT_DIR,
    )

    final_high_path = case_dir / "reconstructed_high_256.npy"
    np.save(final_high_path, high_volume.astype(np.uint8))

    case_meta = {
        "case": case_name,
        "n_phases": int(n_phases),
        "levels": {
            "low_64": low_meta,
            "middle_128": middle_meta,
            "high_256": high_meta,
        },
        "final_high_256_path": str(final_high_path),
        "final_high_256_phase_fractions": phase_fractions(high_volume, n_phases),
        "final_high_256_phase_fraction_l1": float(
            l1_fraction_error(high_volume, target_counts_by_level["high_256"], n_phases)
        ),
    }

    case_meta_path = case_dir / "case_reconstruction_metadata.json"
    save_json(case_meta, case_meta_path)
    case_meta["case_metadata_json"] = str(case_meta_path)
    return case_meta


def write_flat_csv(manifest: Dict[str, Any], path: Path) -> None:
    rows = []
    for case_name, case in manifest["cases"].items():
        for level_name, meta in case["levels"].items():
            rows.append({
                "case": case_name,
                "level": level_name,
                "n_phases": case["n_phases"],
                "shape": meta["shape"],
                "sweeps": meta["sweeps"],
                "update_fraction": meta["update_fraction"],
                "temperature": meta["temperature"],
                "composition_strength": meta["composition_strength"],
                "rare_boost_strength": meta["rare_boost_strength"],
                "smoothness_strength": meta["smoothness_strength"],
                "interface_penalty_strength": meta["interface_penalty_strength"],
                "correction_smoothness_strength": meta["correction_smoothness_strength"],
                "model_count": meta["model_count"],
                "conditioned_on_lower_level": meta["conditioned_on_lower_level"],
                "final_phase_fraction_l1": meta["final_phase_fraction_l1"],
                "last_before_correction_l1": meta["sweep_log"][-1]["before_correction_phase_fraction_l1"],
                "last_after_correction_l1": meta["sweep_log"][-1]["after_correction_phase_fraction_l1"],
                "last_correction_changed_fraction_volume": meta["sweep_log"][-1]["correction_changed_fraction_volume"],
                "last_accepted_changed_fraction_volume": meta["sweep_log"][-1]["accepted_changed_fraction_volume"],
                "elapsed_hms": meta["elapsed_hms"],
                "volume_path": meta["volume_path"],
                "gibbs_log_csv": meta["gibbs_log_csv"],
                "metadata_json": meta["metadata_json"],
            })

    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_txt(manifest: Dict[str, Any], path: Path) -> None:
    lines = []
    lines.append("=" * 120)
    lines.append("Step36 v3 Formal Hierarchical Gibbs Reconstruction Summary")
    lines.append("=" * 120)
    lines.append(f"Created at: {manifest['created_at']}")
    lines.append(f"Finished at: {manifest.get('finished_at')}")
    lines.append(f"Formal mainline: {manifest['formal_mainline']}")
    lines.append(f"Debug or postprocess: {manifest['debug_or_postprocess']}")
    lines.append(f"Input Step32 config: {manifest['input_step32_config']}")
    lines.append(f"Input Step34 manifest: {manifest['input_step34_manifest']}")
    lines.append(f"Output dir: {manifest['output_dir']}")
    lines.append(f"Total elapsed: {manifest.get('total_elapsed_hms')}")
    lines.append("")

    lines.append("Policy")
    lines.append("-" * 120)
    for k, v in manifest["policy"].items():
        lines.append(f"{k}: {v}")
    lines.append("")

    lines.append(
        "case | level | shape | sweeps | update_fraction | temperature | "
        "smoothness | interface_penalty | model_count | final_L1 | "
        "last_before_L1 | last_after_L1 | last_corr_frac | last_accept_frac | elapsed"
    )

    for case_name, case in manifest["cases"].items():
        for level_name, meta in case["levels"].items():
            last = meta["sweep_log"][-1]
            lines.append(
                f"{case_name} | {level_name} | {meta['shape']} | {meta['sweeps']} | "
                f"{meta['update_fraction']} | {meta['temperature']} | "
                f"{meta['smoothness_strength']} | {meta['interface_penalty_strength']} | "
                f"{meta['model_count']} | {meta['final_phase_fraction_l1']:.8f} | "
                f"{last['before_correction_phase_fraction_l1']:.8f} | "
                f"{last['after_correction_phase_fraction_l1']:.8f} | "
                f"{last['correction_changed_fraction_volume']:.8f} | "
                f"{last['accepted_changed_fraction_volume']:.8f} | "
                f"{meta['elapsed_hms']}"
            )

    lines.append("")
    lines.append("Final high_256 outputs")
    lines.append("-" * 120)
    for case_name, case in manifest["cases"].items():
        lines.append(
            f"{case_name}: path={case['final_high_256_path']}, "
            f"phase_L1={case['final_high_256_phase_fraction_l1']:.8f}, "
            f"fractions={case['final_high_256_phase_fractions']}"
        )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def print_final_report(manifest: Dict[str, Any]) -> None:
    print("")
    print("=" * 120)
    print("Step36 v3 finished")
    print("=" * 120)
    print(f"Cases reconstructed : {len(manifest['cases'])}")
    print(f"Total elapsed       : {manifest.get('total_elapsed_hms')}")
    print(f"Manifest saved to   : {OUTPUT_MANIFEST_JSON}")
    print(f"Summary saved to    : {OUTPUT_SUMMARY_TXT}")
    print(f"CSV saved to        : {OUTPUT_FLAT_CSV}")
    print("=" * 120)


def build_step36(args: argparse.Namespace) -> Dict[str, Any]:
    ensure_clean_dir(STEP36_OUTPUT_DIR, clean=args.clean)

    step32_config = load_json(STEP32_CONFIG_PATH)
    step34_manifest = load_json(STEP34_MANIFEST_PATH)
    grouped_models = collect_model_records_by_case_level(step34_manifest)

    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    requested_cases = CASES if args.cases == "ALL" else [x.strip() for x in args.cases.split(",") if x.strip()]
    for c in requested_cases:
        if c not in CASES:
            raise ValueError(f"Unsupported case: {c}")

    manifest: Dict[str, Any] = {
        "step": "Step36",
        "name": "formal_hierarchical_gibbs_reconstruction_with_structure_preservation",
        "created_at": now_string(),
        "formal_mainline": True,
        "debug_or_postprocess": False,
        "project_root": str(PROJECT_ROOT),
        "results_root": str(RESULTS_ROOT),
        "input_step32_config": str(STEP32_CONFIG_PATH),
        "input_step34_manifest": str(STEP34_MANIFEST_PATH),
        "output_dir": str(STEP36_OUTPUT_DIR),
        "policy": {
            "cases": requested_cases,
            "levels": LEVELS,
            "device": str(device),
            "one_reconstruction_per_case": True,
            "next_step": "rerun Step37 and Step38_39 after Step36 v3 is accepted",
            "hierarchical_order": "low_64 -> middle_128 conditioned on low_64 -> high_256 conditioned on middle_128",
            "low_sweeps": int(args.low_sweeps),
            "middle_sweeps": int(args.middle_sweeps),
            "high_sweeps": int(args.high_sweeps),
            "low_update_fraction": float(args.low_update_fraction),
            "middle_update_fraction": float(args.middle_update_fraction),
            "high_update_fraction": float(args.high_update_fraction),
            "low_max_updates": int(args.low_max_updates),
            "middle_max_updates": int(args.middle_max_updates),
            "high_max_updates": int(args.high_max_updates),
            "batch_size": int(args.batch_size),
            "composition_strength": float(args.composition_strength),
            "rare_boost_strength": float(args.rare_boost_strength),
            "count_soft_tolerance_fraction": float(args.count_soft_tolerance_fraction),
            "max_correction_candidates": int(args.max_correction_candidates),
            "max_correction_changes": int(args.max_correction_changes),
            "low_smoothness_strength": float(args.low_smoothness_strength),
            "middle_smoothness_strength": float(args.middle_smoothness_strength),
            "high_smoothness_strength": float(args.high_smoothness_strength),
            "low_interface_penalty_strength": float(args.low_interface_penalty_strength),
            "middle_interface_penalty_strength": float(args.middle_interface_penalty_strength),
            "high_interface_penalty_strength": float(args.high_interface_penalty_strength),
            "correction_smoothness_strength": float(args.correction_smoothness_strength),
            "seed": int(args.seed),
            "final_random_count_adjustment": False,
            "per_sweep_structure_aware_count_correction": True,
            "local_smoothness_prior": True,
            "structure_safe_acceptance": True,
        },
        "cases": {},
    }

    start_all = time.time()
    for case_name in requested_cases:
        case_meta = reconstruct_one_case(
            case_name=case_name,
            step32_case=step32_config["cases"][case_name],
            model_grouped=grouped_models,
            args=args,
            device=device,
        )
        manifest["cases"][case_name] = case_meta
        save_json(manifest, OUTPUT_MANIFEST_JSON)

    elapsed_all = time.time() - start_all
    manifest["finished_at"] = now_string()
    manifest["total_elapsed_seconds"] = float(elapsed_all)
    manifest["total_elapsed_hms"] = seconds_to_hms(elapsed_all)

    save_json(manifest, OUTPUT_MANIFEST_JSON)
    write_flat_csv(manifest, OUTPUT_FLAT_CSV)
    write_summary_txt(manifest, OUTPUT_SUMMARY_TXT)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step36 v3: formal hierarchical Gibbs reconstruction with structure preservation."
    )

    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--cases", type=str, default="ALL", help="ALL or comma-separated cases, e.g. WF1,OI")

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
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.low_sweeps <= 0 or args.middle_sweeps <= 0 or args.high_sweeps <= 0:
        raise ValueError("All sweep counts must be positive.")

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    print("=" * 120)
    print("Step36 v3: Formal Hierarchical Gibbs Reconstruction with Structure Preservation")
    print("=" * 120)
    print(f"Project root               : {PROJECT_ROOT}")
    print(f"Results root               : {RESULTS_ROOT}")
    print(f"Input Step32               : {STEP32_CONFIG_PATH}")
    print(f"Input Step34               : {STEP34_MANIFEST_PATH}")
    print(f"Output dir                 : {STEP36_OUTPUT_DIR}")
    print(f"Cases                      : {args.cases}")
    print(f"Clean                      : {args.clean}")
    print(f"Low sweeps                 : {args.low_sweeps}")
    print(f"Middle sweeps              : {args.middle_sweeps}")
    print(f"High sweeps                : {args.high_sweeps}")
    print(f"Batch size                 : {args.batch_size}")
    print(f"Composition strength       : {args.composition_strength}")
    print(f"Rare boost strength        : {args.rare_boost_strength}")
    print(f"Low smoothness             : {args.low_smoothness_strength}")
    print(f"Middle smoothness          : {args.middle_smoothness_strength}")
    print(f"High smoothness            : {args.high_smoothness_strength}")
    print(f"Correction smoothness      : {args.correction_smoothness_strength}")
    print(f"Seed                       : {args.seed}")
    print("=" * 120)

    manifest = build_step36(args)
    print_final_report(manifest)


if __name__ == "__main__":
    main()
