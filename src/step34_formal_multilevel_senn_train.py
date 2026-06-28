# -*- coding: utf-8 -*-
"""
Step34: Formal Multilevel SENN Training

Project:
    D:\microstructure-reconstruction

This is the formal mainline training step after Step33.

Input:
    D:\microstructure-reconstruction\results\results_1
      \step33_formal_multilevel_senn_data
      \step33_multilevel_training_manifest.json

Output:
    D:\microstructure-reconstruction\results\results_1
      \step34_formal_multilevel_senn_models

This step trains one SENN model for every:
    case × level × plane × template_phase

Expected:
    WF1: 27 models
    OI : 27 models
    WF2: 36 models
    GI : 36 models
    Total = 126 models

Feature definitions:
    low_64:
        X = current phase-specific neighbourhood

    middle_128:
        X = current phase-specific neighbourhood
            + condition center one-hot from low_64
            + condition phase-specific neighbourhood from low_64

    high_256:
        X = current phase-specific neighbourhood
            + condition center one-hot from middle_128
            + condition phase-specific neighbourhood from middle_128

Important:
    Step33 saved coordinates only.
    Step34 extracts features on demand from the saved coordinates.

Important about radius:
    Step33 may use adaptive sampling radius only to ensure rare phases have valid samples.
    Step34 still uses theoretical Step32 radii for feature extraction.
    Boundary-safe padded extraction is used, so samples remain valid even if sampling radius was smaller.
"""

import argparse
import csv
import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(r"D:\microstructure-reconstruction")
RESULTS_ROOT = PROJECT_ROOT / "results" / "results_1"

STEP33_MANIFEST_PATH = (
    RESULTS_ROOT
    / "step33_formal_multilevel_senn_data"
    / "step33_multilevel_training_manifest.json"
)

STEP34_OUTPUT_DIR = RESULTS_ROOT / "step34_formal_multilevel_senn_models"

OUTPUT_MANIFEST_JSON = STEP34_OUTPUT_DIR / "step34_training_manifest.json"
OUTPUT_SUMMARY_TXT = STEP34_OUTPUT_DIR / "step34_training_summary.txt"
OUTPUT_FLAT_CSV = STEP34_OUTPUT_DIR / "step34_training_flat.csv"

EXPECTED_TOTAL_MODELS = 126


# ============================================================
# Utilities
# ============================================================

def ensure_clean_dir(path: Path, clean: bool = False) -> None:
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


def safe_key(value: str) -> str:
    return value.replace(" ", "_").replace("/", "_").replace("\\", "_")


def now_string() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def seconds_to_hms(seconds: float) -> str:
    seconds = int(round(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


# ============================================================
# Metrics
# ============================================================

def accuracy_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []

    for cls in range(n_classes):
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2.0 * precision * recall / (precision + recall)

        f1s.append(f1)

    return float(np.mean(f1s))


def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> List[List[int]]:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)

    for t, p in zip(y_true.reshape(-1), y_pred.reshape(-1)):
        cm[int(t), int(p)] += 1

    return cm.tolist()


# ============================================================
# Feature extraction
# ============================================================

class MultilevelFeatureExtractor:
    """
    Extracts multilevel SENN features from coordinates.

    Features are binary phase-specific templates:
        current neighbourhood: volume == template_phase
        condition neighbourhood: condition_volume == template_phase

    Center voxel is excluded from neighbourhood features.

    For middle/high:
        condition center is one-hot encoded.
    """

    def __init__(self, metadata: Dict[str, Any]):
        self.metadata = metadata

        self.n_phases = int(metadata["n_phases"])
        self.template_phase = int(metadata["template_phase"])
        self.plane = str(metadata["plane"])

        self.current_radius = int(metadata["current_radius"])
        self.condition_radius = (
            int(metadata["condition_radius"])
            if metadata["condition_radius"] is not None
            else None
        )

        self.current_feature_dim = int(metadata["current_feature_dim"])
        self.condition_center_dim = int(metadata["condition_center_dim"])
        self.condition_feature_dim = int(metadata["condition_feature_dim"])
        self.expected_input_dim = int(metadata["expected_input_dim"])

        self.current_volume = np.load(metadata["current_volume_path"]).astype(np.uint8)

        if metadata["condition_volume_path"] is not None:
            self.condition_volume = np.load(metadata["condition_volume_path"]).astype(np.uint8)
        else:
            self.condition_volume = None

        self.current_binary_padded = self._make_padded_binary(
            volume=self.current_volume,
            phase=self.template_phase,
            radius=self.current_radius,
        )

        if self.condition_volume is not None and self.condition_radius is not None:
            self.condition_binary_padded = self._make_padded_binary(
                volume=self.condition_volume,
                phase=self.template_phase,
                radius=self.condition_radius,
            )
        else:
            self.condition_binary_padded = None

    @staticmethod
    def _make_padded_binary(volume: np.ndarray, phase: int, radius: int) -> np.ndarray:
        binary = (volume == int(phase)).astype(np.float32)

        r = int(radius)

        if r <= 0:
            return binary

        return np.pad(
            binary,
            pad_width=((r, r), (r, r), (r, r)),
            mode="edge",
        )

    def extract_batch(
        self,
        coords_current: np.ndarray,
        coords_condition: Optional[np.ndarray],
    ) -> np.ndarray:
        n = int(coords_current.shape[0])
        pieces = []

        current_features = self._extract_plane_binary_features(
            padded_binary=self.current_binary_padded,
            coords=coords_current,
            radius=self.current_radius,
            plane=self.plane,
        )

        pieces.append(current_features)

        if self.condition_volume is not None:
            if coords_condition is None:
                raise RuntimeError("coords_condition is required for middle/high datasets.")

            condition_center_onehot = self._extract_condition_center_onehot(coords_condition)
            pieces.append(condition_center_onehot)

            condition_features = self._extract_plane_binary_features(
                padded_binary=self.condition_binary_padded,
                coords=coords_condition,
                radius=int(self.condition_radius),
                plane=self.plane,
            )

            pieces.append(condition_features)

        x = np.concatenate(pieces, axis=1).astype(np.float32)

        if x.shape != (n, self.expected_input_dim):
            raise RuntimeError(
                f"Feature shape mismatch for {self.metadata['dataset_key']}: "
                f"expected {(n, self.expected_input_dim)}, got {x.shape}"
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

            # Coordinates are shifted by +r in padded volume.
            zp = z + r
            yp = y + r
            xp = x + r

            if plane == "xy":
                patch = padded_binary[
                    zp,
                    yp - r: yp + r + 1,
                    xp - r: xp + r + 1,
                ]

            elif plane == "yz":
                patch = padded_binary[
                    zp - r: zp + r + 1,
                    yp - r: yp + r + 1,
                    xp,
                ]

            elif plane == "zx":
                patch = padded_binary[
                    zp - r: zp + r + 1,
                    yp,
                    xp - r: xp + r + 1,
                ]

            else:
                raise ValueError(f"Unsupported plane: {plane}")

            flat = patch.reshape(-1)

            if flat.shape[0] != full_dim:
                raise RuntimeError(
                    f"Patch size mismatch. plane={plane}, r={r}, expected={full_dim}, got={flat.shape[0]}"
                )

            out[i, :] = np.concatenate([flat[:center_index], flat[center_index + 1:]])

        return out


# ============================================================
# Model
# ============================================================

class SENNMLP(nn.Module):
    def __init__(self, input_dim: int, n_classes: int, hidden_dim: int, dropout: float):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def choose_hidden_dim(input_dim: int, max_hidden_dim: int) -> int:
    input_dim = int(input_dim)

    if input_dim < 512:
        h = 128
    elif input_dim < 3000:
        h = 256
    else:
        h = 512

    return int(min(h, int(max_hidden_dim)))


def iterate_batches(
    coords_current: np.ndarray,
    labels: np.ndarray,
    coords_condition: Optional[np.ndarray],
    batch_size: int,
    shuffle: bool,
    rng: np.random.Generator,
) -> Iterator[Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]]:
    n = int(labels.shape[0])
    indices = np.arange(n)

    if shuffle:
        rng.shuffle(indices)

    for start in range(0, n, int(batch_size)):
        batch_idx = indices[start:start + int(batch_size)]

        cc = coords_current[batch_idx]
        yy = labels[batch_idx]

        if coords_condition is not None:
            cd = coords_condition[batch_idx]
        else:
            cd = None

        yield cc, cd, yy


# ============================================================
# Train one dataset
# ============================================================

def load_dataset_arrays(metadata: Dict[str, Any]) -> Dict[str, Any]:
    arrays = {
        "coords_current_train": np.load(metadata["coords_current_train_path"]).astype(np.uint16),
        "labels_train": np.load(metadata["labels_train_path"]).astype(np.uint8),
        "coords_current_val": np.load(metadata["coords_current_val_path"]).astype(np.uint16),
        "labels_val": np.load(metadata["labels_val_path"]).astype(np.uint8),
    }

    if metadata["coords_condition_train_path"] is not None:
        arrays["coords_condition_train"] = np.load(metadata["coords_condition_train_path"]).astype(np.uint16)
        arrays["coords_condition_val"] = np.load(metadata["coords_condition_val_path"]).astype(np.uint16)
    else:
        arrays["coords_condition_train"] = None
        arrays["coords_condition_val"] = None

    return arrays


def train_one_model(
    metadata: Dict[str, Any],
    output_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    dataset_key = str(metadata["dataset_key"])
    model_dir = output_dir / safe_key(dataset_key)
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "best_model.pt"
    log_csv_path = model_dir / "training_log.csv"
    model_metadata_path = model_dir / "model_metadata.json"

    if model_path.exists() and not args.retrain_existing:
        saved = load_json(model_metadata_path)
        saved["skipped_existing"] = True
        return saved

    arrays = load_dataset_arrays(metadata)
    extractor = MultilevelFeatureExtractor(metadata)

    input_dim = int(metadata["expected_input_dim"])
    n_classes = int(metadata["n_phases"])

    hidden_dim = int(args.hidden_dim) if args.hidden_dim > 0 else choose_hidden_dim(
        input_dim=input_dim,
        max_hidden_dim=int(args.max_hidden_dim),
    )

    model = SENNMLP(
        input_dim=input_dim,
        n_classes=n_classes,
        hidden_dim=hidden_dim,
        dropout=float(args.dropout),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    criterion = nn.CrossEntropyLoss()

    rng = np.random.default_rng(int(args.seed) + abs(hash(dataset_key)) % 1_000_000)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_val_macro_f1 = 0.0
    best_epoch = -1
    no_improve = 0

    train_log_rows = []

    start_time = time.time()

    for epoch in range(1, int(args.epochs) + 1):
        model.train()

        train_loss_sum = 0.0
        train_count = 0
        train_pred_all = []
        train_true_all = []

        for coords_current, coords_condition, labels in iterate_batches(
            coords_current=arrays["coords_current_train"],
            labels=arrays["labels_train"],
            coords_condition=arrays["coords_condition_train"],
            batch_size=int(args.batch_size),
            shuffle=True,
            rng=rng,
        ):
            x_np = extractor.extract_batch(coords_current, coords_condition)
            y_np = labels.astype(np.int64)

            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            bs = int(y.shape[0])
            train_loss_sum += float(loss.item()) * bs
            train_count += bs

            pred = torch.argmax(logits, dim=1).detach().cpu().numpy()
            train_pred_all.append(pred)
            train_true_all.append(y_np)

        train_true = np.concatenate(train_true_all)
        train_pred = np.concatenate(train_pred_all)

        train_loss = train_loss_sum / max(train_count, 1)
        train_acc = accuracy_score_np(train_true, train_pred)
        train_macro_f1 = macro_f1_np(train_true, train_pred, n_classes)

        val_loss, val_acc, val_macro_f1, val_cm = evaluate_model(
            model=model,
            extractor=extractor,
            coords_current=arrays["coords_current_val"],
            labels=arrays["labels_val"],
            coords_condition=arrays["coords_condition_val"],
            batch_size=int(args.batch_size),
            criterion=criterion,
            device=device,
            n_classes=n_classes,
        )

        row = {
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "train_macro_f1": float(train_macro_f1),
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "val_macro_f1": float(val_macro_f1),
            "best_epoch_so_far": int(best_epoch),
            "elapsed_seconds": float(time.time() - start_time),
        }
        train_log_rows.append(row)

        print(
            f"[Step34] {dataset_key} | "
            f"epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.4f} f1={train_macro_f1:.4f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.4f} f1={val_macro_f1:.4f}"
        )

        improved = val_loss < best_val_loss - float(args.min_delta)

        if improved:
            best_val_loss = float(val_loss)
            best_val_acc = float(val_acc)
            best_val_macro_f1 = float(val_macro_f1)
            best_epoch = int(epoch)
            no_improve = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": input_dim,
                    "n_classes": n_classes,
                    "hidden_dim": hidden_dim,
                    "dropout": float(args.dropout),
                    "dataset_key": dataset_key,
                    "metadata": metadata,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "best_val_acc": best_val_acc,
                    "best_val_macro_f1": best_val_macro_f1,
                },
                model_path,
            )
        else:
            no_improve += 1

        if no_improve >= int(args.patience):
            print(f"[Step34] Early stopping {dataset_key} at epoch {epoch}")
            break

    write_training_log(train_log_rows, log_csv_path)

    elapsed = time.time() - start_time

    result = {
        "dataset_key": dataset_key,
        "case": metadata["case"],
        "level": metadata["level"],
        "plane": metadata["plane"],
        "template_phase": int(metadata["template_phase"]),
        "n_phases": int(metadata["n_phases"]),
        "input_dim": int(input_dim),
        "hidden_dim": int(hidden_dim),
        "dropout": float(args.dropout),
        "epochs_requested": int(args.epochs),
        "epochs_trained": int(len(train_log_rows)),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
        "best_val_macro_f1": float(best_val_macro_f1),
        "final_val_confusion_matrix": val_cm,
        "train_count": int(metadata["train_count"]),
        "val_count": int(metadata["val_count"]),
        "has_replacement_sampling": bool(metadata["has_replacement_sampling"]),
        "adaptive_sampling_used": bool(metadata["adaptive_sampling_log"]["adaptive_sampling_radius_used"]),
        "current_radius": int(metadata["current_radius"]),
        "condition_radius": metadata["condition_radius"],
        "sampling_current_radius": int(metadata["sampling_current_radius"]),
        "sampling_condition_radius": metadata["sampling_condition_radius"],
        "model_dir": str(model_dir),
        "model_path": str(model_path),
        "training_log_csv": str(log_csv_path),
        "model_metadata_json": str(model_metadata_path),
        "elapsed_seconds": float(elapsed),
        "elapsed_hms": seconds_to_hms(elapsed),
        "skipped_existing": False,
    }

    save_json(result, model_metadata_path)

    return result


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    extractor: MultilevelFeatureExtractor,
    coords_current: np.ndarray,
    labels: np.ndarray,
    coords_condition: Optional[np.ndarray],
    batch_size: int,
    criterion: nn.Module,
    device: torch.device,
    n_classes: int,
) -> Tuple[float, float, float, List[List[int]]]:
    model.eval()

    loss_sum = 0.0
    count = 0

    pred_all = []
    true_all = []

    rng = np.random.default_rng(12345)

    for cc, cd, yy in iterate_batches(
        coords_current=coords_current,
        labels=labels,
        coords_condition=coords_condition,
        batch_size=batch_size,
        shuffle=False,
        rng=rng,
    ):
        x_np = extractor.extract_batch(cc, cd)
        y_np = yy.astype(np.int64)

        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)

        logits = model(x)
        loss = criterion(logits, y)

        bs = int(y.shape[0])
        loss_sum += float(loss.item()) * bs
        count += bs

        pred = torch.argmax(logits, dim=1).detach().cpu().numpy()

        pred_all.append(pred)
        true_all.append(y_np)

    y_true = np.concatenate(true_all)
    y_pred = np.concatenate(pred_all)

    val_loss = loss_sum / max(count, 1)
    val_acc = accuracy_score_np(y_true, y_pred)
    val_macro_f1 = macro_f1_np(y_true, y_pred, n_classes)
    cm = confusion_matrix_np(y_true, y_pred, n_classes)

    return float(val_loss), float(val_acc), float(val_macro_f1), cm


def write_training_log(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# Step34 orchestration
# ============================================================

def collect_datasets(step33_manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    datasets = []

    for case_name, case in step33_manifest["cases"].items():
        for dataset_key, metadata in case["datasets"].items():
            datasets.append(metadata)

    return datasets


def build_step34(args: argparse.Namespace) -> Dict[str, Any]:
    ensure_clean_dir(STEP34_OUTPUT_DIR, clean=args.clean)

    step33_manifest = load_json(STEP33_MANIFEST_PATH)
    datasets = collect_datasets(step33_manifest)

    if len(datasets) != EXPECTED_TOTAL_MODELS:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL_MODELS} datasets from Step33, got {len(datasets)}"
        )

    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"[Step34] device = {device}")

    manifest: Dict[str, Any] = {
        "step": "Step34",
        "name": "formal_multilevel_senn_training",
        "created_at": now_string(),
        "formal_mainline": True,
        "debug_or_postprocess": False,
        "project_root": str(PROJECT_ROOT),
        "results_root": str(RESULTS_ROOT),
        "input_step33_manifest": str(STEP33_MANIFEST_PATH),
        "output_dir": str(STEP34_OUTPUT_DIR),
        "policy": {
            "expected_total_models": EXPECTED_TOTAL_MODELS,
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "dropout": float(args.dropout),
            "patience": int(args.patience),
            "min_delta": float(args.min_delta),
            "hidden_dim": int(args.hidden_dim),
            "max_hidden_dim": int(args.max_hidden_dim),
            "device": str(device),
            "use_theoretical_step32_radius_for_feature_extraction": True,
            "boundary_safe_padded_extraction": True,
        },
        "models": {},
    }

    start_all = time.time()

    for i, metadata in enumerate(datasets, start=1):
        dataset_key = str(metadata["dataset_key"])
        print("")
        print("=" * 120)
        print(f"[Step34] Training model {i}/{len(datasets)}: {dataset_key}")
        print("=" * 120)

        result = train_one_model(
            metadata=metadata,
            output_dir=STEP34_OUTPUT_DIR / "models",
            args=args,
            device=device,
        )

        manifest["models"][dataset_key] = result

        save_json(manifest, OUTPUT_MANIFEST_JSON)

    elapsed_all = time.time() - start_all

    manifest["finished_at"] = now_string()
    manifest["total_elapsed_seconds"] = float(elapsed_all)
    manifest["total_elapsed_hms"] = seconds_to_hms(elapsed_all)

    validate_step34_manifest(manifest)

    save_json(manifest, OUTPUT_MANIFEST_JSON)
    write_flat_csv(manifest, OUTPUT_FLAT_CSV)
    write_summary_txt(manifest, OUTPUT_SUMMARY_TXT)

    return manifest


def validate_step34_manifest(manifest: Dict[str, Any]) -> None:
    n_models = len(manifest["models"])

    if n_models != EXPECTED_TOTAL_MODELS:
        raise RuntimeError(f"Expected {EXPECTED_TOTAL_MODELS} trained models, got {n_models}")

    missing = []

    for dataset_key, result in manifest["models"].items():
        path = Path(result["model_path"])

        if not path.exists():
            missing.append(str(path))

        if result["best_epoch"] <= 0:
            raise RuntimeError(f"{dataset_key}: no valid best_epoch recorded.")

        if result["best_val_loss"] == float("inf"):
            raise RuntimeError(f"{dataset_key}: best_val_loss is inf.")

    if missing:
        raise RuntimeError(f"Missing model files: {missing[:5]}")


def write_flat_csv(manifest: Dict[str, Any], path: Path) -> None:
    rows = []

    for dataset_key, r in manifest["models"].items():
        rows.append({
            "dataset_key": dataset_key,
            "case": r["case"],
            "level": r["level"],
            "plane": r["plane"],
            "template_phase": r["template_phase"],
            "n_phases": r["n_phases"],
            "input_dim": r["input_dim"],
            "hidden_dim": r["hidden_dim"],
            "epochs_trained": r["epochs_trained"],
            "best_epoch": r["best_epoch"],
            "best_val_loss": r["best_val_loss"],
            "best_val_acc": r["best_val_acc"],
            "best_val_macro_f1": r["best_val_macro_f1"],
            "train_count": r["train_count"],
            "val_count": r["val_count"],
            "has_replacement_sampling": r["has_replacement_sampling"],
            "adaptive_sampling_used": r["adaptive_sampling_used"],
            "current_radius": r["current_radius"],
            "condition_radius": r["condition_radius"],
            "sampling_current_radius": r["sampling_current_radius"],
            "sampling_condition_radius": r["sampling_condition_radius"],
            "elapsed_hms": r["elapsed_hms"],
            "model_path": r["model_path"],
            "training_log_csv": r["training_log_csv"],
            "model_metadata_json": r["model_metadata_json"],
            "skipped_existing": r["skipped_existing"],
        })

    fieldnames = list(rows[0].keys())

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_txt(manifest: Dict[str, Any], path: Path) -> None:
    models = manifest["models"]

    best_accs = [float(r["best_val_acc"]) for r in models.values()]
    best_f1s = [float(r["best_val_macro_f1"]) for r in models.values()]

    lines = []

    lines.append("=" * 120)
    lines.append("Step34 Formal Multilevel SENN Training Summary")
    lines.append("=" * 120)
    lines.append(f"Created at: {manifest['created_at']}")
    lines.append(f"Finished at: {manifest.get('finished_at')}")
    lines.append(f"Formal mainline: {manifest['formal_mainline']}")
    lines.append(f"Debug or postprocess: {manifest['debug_or_postprocess']}")
    lines.append(f"Input Step33 manifest: {manifest['input_step33_manifest']}")
    lines.append(f"Output dir: {manifest['output_dir']}")
    lines.append(f"Total elapsed: {manifest.get('total_elapsed_hms')}")
    lines.append("")

    lines.append("Policy")
    lines.append("-" * 120)
    for k, v in manifest["policy"].items():
        lines.append(f"{k}: {v}")
    lines.append("")

    lines.append("Global training metrics")
    lines.append("-" * 120)
    lines.append(f"Total models: {len(models)}")
    lines.append(f"Expected total models: {EXPECTED_TOTAL_MODELS}")
    lines.append(f"Mean best val acc: {float(np.mean(best_accs)):.6f}")
    lines.append(f"Min best val acc: {float(np.min(best_accs)):.6f}")
    lines.append(f"Max best val acc: {float(np.max(best_accs)):.6f}")
    lines.append(f"Mean best val macro F1: {float(np.mean(best_f1s)):.6f}")
    lines.append(f"Min best val macro F1: {float(np.min(best_f1s)):.6f}")
    lines.append(f"Max best val macro F1: {float(np.max(best_f1s)):.6f}")
    lines.append("")

    lines.append(
        "dataset_key | case | level | plane | phase | input_dim | "
        "best_epoch | best_val_loss | best_val_acc | best_val_macro_f1 | elapsed"
    )

    for dataset_key, r in models.items():
        lines.append(
            f"{dataset_key} | "
            f"{r['case']} | "
            f"{r['level']} | "
            f"{r['plane']} | "
            f"{r['template_phase']} | "
            f"{r['input_dim']} | "
            f"{r['best_epoch']} | "
            f"{r['best_val_loss']:.6f} | "
            f"{r['best_val_acc']:.6f} | "
            f"{r['best_val_macro_f1']:.6f} | "
            f"{r['elapsed_hms']}"
        )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def print_final_report(manifest: Dict[str, Any]) -> None:
    models = manifest["models"]
    best_accs = [float(r["best_val_acc"]) for r in models.values()]
    best_f1s = [float(r["best_val_macro_f1"]) for r in models.values()]

    print("")
    print("=" * 120)
    print("Step34 finished")
    print("=" * 120)
    print(f"Total models: {len(models)}")
    print(f"Mean best val acc     : {float(np.mean(best_accs)):.6f}")
    print(f"Mean best val macro F1: {float(np.mean(best_f1s)):.6f}")
    print(f"Total elapsed         : {manifest.get('total_elapsed_hms')}")
    print(f"Manifest saved to     : {OUTPUT_MANIFEST_JSON}")
    print(f"Summary saved to      : {OUTPUT_SUMMARY_TXT}")
    print(f"CSV saved to          : {OUTPUT_FLAT_CSV}")
    print("=" * 120)


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step34: formal multilevel SENN model training."
    )

    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove old Step34 output before running.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Maximum epochs per model. Default: 30.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Batch size. Default: 512.",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate. Default: 1e-3.",
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay. Default: 1e-4.",
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.10,
        help="Dropout. Default: 0.10.",
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Early stopping patience. Default: 5.",
    )

    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-5,
        help="Minimum validation loss improvement. Default: 1e-5.",
    )

    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=0,
        help="Fixed hidden dimension. 0 means auto. Default: 0.",
    )

    parser.add_argument(
        "--max-hidden-dim",
        type=int,
        default=512,
        help="Maximum hidden dimension when auto. Default: 512.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20260623,
        help="Random seed. Default: 20260623.",
    )

    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU even if CUDA is available.",
    )

    parser.add_argument(
        "--retrain-existing",
        action="store_true",
        help="Retrain models even if best_model.pt already exists.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.lr <= 0:
        raise ValueError("--lr must be positive.")
    if args.patience <= 0:
        raise ValueError("--patience must be positive.")
    if args.max_hidden_dim <= 0:
        raise ValueError("--max-hidden-dim must be positive.")

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    print("=" * 120)
    print("Step34: Formal Multilevel SENN Training")
    print("=" * 120)
    print(f"Project root        : {PROJECT_ROOT}")
    print(f"Results root        : {RESULTS_ROOT}")
    print(f"Input Step33        : {STEP33_MANIFEST_PATH}")
    print(f"Output dir          : {STEP34_OUTPUT_DIR}")
    print(f"Clean output        : {args.clean}")
    print(f"Epochs              : {args.epochs}")
    print(f"Batch size          : {args.batch_size}")
    print(f"Learning rate       : {args.lr}")
    print(f"Weight decay        : {args.weight_decay}")
    print(f"Dropout             : {args.dropout}")
    print(f"Patience            : {args.patience}")
    print(f"Seed                : {args.seed}")
    print("=" * 120)

    manifest = build_step34(args)
    print_final_report(manifest)


if __name__ == "__main__":
    main()