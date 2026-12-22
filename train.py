"""
train.py
========
Train and evaluate spatial multimodal glioma subtype classifiers.

Pipeline:
    1. Load or build molecular subtype labels and MRI patient records.
    2. Create a stratified holdout split and five-fold cross-validation pool.
    3. Train one classifier per fold and save its best checkpoint.
    4. Evaluate the fold ensemble on the held-out test set.

Usage:
    Set the paths and experiment options in CONFIGURATION, then run train.py.
"""
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# ── Local modules ──────────────────────────────────────────────────────────
from src.clinical_preprocessing import build_labels, patient_key
from src.config import (BATCH_SIZE, CACHE_DIR, CHECKPOINT_DIR, CLASS_NAMES, EPOCHS,
                        LABELS_CSV, LEARNING_RATE, N_CLASSES, N_FOLDS, NUM_WORKERS,
                        OUTPUT_DIR, PATIENCE, SEED, TEST_FRACTION, WARMUP_EPOCHS,
                        WEIGHT_DECAY)
from src.dataset import GliomaDataset, TabularScaler
from src.engine import predict_proba, train_one_epoch
from src.metrics import bootstrap_ci, compute_metrics
from src.model import SubtypeNet
from src.mri_preprocessing import preprocess_patient


# ===========================================================================
# CONFIGURATION
# ===========================================================================
DATA_ROOT       = Path(r"path/to/PDGM-MRI")  # TODO: set
METADATA_CSV    = None  # Optional metadata CSV; labels are loaded if None.
MRI_ONLY        = False  # Train using MRI features only.
CLINICAL_ONLY   = False  # Train using tabular features only.
REGION_POOLING  = True  # Pool MRI features within tumor regions.


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and Torch random number generators.

    Args:
        seed: Integer random seed.

    Returns:
        None.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_records(data_root: Path, labels: pd.DataFrame) -> list:
    """Preprocess each patient once and cache image and spatial features.

    Args:
        data_root: Root folder containing patient MRI directories.
        labels: Patient labels and clinical features.

    Returns:
        List of usable patient records.
    """
    if not Path(data_root).is_dir():
        raise FileNotFoundError(f"MRI data root not found: {data_root}")
    dirs = {}
    for path in Path(data_root).iterdir():
        if path.is_dir() and re.fullmatch(r".*PDGM-\d+(_nifti)?", path.name, re.IGNORECASE):
            dirs[patient_key(path.name)] = path
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for row in tqdm(labels.itertuples(index=False), total=len(labels), desc="Preprocessing patients"):
        patient_id = int(row.Patient_ID)
        image_path, spatial_path = CACHE_DIR / f"{patient_id}.npy", CACHE_DIR / f"{patient_id}_spatial.npy"
        try:
            if patient_id not in dirs:
                raise FileNotFoundError(f"No MRI folder for patient {patient_id}")
            if not (image_path.exists() and spatial_path.exists()):
                image, spatial = preprocess_patient(dirs[patient_id])
                np.save(image_path, image.astype(np.float16))
                np.save(spatial_path, spatial)
            tabular = np.concatenate([[row.age, row.sex], np.load(spatial_path)]).astype(np.float32)
            records.append({"id": patient_id, "cache_path": image_path, "tabular": tabular,
                            "label": int(row.subtype)})
        except (KeyError, FileNotFoundError, ValueError) as err:
            print(f"[WARN] Skipping patient {patient_id}: {err!r}")
    if not records:
        raise ValueError("No usable MRI and label records found")
    return records


def make_loader(records, scaler, train=False):
    """Build one DataLoader; retain partial training batches.

    Args:
        records: Patient records for this data split.
        scaler: Fitted fold-specific tabular scaler.
        train: Whether to shuffle and augment records.

    Returns:
        Configured patient DataLoader.
    """
    return DataLoader(GliomaDataset(records, scaler, augment_data=train), batch_size=BATCH_SIZE,
                      shuffle=train, drop_last=False, num_workers=NUM_WORKERS)


def lr_lambda(epoch):
    """Calculate linear warmup and cosine learning-rate multiplier.

    Args:
        epoch: Zero-based scheduler epoch.

    Returns:
        Learning-rate multiplier.
    """
    if epoch < WARMUP_EPOCHS:
        return (epoch + 1) / WARMUP_EPOCHS
    progress = (epoch - WARMUP_EPOCHS) / max(EPOCHS - WARMUP_EPOCHS, 1)
    return 0.5 * (1 + math.cos(math.pi * progress))


def train_fold(
    fold,
    train_records,
    val_records,
    region_pooling,
    mode,
    device,
    checkpoint_dir,
):
    """Fit one fold and save its best macro-AUROC checkpoint.

    Args:
        fold: One-based fold index.
        train_records: Patient records for model fitting.
        val_records: Patient records for validation.
        region_pooling: Whether to use tumor-region pooling.
        mode: Selected multimodal ablation mode.
        device: Training device.
        checkpoint_dir: Experiment checkpoint directory.

    Returns:
        Best validation macro AUROC for the fold.
    """
    print("\n" + "=" * 65)
    print(f"  FOLD {fold} TRAINING")
    print("=" * 65)
    set_seed(SEED + fold)
    scaler_tab = TabularScaler().fit(np.stack([r["tabular"] for r in train_records]))
    train_loader = make_loader(train_records, scaler_tab, train=True)
    val_loader = make_loader(val_records, scaler_tab)
    counts = np.bincount([r["label"] for r in train_records], minlength=N_CLASSES)
    if np.any(counts == 0):
        raise ValueError(f"Fold {fold} training split is missing a class: {counts.tolist()}")
    weights = torch.tensor(counts.sum() / (N_CLASSES * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    model = SubtypeNet(region_pooling, mri_only=mode == "mri-only",
                       clinical_only=mode == "clinical-only").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp_scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ckpt_path = checkpoint_dir / f"fold_{fold}_best.pt"
    best, stale = -1.0, 0
    for epoch in range(1, EPOCHS + 1):
        loss = train_one_epoch(model, train_loader, criterion, optimizer, amp_scaler, device)
        y, probs = predict_proba(model, val_loader, device)
        auroc = compute_metrics(y, probs)["macro_auroc"]
        scheduler.step()
        print(f"[INFO] fold {fold} epoch {epoch}: loss {loss:.4f}  val AUROC {auroc:.4f}")
        if auroc > best:
            best, stale = auroc, 0
            torch.save({"model": model.state_dict(), "scaler": vars(scaler_tab),
                        "region_pooling": region_pooling, "mode": mode, "val_auroc": auroc}, ckpt_path)
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    return best


def ensemble_predict(records, device, checkpoint_dir):
    """Average fold softmax outputs, using each fold's own tabular scaler.

    Args:
        records: Patient records to predict.
        device: Inference device.
        checkpoint_dir: Directory containing fold checkpoints.

    Returns:
        Labels and averaged class probabilities.
    """
    all_probs, expected_y = [], None
    for fold in range(1, N_FOLDS + 1):
        ckpt = torch.load(checkpoint_dir / f"fold_{fold}_best.pt", map_location=device)
        model = SubtypeNet(ckpt["region_pooling"], mri_only=ckpt["mode"] == "mri-only",
                           clinical_only=ckpt["mode"] == "clinical-only").to(device)
        model.load_state_dict(ckpt["model"])
        y, probs = predict_proba(model, make_loader(records, TabularScaler(**ckpt["scaler"])), device)
        if expected_y is not None and not np.array_equal(expected_y, y):
            raise RuntimeError("Fold inference returned inconsistent patient order")
        expected_y = y
        all_probs.append(probs)
    return expected_y, np.mean(all_probs, axis=0)


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    """Run holdout evaluation with a stratified cross-validation ensemble.

    Returns:
        None.
    """
    if MRI_ONLY and CLINICAL_ONLY:
        raise ValueError("MRI_ONLY and CLINICAL_ONLY cannot both be True")
    mode = "mri-only" if MRI_ONLY else "clinical-only" if CLINICAL_ONLY else "multimodal"
    experiment = mode + ("_region_pooling" if REGION_POOLING else "_global_pooling")
    checkpoint_dir, output_dir = CHECKPOINT_DIR / experiment, OUTPUT_DIR / experiment
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for folder in (checkpoint_dir, output_dir):
        folder.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 65)
    print("  GLIOMA MOLECULAR SUBTYPE CLASSIFIER - TRAINING")
    print(f"  Experiment     : {experiment}")
    print(f"  Device         : {device}")
    print(f"  Epochs         : {EPOCHS}  |  Patience: {PATIENCE}")
    print(f"  Batch size     : {BATCH_SIZE}  |  Learning rate: {LEARNING_RATE}")
    print(f"  CV folds       : {N_FOLDS}  |  Test fraction: {TEST_FRACTION:.0%}")
    print("=" * 65 + "\n")
    if not LABELS_CSV.exists():
        if METADATA_CSV is None:
            raise FileNotFoundError(f"Labels missing at {LABELS_CSV}; set METADATA_CSV to build them")
        labels = build_labels(METADATA_CSV, LABELS_CSV)
    else:
        labels = pd.read_csv(LABELS_CSV)
    records = build_records(DATA_ROOT, labels)
    labels_y = [r["label"] for r in records]
    counts = np.bincount(labels_y, minlength=N_CLASSES)
    if np.any(counts < N_FOLDS + 1):
        raise ValueError(f"Need at least {N_FOLDS + 1} usable patients per class for holdout + CV; found {counts.tolist()}")
    cv, test = train_test_split(records, test_size=TEST_FRACTION, stratify=labels_y, random_state=SEED)
    folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    split = {"test": [r["id"] for r in test], "folds": []}
    for fold, (tr, va) in enumerate(folds.split(cv, [r["label"] for r in cv]), start=1):
        split["folds"].append([cv[i]["id"] for i in va])
        train_fold(fold, [cv[i] for i in tr], [cv[i] for i in va],
                   REGION_POOLING, mode, device, checkpoint_dir)
    (output_dir / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    print("\n" + "=" * 65)
    print(f"  HELD-OUT TEST RESULTS ({len(test)} patients)")
    print("=" * 65)
    y, probs = ensemble_predict(test, device, checkpoint_dir)
    result = {**compute_metrics(y, probs), "ci95": bootstrap_ci(y, probs)}
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame(probs, columns=CLASS_NAMES).assign(Patient_ID=split["test"], label=y) \
        .to_csv(output_dir / "test_predictions.csv", index=False)
    print(f"[INFO] Test macro AUROC: {result['macro_auroc']:.4f}")
    print(f"[INFO] Saved holdout metrics and predictions to {output_dir}")


if __name__ == "__main__":
    main()
