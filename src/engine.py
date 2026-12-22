"""
engine.py
=========
Training and probability inference loops for subtype classification.

Pipeline:
    1. Train a model for one epoch with accumulated gradients.
    2. Collect class probabilities and labels for evaluation.

Usage:
    Import train_one_epoch() and predict_proba() from the training workflow.
"""
import numpy as np
import torch

# ── Local modules ──────────────────────────────────────────────────────────
from .config import ACCUM_STEPS


# ===========================================================================
# TRAINING LOOP
# ===========================================================================


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    """Train one epoch with gradient accumulation and optional CUDA autocast.

    Args:
        model: Classifier to optimize.
        loader: Training DataLoader.
        criterion: Classification loss function.
        optimizer: Model optimizer.
        scaler: Automatic mixed-precision gradient scaler.
        device: Device used for model execution.

    Returns:
        Mean batch loss for the epoch.
    """
    model.train()
    use_amp = device.type == "cuda"
    total = 0.0
    optimizer.zero_grad(set_to_none=True)
    for step, (image, tabular, label) in enumerate(loader, start=1):
        image, tabular, label = image.to(device), tabular.to(device), label.to(device)
        with torch.autocast(device.type, enabled=use_amp):
            loss = criterion(model(image, tabular), label)
        group_start = (step - 1) // ACCUM_STEPS * ACCUM_STEPS
        group_size = min(ACCUM_STEPS, len(loader) - group_start)
        scaler.scale(loss / group_size).backward()
        if step % ACCUM_STEPS == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total += loss.item()
    return total / max(len(loader), 1)


# ===========================================================================
# INFERENCE LOOP
# ===========================================================================

@torch.no_grad()
def predict_proba(model, loader, device):
    """Collect labels and softmax probabilities for a loader.

    Args:
        model: Classifier to evaluate.
        loader: Evaluation DataLoader.
        device: Device used for model execution.

    Returns:
        Tuple containing concatenated labels and class probabilities.
    """
    model.eval()
    probs, labels = [], []
    for image, tabular, label in loader:
        logits = model(image.to(device), tabular.to(device))
        probs.append(logits.float().softmax(dim=1).cpu().numpy())
        labels.append(label.numpy())
    if not probs:
        raise ValueError("Cannot predict from an empty data loader")
    return np.concatenate(labels), np.concatenate(probs)
