"""
predict.py
==========
Predict glioma molecular subtype probabilities for one MRI patient.

Pipeline:
    1. Preprocess one patient's MRI modalities and tumor mask.
    2. Load the selected experiment's fold checkpoints and scalers.
    3. Average fold probabilities and print class probabilities.

Usage:
    Set PATIENT_DIR, AGE, SEX, and EXPERIMENT below, then run predict.py.
"""
from pathlib import Path

import numpy as np
import torch

# ── Local modules ──────────────────────────────────────────────────────────
from src.config import CHECKPOINT_DIR, CLASS_NAMES, N_FOLDS
from src.dataset import TabularScaler
from src.model import SubtypeNet
from src.mri_preprocessing import preprocess_patient


# ===========================================================================
# CONFIGURATION
# ===========================================================================
PATIENT_DIR = Path(r"path/to/PDGM-0001")  # TODO: set
AGE         = 54.0  # Patient age at MRI.
SEX         = "F"  # Patient sex: "M" or "F".
EXPERIMENT  = "multimodal_region_pooling"  # Trained experiment directory name.


# ===========================================================================
# MAIN
# ===========================================================================

def main() -> None:
    """Predict class probabilities using the configured fold ensemble.

    Returns:
        None.
    """
    if SEX not in {"M", "F"}:
        raise ValueError('SEX must be either "M" or "F"')
    checkpoint_dir = CHECKPOINT_DIR / EXPERIMENT
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n" + "=" * 65)
    print("  GLIOMA MOLECULAR SUBTYPE PREDICTION")
    print(f"  Patient : {PATIENT_DIR}")
    print(f"  Experiment: {EXPERIMENT}")
    print(f"  Device  : {device}")
    print("=" * 65)
    image, spatial = preprocess_patient(PATIENT_DIR)
    image = torch.from_numpy(image.astype(np.float32))[None].to(device)
    raw = np.concatenate([[AGE, 1.0 if SEX == "M" else 0.0], spatial]).astype(np.float32)
    probs = []
    for fold in range(1, N_FOLDS + 1):
        path = checkpoint_dir / f"fold_{fold}_best.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint missing: {path}")
        ckpt = torch.load(path, map_location=device)
        model = SubtypeNet(ckpt["region_pooling"], mri_only=ckpt["mode"] == "mri-only",
                           clinical_only=ckpt["mode"] == "clinical-only").to(device).eval()
        model.load_state_dict(ckpt["model"])
        tabular = torch.from_numpy(TabularScaler(**ckpt["scaler"]).transform(raw))[None].to(device)
        with torch.no_grad():
            probs.append(model(image, tabular).softmax(dim=1)[0].cpu().numpy())
    for name, probability in zip(CLASS_NAMES, np.mean(probs, axis=0)):
        print(f"  {name:<18s}: {probability:.1%}")


# ===========================================================================
# ENTRY POINT
# ===========================================================================
if __name__ == "__main__":
    main()
