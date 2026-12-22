"""
config.py
=========
Shared configuration for glioma subtype classification.

Usage:
    Import constants from this module.
"""
from pathlib import Path

# ===========================================================================
# CONFIGURATION
# ===========================================================================
CACHE_DIR         = Path("cache")        # Preprocessed patient cache.
CHECKPOINT_DIR    = Path("checkpoints")  # Root directory for experiment checkpoints.
OUTPUT_DIR        = Path("outputs")      # Root directory for experiment outputs.
LABELS_CSV        = OUTPUT_DIR / "labels.csv"  # Generated subtype label table.

# Metadata columns  # TODO: verify all
ID_COL            = "ID"  # Patient identifier column.
AGE_COL           = "Age at MRI"  # Age feature column.
SEX_COL           = "Sex"  # Sex feature column.
DIAGNOSIS_COL     = "Final pathologic diagnosis (WHO 2021)"  # Diagnosis label source.
CLASS_PREFIXES    = ["glioblastoma, idh-wildtype", "astrocytoma, idh-mutant", "oligodendroglioma, idh-mutant"]  # Diagnosis prefixes in class order.
CLASS_NAMES       = ["glioblastoma", "astrocytoma", "oligodendroglioma"]  # Display names in class order.

MODALITY_SUFFIXES = ["_T1.nii.gz", "_T1c.nii.gz", "_T2.nii.gz", "_FLAIR.nii.gz"]  # TODO: verify
MASK_SUFFIX       = "_tumor_segmentation.nii.gz"  # TODO: verify
MASK_CODES        = {"core": (1,), "edema": (2,), "enhancing": (4,)}  # TODO: verify

IMAGE_SIZE        = 96  # Resampled volume side length in voxels.
CROP_MARGIN       = 15  # Tumor crop margin in voxels.
N_MODALITIES      = 4  # Number of MRI channels.
N_REGIONS         = 3  # Number of segmentation channels.
N_CLASSES         = 3  # Number of subtype classes.
N_TABULAR         = 8  # Number of clinical and spatial features.
CENTROID_X_INDEX  = 2  # Centroid x position in the tabular vector.

SEED              = 42  # Random seed for splits and training.
TEST_FRACTION     = 0.15  # Fraction reserved for the held-out test set.
N_FOLDS           = 5  # Number of stratified CV folds.
BATCH_SIZE        = 4  # Patients per training batch.
ACCUM_STEPS       = 2  # Batches accumulated per optimizer update.
NUM_WORKERS       = 0  # DataLoader worker processes.
EPOCHS            = 60  # Maximum training epochs per fold.
WARMUP_EPOCHS     = 3  # Linear learning-rate warmup epochs.
PATIENCE          = 12  # Epochs without AUROC improvement before stopping.
LEARNING_RATE     = 1e-4  # AdamW learning rate.
WEIGHT_DECAY      = 1e-2  # AdamW weight decay.
