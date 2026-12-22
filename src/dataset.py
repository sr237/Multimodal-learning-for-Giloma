"""
dataset.py
==========
Dataset, train-fold tabular scaling, and MRI-aware augmentation.

Pipeline:
    1. Fit tabular imputation and scaling on training patients.
    2. Load cached images and transform each patient's tabular values.
    3. Apply optional training augmentation and return model inputs.

Usage:
    Import TabularScaler and GliomaDataset from the training workflow.
"""
import random

import numpy as np
import torch
from torch.utils.data import Dataset

# ── Local modules ──────────────────────────────────────────────────────────
from .config import CENTROID_X_INDEX, N_MODALITIES


# ===========================================================================
# TABULAR PREPROCESSING
# ===========================================================================


class TabularScaler:
    """Median imputation and standardisation fitted on training patients only.

    Args:
        median: Optional fitted median values.
        mean: Optional fitted feature means.
        std: Optional fitted feature standard deviations.
    """
    def __init__(self, median=None, mean=None, std=None):
        """Initialize the scaler with optional fitted values.

        Args:
            median: Optional imputation medians.
            mean: Optional feature means.
            std: Optional feature standard deviations.
        """
        self.median, self.mean, self.std = median, mean, std

    def fit(self, x: np.ndarray):
        """Fit medians and standardization values to a training matrix.

        Args:
            x: Two-dimensional matrix of raw tabular features.

        Returns:
            This fitted scaler.
        """
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("Scaler input must be a nonempty 2D array")
        with np.errstate(all="ignore"):
            median = np.nanmedian(x, axis=0)
        median = np.where(np.isfinite(median), median, 0.0)
        filled = np.where(np.isfinite(x), x, median)
        std = filled.std(axis=0)
        self.median, self.mean = median.tolist(), filled.mean(axis=0).tolist()
        self.std = np.where(std < 1e-8, 1.0, std).tolist()
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Impute and standardize a tabular feature matrix.

        Args:
            x: Matrix or vector of raw tabular values.

        Returns:
            Float32 standardized values.
        """
        if self.median is None or self.mean is None or self.std is None:
            raise ValueError("TabularScaler must be fitted before transform")
        median = np.asarray(self.median)
        filled = np.where(np.isfinite(x), x, median)
        return ((filled - np.asarray(self.mean)) / np.asarray(self.std)).astype(np.float32)


# ===========================================================================
# DATA AUGMENTATION
# ===========================================================================

def augment(image: torch.Tensor, tabular: np.ndarray):
    """Apply left/right reflection and modest MRI intensity perturbations.

    Args:
        image: MRI and mask tensor with channels first.
        tabular: Raw tabular feature vector.

    Returns:
        Augmented image and copied tabular vector.
    """
    tabular = tabular.copy()
    if random.random() < 0.5:
        image = image.flip(1)
        tabular[CENTROID_X_INDEX] = 1.0 - tabular[CENTROID_X_INDEX]
    mri, mask = image[:N_MODALITIES], image[N_MODALITIES:]
    brain = mri != 0
    scale = 1 + 0.1 * (2 * torch.rand(N_MODALITIES, 1, 1, 1) - 1)
    shift = 0.1 * (2 * torch.rand(N_MODALITIES, 1, 1, 1) - 1)
    mri = (mri * scale + shift + 0.02 * torch.randn_like(mri)) * brain
    return torch.cat([mri, mask]), tabular


class GliomaDataset(Dataset):
    """Load cached patient images and transform their tabular features.

    Args:
        records: Patient records with cache paths, tabular vectors, and labels.
        scaler: Fitted fold-specific tabular scaler.
        augment_data: Whether to apply training-time augmentation.

    Returns:
        None.
    """
    def __init__(self, records, scaler, augment_data=False):
        """Store records and dataset processing options.

        Args:
            records: Patient records to load.
            scaler: Fitted tabular scaler.
            augment_data: Whether to augment loaded training images.

        Returns:
            None.
        """
        self.records, self.scaler, self.augment_data = records, scaler, augment_data

    def __len__(self):
        """Return the number of patient records.

        Returns:
            Number of records.
        """
        return len(self.records)

    def __getitem__(self, i):
        """Load and transform one patient record.

        Args:
            i: Record index.

        Returns:
            Image tensor, standardized tabular tensor, and class label.
        """
        record = self.records[i]
        image = torch.from_numpy(np.load(record["cache_path"]).astype(np.float32))
        tabular = record["tabular"].copy()
        if self.augment_data:
            image, tabular = augment(image, tabular)
        return image, torch.from_numpy(self.scaler.transform(tabular)), int(record["label"])
