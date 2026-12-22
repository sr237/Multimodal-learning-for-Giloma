"""
mri_preprocessing.py
====================
Load, alignment-check, crop, and resample one patient's MRI and tumor mask.

Pipeline:
    1. Locate and load the configured MRI modalities and mask.
    2. Check volume alignment and derive tumor-region features.
    3. Crop, pad, and resize the image and return spatial features.

Usage:
    Import preprocess_patient() from the training or inference entry point.
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

# ── Local modules ──────────────────────────────────────────────────────────
from .config import (CROP_MARGIN, IMAGE_SIZE, MASK_CODES, MASK_SUFFIX,
                     MODALITY_SUFFIXES, N_MODALITIES)


# ===========================================================================
# MRI FILE HELPERS
# ===========================================================================


def find_file(patient_dir: Path, suffix: str) -> Path:
    """Find exactly one file with a case-insensitive suffix in a patient folder.

    Args:
        patient_dir: Folder containing patient imaging files.
        suffix: Required case-insensitive filename suffix.

    Returns:
        Path to the unique matching file.
    """
    matches = [p for p in Path(patient_dir).iterdir() if p.is_file() and p.name.lower().endswith(suffix.lower())]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one '{suffix}' in {patient_dir}, found {len(matches)}")
    return matches[0]


def load_volume(path: Path):
    """Load a NIfTI volume in closest canonical orientation (RAS).

    Args:
        path: NIfTI image path.

    Returns:
        Volume array, affine matrix, and three voxel spacings.
    """
    img = nib.as_closest_canonical(nib.load(str(path)))
    return img.get_fdata(dtype=np.float32), img.affine, img.header.get_zooms()[:3]


def normalise(volume: np.ndarray) -> np.ndarray:
    """Z-score nonzero voxels, retaining zeros as background.

    Args:
        volume: Three-dimensional MRI volume.

    Returns:
        Normalized float32 volume.
    """
    brain = volume != 0  # TODO: verify skull-stripped
    out = np.zeros_like(volume, dtype=np.float32)
    if brain.any():
        out[brain] = (volume[brain] - volume[brain].mean()) / (volume[brain].std() + 1e-8)
    return out


# ===========================================================================
# PATIENT PREPROCESSING
# ===========================================================================

def preprocess_patient(patient_dir: Path):
    """Return image tensor (7, 96, 96, 96) and spatial features (6,).

    Args:
        patient_dir: Folder containing one patient's MRI modalities and mask.

    Returns:
        Tuple containing the image tensor and six spatial features.
    """
    patient_dir = Path(patient_dir)
    if not patient_dir.is_dir():
        raise FileNotFoundError(f"Patient directory not found: {patient_dir}")
    seg, affine, zooms = load_volume(find_file(patient_dir, MASK_SUFFIX))
    images = []
    for suffix in MODALITY_SUFFIXES:
        vol, vol_affine, _ = load_volume(find_file(patient_dir, suffix))
        if vol.shape != seg.shape or not np.allclose(vol_affine, affine, atol=1e-3):
            raise ValueError(f"Misaligned volume: {patient_dir.name} {suffix}")
        images.append(normalise(vol))
    seg = np.rint(seg)
    regions = np.stack([np.isin(seg, codes) for codes in MASK_CODES.values()])
    coords = np.argwhere(regions.any(axis=0))
    if len(coords) == 0:
        raise ValueError(f"Empty tumour mask: {patient_dir.name}")
    centroid = coords.mean(axis=0) / np.array(seg.shape)
    volumes = np.log1p(regions.sum(axis=(1, 2, 3)) * np.prod(zooms))
    lo = np.maximum(coords.min(axis=0) - CROP_MARGIN, 0)
    hi = np.minimum(coords.max(axis=0) + CROP_MARGIN + 1, seg.shape)
    box = (slice(None),) + tuple(slice(a, b) for a, b in zip(lo, hi))
    data = np.concatenate([np.stack(images), regions.astype(np.float32)])[box]
    side = max(data.shape[1:])
    pad = [(0, 0)] + [((side - s) // 2, side - s - (side - s) // 2) for s in data.shape[1:]]
    data = torch.from_numpy(np.pad(data, pad).astype(np.float32))[None]
    size = (IMAGE_SIZE,) * 3
    mri = F.interpolate(data[:, :N_MODALITIES], size=size, mode="trilinear", align_corners=False)
    mask = F.interpolate(data[:, N_MODALITIES:], size=size, mode="nearest")
    image = torch.cat([mri, mask], dim=1)[0].numpy()
    spatial = np.concatenate([centroid, volumes]).astype(np.float32)
    return image, spatial
