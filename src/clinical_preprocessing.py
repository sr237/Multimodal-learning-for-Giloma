"""
clinical_preprocessing.py
========================
Build molecular subtype labels and basic clinical inputs from metadata.

Pipeline:
    1. Read the metadata CSV.
    2. Exclude follow-up rows and map diagnoses to subtype labels.
    3. Save the cleaned patient label table.

Usage:
    Set METADATA_CSV below, then run this module directly.
"""
import re
from pathlib import Path

import pandas as pd

# ── Local modules ──────────────────────────────────────────────────────────
from .config import (AGE_COL, CLASS_PREFIXES, DIAGNOSIS_COL, ID_COL, LABELS_CSV,
                     SEX_COL)


# ===========================================================================
# CONFIGURATION
# ===========================================================================
METADATA_CSV = Path(r"path/to/metadata.csv")  # TODO: set
OUTPUT_CSV   = LABELS_CSV  # Destination for generated patient labels.


def patient_key(name: str) -> int:
    """Extract numeric patient ID, ignoring differences in zero padding.

    Args:
        name: Metadata identifier or patient folder name.

    Returns:
        Numeric patient identifier.
    """
    match = re.search(r"PDGM-(\d+)", str(name), re.IGNORECASE)
    if match is None:
        raise ValueError(f"Could not find a PDGM numeric patient ID in {name!r}")
    return int(match.group(1))


def build_labels(metadata_path: Path, output_csv: Path = LABELS_CSV) -> pd.DataFrame:
    """Create a CSV with patient IDs, subtype labels, age, and encoded sex.

    Args:
        metadata_path: Source metadata CSV path.
        output_csv: Destination CSV path.

    Returns:
        DataFrame containing the retained patient labels and features.
    """
    metadata_path = Path(metadata_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    df = pd.read_csv(metadata_path)
    required = [ID_COL, AGE_COL, SEX_COL, DIAGNOSIS_COL]
    missing = [column for column in required if column not in df]
    if missing:
        raise KeyError(f"Missing metadata columns: {missing}")
    ids = df[ID_COL].fillna("").astype(str)
    df = df[~ids.str.contains("_FU", case=False, regex=False)].copy()
    diagnosis = df[DIAGNOSIS_COL].fillna("").astype(str).str.strip().str.lower()
    df["subtype"] = -1
    for label, prefix in enumerate(CLASS_PREFIXES):
        df.loc[diagnosis.str.startswith(prefix), "subtype"] = label
    excluded = df.loc[df.subtype < 0, DIAGNOSIS_COL].value_counts(dropna=False)
    print(f"[INFO] Excluded diagnoses:\n{excluded}")
    df = df[df.subtype >= 0].copy()
    out = pd.DataFrame({
        "Patient_ID": df[ID_COL].map(patient_key), "subtype": df["subtype"].astype(int),
        "age": pd.to_numeric(df[AGE_COL], errors="coerce"),
        "sex": df[SEX_COL].fillna("").astype(str).str.strip().str.upper().map({"F": 0, "M": 1}),
    })
    if out.Patient_ID.duplicated().any():
        raise ValueError("Duplicate patient IDs in metadata")
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    print(f"[INFO] Wrote {len(out)} subtype labels to {output_csv}")
    return out


# ===========================================================================
# MAIN
# ===========================================================================

def main() -> None:
    """Build labels using the paths in the configuration section.

    Returns:
        None.
    """
    build_labels(METADATA_CSV, OUTPUT_CSV)


if __name__ == "__main__":
    # =======================================================================
    # ENTRY POINT
    # =======================================================================
    main()
