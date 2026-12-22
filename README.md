# Spatially Aware Multimodal Learning for Glioma Molecular Subtype Classification

[![Python](https://img.shields.io/badge/Python-3.x-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-ee4c2c)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-3D%20medical%20imaging-4b8bbe)](https://monai.io/)
[![Project status](https://img.shields.io/badge/status-research%20prototype-yellow)](#7-results)

Predict one of three configured glioma molecular subtype labels from a patient's T1, T1c, T2, and FLAIR MRI, tumor segmentation, age, and sex. A 3D ResNet-10 encodes MRI and optional tumor-region features; a small MLP encodes tabular and spatial features. Their representations are fused to produce subtype probabilities.

The repository includes stratified five-fold training, a held-out test evaluation, MRI-only and clinical-only ablations, and fold-ensemble inference. Dataset naming and segmentation assumptions remain marked for verification, and no model performance results are reported until the pipeline has been run on verified data.

## Model Architecture

```mermaid
flowchart LR
    MRI["MRI volume<br/>T1 · T1c · T2 · FLAIR"] --> MRI7["Concatenate 3 tumor mask channels<br/>7 × 96 × 96 × 96"]
    MASK["Tumor segmentation<br/>3 binary region channels"] --> MRI7
    MRI7 --> ENC["3D ResNet-10 encoder"]
    ENC --> FM["512-channel feature map"]
    FM --> GLOB["Global average pooling<br/>512 features"]
    FM --> POOL["Optional region-aware pooling<br/>3 × 512 features"]
    GLOB --> JOIN["Concatenate enabled branches"]
    POOL --> JOIN
    TAB["Tabular features<br/>age · sex · centroid · region volumes"] --> MLP["MLP<br/>8 → 32"]
    MLP --> JOIN
    JOIN --> HEAD["Classification head<br/>128 hidden units"]
    HEAD --> LOGITS["3 subtype logits"]
    LOGITS --> PROB["Softmax probabilities<br/>glioblastoma · astrocytoma · oligodendroglioma"]
```

`REGION_POOLING` controls the additional region-specific pooling vectors. The `MRI_ONLY` and `CLINICAL_ONLY` settings disable one branch. In the clinical-only run, the tabular vector still includes centroid and tumor-region volumes calculated from the segmentation.

## End-to-End Workflow

```mermaid
flowchart TD
    META["Metadata CSV"] --> LABELS["Build labels<br/>exclude _FU rows · map diagnosis prefixes"]
    LABELS --> JOIN["Match numeric patient IDs"]
    ROOT["MRI patient folders"] --> MRI["Load four modalities and segmentation"]
    MRI --> PRE["Canonical orientation · alignment check<br/>normalize · tumor crop · resize"]
    PRE --> CACHE["Cache 7-channel image and 6 spatial features"]
    CACHE --> JOIN
    JOIN --> RECORDS["Patient records<br/>label + age/sex + spatial features"]
    RECORDS --> SPLIT["Stratified holdout split<br/>15% test · 85% CV pool"]
    SPLIT --> CV["Stratified 5-fold cross-validation"]
    CV --> SCALE["Fit tabular scaler on fold training patients"]
    SCALE --> FIT["Train classifier<br/>weighted cross-entropy · early stopping"]
    FIT --> BEST["Save best fold checkpoint<br/>selected by validation macro AUROC"]
    BEST --> ENS["Average fold probabilities on holdout"]
    ENS --> METRICS["Metrics · bootstrap intervals<br/>test predictions"]
    BEST --> INF["Inference for configured patient"]
    PRE --> INF
    INF --> PRED["Apply each fold scaler and model<br/>average subtype probabilities"]
```

## Contents

1. [Problem Statement](#1-problem-statement)
2. [Clinical and Research Context](#2-clinical-and-research-context)
3. [Dataset Assumptions](#3-dataset-assumptions)
4. [Methodology](#4-methodology)
   - [Clinical Metadata Processing](#41-clinical-metadata-processing)
   - [MRI Preprocessing](#42-mri-preprocessing)
   - [Patient Features and Augmentation](#43-patient-features-and-augmentation)
5. [Model Architecture](#5-model-architecture)
6. [Training and Evaluation](#6-training-and-evaluation)
7. [Results](#7-results)
8. [Configuration](#8-configuration)
9. [Project Structure](#9-project-structure)
10. [How to Run](#10-how-to-run)
11. [Inference](#11-inference)

## 1. Problem Statement

Can a model combine structural MRI, tumor segmentation, and basic patient information to predict the molecular subtype of a glioma?

Given four MRI modalities, a tumor segmentation, age, and sex, the model predicts a probability distribution over three configured classes:

```text
P(subtype | T1, T1c, T2, FLAIR, tumor mask, age, sex)
```

The configured classes are glioblastoma, astrocytoma, and oligodendroglioma. The model returns one probability per class; the probabilities sum to one. This is a single-patient classification pipeline. It does not model scan sequences or predict progression timing.

## 2. Clinical and Research Context

Glioma subtype classification depends on pathological and molecular assessment. This repository explores an imaging-based machine learning workflow that combines MRI morphology and tumor-region information with a small set of tabular patient features.

The MRI stream receives four image modalities and three binary segmentation channels. The segmentation channels identify configured tumor regions and allow the model to pool learned features within those regions. The tabular stream contains age, sex, tumor centroid, and region-volume features.

This code is a research implementation. Its label definitions, input assumptions, data coverage, and predictive performance must be checked on the intended dataset before making clinical or scientific claims.

### Intended distinction from the previous project

| Aspect | Current implementation |
|---|---|
| Prediction target | Three configured molecular subtype labels |
| MRI input | One set of four modalities per patient |
| Spatial representation | 3D CNN features with optional segmentation-region pooling |
| Tabular input | Age, sex, tumor centroid, and region volumes |
| Model output | Three raw logits, converted to probabilities at inference |
| Evaluation | Stratified cross-validation and a held-out test split |

## 3. Dataset Assumptions

The workflow is written against the following expected metadata and folder conventions. They were supplied as implementation assumptions and have not yet been validated against the real dataset.

| Item | Configured expectation |
|---|---|
| Metadata format | CSV |
| ID column | `ID` containing a `PDGM-<number>` identifier |
| Age column | `Age at MRI` |
| Sex column | `Sex`, encoded as `F` or `M` |
| Diagnosis column | `Final pathologic diagnosis (WHO 2021)` |
| MRI patient folder | Folder name matching `PDGM-<number>` or `PDGM-<number>_nifti` |
| MRI modalities | `_T1.nii.gz`, `_T1c.nii.gz`, `_T2.nii.gz`, `_FLAIR.nii.gz` |
| Segmentation file | `_tumor_segmentation.nii.gz` |
| Segmentation values | `1` core, `2` edema, `4` enhancing |

The exact metadata fields, diagnosis strings, file suffixes, segmentation codes, and image preprocessing assumptions remain marked `TODO: verify` in the source. Confirm them against the supplied data before training. In particular, the configured mask codes define three distinct regions and do not currently represent a fourth segmentation label.

## 4. Methodology

### 4.1 Clinical Metadata Processing

`src/clinical_preprocessing.py` builds a compact label table from the metadata CSV.

1. Read the CSV and confirm that the four configured metadata columns exist.
2. Exclude rows whose identifier contains `_FU`, treating them as follow-up records rather than separate patients.
3. Normalize diagnosis text and assign subtype IDs by matching configured diagnosis prefixes.
4. Report and exclude diagnoses that do not match a configured prefix.
5. Parse the numeric patient identifier from `PDGM-<number>` so folder matching is not affected by zero padding.
6. Convert age to numeric and encode sex as `F=0`, `M=1`; unrecognized or missing values remain missing for later imputation.
7. Check for duplicate numeric patient IDs and write the resulting table to `outputs/labels.csv`.

The output columns are `Patient_ID`, `subtype`, `age`, and `sex`. No metadata-derived scaler is fitted at this stage.

### 4.2 MRI Preprocessing

`src/mri_preprocessing.py` loads one patient's volumes and creates a fixed-size tensor.

**File discovery and orientation.** Each configured suffix must match exactly one file in the patient folder. NIfTI data are converted to closest canonical orientation. Each modality must have the same shape and affine as the segmentation; a mismatch raises an error and the training record builder skips that patient.

**Intensity normalization.** Each MRI modality is z-scored over its nonzero voxels. Zero-valued voxels remain zero. The code uses nonzero values as a brain mask; whether this is appropriate depends on the real images and remains to be verified.

**Mask channels.** The segmentation is rounded to integer values and converted into three binary channels using the configured region codes. Region names and values are assumptions, not confirmed data facts.

**Tumor crop and resize.** The union of the configured regions determines a bounding box. A 15-voxel margin is added on each side where image bounds allow. The crop is padded to a cube and resized to `96 × 96 × 96`. MRI channels use trilinear interpolation; segmentation channels use nearest-neighbor interpolation.

**Spatial features.** Before cropping, the preprocessor calculates the normalized centroid coordinates of the union mask and the log-transformed voxel volume for each region. Together these produce six spatial features: three centroid coordinates and three region volumes.

The returned image has shape `(7, 96, 96, 96)`: four MRI channels followed by three mask channels. Patients with missing files, misaligned volumes, or an empty configured tumor mask are skipped by `build_records()` with a warning.

### 4.3 Patient Features and Augmentation

Each patient record combines the six spatial features with age and sex:

```text
[age, sex, centroid_x, centroid_y, centroid_z, region_volume_1, region_volume_2, region_volume_3]
```

The tabular scaler uses median imputation followed by standardization. It is fitted on each fold's training patients only, then saved with that fold's checkpoint.

Training augmentation applies a random left-right reflection with probability 0.5. It also perturbs MRI intensity using per-modality scaling, shifting, and Gaussian noise. The segmentation channels are unchanged. Validation and test records are not augmented.

## 5. Model Architecture

The model is a 3D multimodal classifier. MRI and tabular inputs are encoded separately, joined, and mapped to three subtype logits.

### 5.1 MRI Encoder and Region-Aware Pooling

The MRI input is processed by a MONAI 3D ResNet-10 with seven input channels. Its final feature map has 512 channels. With region pooling enabled, the model forms one global average-pooled vector and one pooled vector for each of the three mask regions. This produces four 512-dimensional MRI representations, or 2,048 dimensions total.

For each region, its mask is resized to the feature-map resolution with adaptive max pooling. Feature values inside that region are averaged. A region with no active voxels contributes a zero-valued pooled vector after division is clamped to at least one.

When `REGION_POOLING` is set to `False` in `train.py`, only the global 512-dimensional MRI representation is used.

### 5.2 Tabular Encoder

The eight standardized tabular values pass through:

```text
Linear(8 → 32) → ReLU → Dropout(0.3)
```

This creates a 32-dimensional patient feature representation.

### 5.3 Fusion and Classification Head

For the default multimodal model, MRI and tabular vectors are concatenated. With region pooling enabled, the input to the prediction head is 2,080 dimensions (2,048 MRI + 32 tabular). The head is:

```text
Linear(input → 128) → ReLU → Dropout(0.4) → Linear(128 → 3)
```

The final layer returns raw logits for the three configured classes. Cross-entropy trains these logits; softmax converts them into probabilities during evaluation and inference.

### 5.4 Ablation Modes

- **Multimodal:** MRI and tabular branches are both used.
- **MRI-only:** the MRI branch is used and the tabular branch is excluded.
- **Clinical-only:** the tabular branch is used and the MRI encoder is excluded. The current tabular vector still contains centroid and region-volume features derived from the segmentation, in addition to age and sex.

Each mode can be run with or without region pooling by changing the configuration constants in `train.py`. Note that the MRI-only and clinical-only ablations currently share the same preprocessing and patient-record construction, so MRI files and masks are still required to build the dataset and spatial features.

## 6. Training and Evaluation

### Data split

The pipeline first creates a stratified holdout split using the configured test fraction of 0.15. The remaining patients form a cross-validation pool. Five-fold stratified cross-validation is run on that pool, with each fold's validation predictions used to select its checkpoint.

The test set is evaluated with the ensemble of fold checkpoints after cross-validation. Test predictions and metrics are written to the output directory for the experiment.

### Optimization

- Loss: weighted cross-entropy, with class weights calculated from each fold's training labels.
- Optimizer: AdamW.
- Learning-rate schedule: linear warmup followed by cosine decay.
- Early stopping: stop after 12 epochs without validation macro-AUROC improvement.
- Gradient accumulation: two batches per optimizer update.
- Gradient clipping: maximum norm of 5.0.
- Mixed precision: enabled when CUDA is available.

### Metrics

The held-out test evaluation reports macro and per-class AUROC, balanced accuracy, macro F1, per-class recall, and a confusion matrix. Bootstrap percentile intervals are calculated for macro AUROC, balanced accuracy, and macro F1. Bootstrap samples missing one or more classes are skipped.

Stratified splitting and macro AUROC require sufficient representation of every class. The script checks a minimum class count before splitting; the realized split can still be too small for reliable conclusions, especially with a small dataset.

## 7. Results

No training or evaluation has been run for this implementation, so no performance results are reported. Populate this section only after running the pipeline against verified data and reviewing the generated split, metrics, and predictions.

## 8. Configuration

Core settings are defined in `src/config.py`.

| Parameter | Configured value | Purpose |
|---|---:|---|
| `IMAGE_SIZE` | 96 | Resampled spatial size per dimension |
| `CROP_MARGIN` | 15 | Margin around the tumor bounding box, in voxels |
| `N_MODALITIES` | 4 | Number of MRI channels |
| `N_REGIONS` | 3 | Number of segmentation channels |
| `N_TABULAR` | 8 | Age, sex, centroid, and region volumes |
| `TEST_FRACTION` | 0.15 | Held-out test fraction |
| `N_FOLDS` | 5 | Stratified cross-validation folds |
| `BATCH_SIZE` | 4 | Patients per batch |
| `ACCUM_STEPS` | 2 | Gradient accumulation steps |
| `EPOCHS` | 60 | Maximum epochs per fold |
| `WARMUP_EPOCHS` | 3 | Learning-rate warmup duration |
| `PATIENCE` | 12 | Early-stopping patience |
| `LEARNING_RATE` | `1e-4` | AdamW learning rate |
| `WEIGHT_DECAY` | `1e-2` | AdamW weight decay |
| `SEED` | 42 | Random seed |

## 9. Project Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── train.py
├── predict.py
└── src/
    ├── __init__.py
    ├── config.py
    ├── clinical_preprocessing.py
    ├── mri_preprocessing.py
    ├── dataset.py
    ├── model.py
    ├── engine.py
    └── metrics.py
```

At runtime, the workflow creates `cache/`, `checkpoints/`, and `outputs/`. Each training experiment stores its checkpoints and results in a separate named subdirectory. These generated directories are ignored by Git.

## 10. How to Run

### Prerequisites

Install the project dependencies:

```bash
pip install "torch>=2.3" "monai>=1.3" nibabel numpy pandas openpyxl scikit-learn tqdm
```

Before running, set `DATA_ROOT` and, when labels need to be built, `METADATA_CSV` in `train.py`. Set `METADATA_CSV` and optionally `OUTPUT_CSV` in `src/clinical_preprocessing.py` when running label generation directly. These paths are configuration values rather than command-line options.

### Step 1 — Build labels

```bash
python -m src.clinical_preprocessing
```

This writes the configured output CSV. Set its source and destination paths in the module's `CONFIGURATION` section.

### Step 2 — Train the multimodal model

```bash
python train.py
```

The command preprocesses and caches patients, creates the holdout and cross-validation splits, trains one model per fold, then evaluates the fold ensemble on the holdout set.

### Step 3 — Run ablations

To run an ablation, edit the configuration constants in `train.py`: set `MRI_ONLY = True` for MRI-only or `CLINICAL_ONLY = True` for clinical-only. Set `REGION_POOLING = False` to disable region pooling.

The experiment name includes the selected mode and pooling setting. Checkpoints and outputs from these configurations are stored separately.

## 11. Inference

Set `PATIENT_DIR`, `AGE`, `SEX`, and `EXPERIMENT` in `predict.py`, then run inference using the same MRI file conventions:

```bash
python predict.py
```

By default, inference loads the ensemble from `checkpoints/multimodal_region_pooling`. For an ablation, update `EXPERIMENT` to its corresponding directory, such as `mri-only_region_pooling`.

The command preprocesses the patient, applies each fold's saved tabular scaler, averages the fold softmax probabilities, and prints one probability per configured subtype. The prediction is dependent on the training labels and data conventions being correct; verify the remaining `TODO: verify` items before interpreting outputs.
