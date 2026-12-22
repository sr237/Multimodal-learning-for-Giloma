"""
model.py
========
Define the 3D region-aware MRI encoder and clinical fusion classifier.

Pipeline:
    1. Encode MRI and segmentation channels with 3D ResNet-10.
    2. Pool global and optional region-specific MRI features.
    3. Fuse MRI and tabular features and return subtype logits.

Usage:
    Instantiate SubtypeNet from the training or inference workflow.
"""
from torch import nn
import torch.nn.functional as F
from monai.networks.nets import resnet10

# ── Local modules ──────────────────────────────────────────────────────────
from .config import N_CLASSES, N_MODALITIES, N_REGIONS, N_TABULAR


# ===========================================================================
# MODEL
# ===========================================================================

class SubtypeNet(nn.Module):
    """3D ResNet-10 classifier with region-aware pooling and tabular fusion.

    Args:
        region_pooling: Whether to pool MRI features within each tumor region.
        mri_only: Whether to exclude tabular features.
        clinical_only: Whether to exclude the MRI encoder branch.

    Returns:
        None.
    """
    def __init__(
        self,
        region_pooling: bool = True,
        mri_only: bool = False,
        clinical_only: bool = False,
    ):
        """Initialize the selected MRI and tabular classifier branches.

        Args:
            region_pooling: Enable tumor-region pooling.
            mri_only: Use MRI features without tabular features.
            clinical_only: Use tabular features without MRI features.

        Returns:
            None.
        """
        super().__init__()
        if mri_only and clinical_only:
            raise ValueError("mri_only and clinical_only cannot both be enabled")
        self.region_pooling = region_pooling
        self.mri_only, self.clinical_only = mri_only, clinical_only
        self.encoder = resnet10(spatial_dims=3, n_input_channels=N_MODALITIES + N_REGIONS,
                                conv1_t_stride=2, no_max_pool=True, feed_forward=False)
        self.tabular = nn.Sequential(nn.Linear(N_TABULAR, 32), nn.ReLU(), nn.Dropout(0.3))
        pools = 1 + (N_REGIONS if region_pooling else 0)
        feature_size = 512 * pools if not clinical_only else 0
        clinical_size = 32 if not mri_only else 0
        self.head = nn.Sequential(nn.Linear(feature_size + clinical_size, 128), nn.ReLU(),
                                  nn.Dropout(0.4), nn.Linear(128, N_CLASSES))

    def _feature_map(self, x):
        """Run the ResNet convolutional stages without global pooling.

        Args:
            x: Batched seven-channel MRI tensor.

        Returns:
            Spatial feature map from the final ResNet stage.
        """
        e = self.encoder
        x = e.act(e.bn1(e.conv1(x)))
        return e.layer4(e.layer3(e.layer2(e.layer1(x))))

    def forward(self, image, tabular):
        """Compute raw subtype logits for a batch.

        Args:
            image: Batched MRI and tumor-mask tensor.
            tabular: Batched standardized tabular feature tensor.

        Returns:
            Three-class raw logits for each patient.
        """
        pooled = []
        if not self.clinical_only:
            features = self._feature_map(image)
            pooled.append(features.mean(dim=(2, 3, 4)))
            if self.region_pooling:
                masks = F.adaptive_max_pool3d(image[:, N_MODALITIES:], features.shape[2:])
                for i in range(N_REGIONS):
                    mask = masks[:, i:i + 1]
                    area = mask.sum(dim=(2, 3, 4)).clamp(min=1)
                    pooled.append((features * mask).sum(dim=(2, 3, 4)) / area)
        if not self.mri_only:
            pooled.append(self.tabular(tabular))
        return self.head(torch.cat(pooled, dim=1))
