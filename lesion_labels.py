"""Lesion-aware multi-class labels from Shang et al., Pattern Recognit. Lett. 2025 ([2]).

MSL (Multi-Size Labeling): each lesion (26-connected component) gets a class by its volume,
  MSLesSeg thresholds from [2] Eq. 7: 1 = small (< 40 mm^3), 2 = medium (40-103), 3 = large (>= 103).
DBL (Distance-Based Labeling): lesion voxels with Euclidean distance to the nearest background
  voxel <= 1 mm are 1 = boundary, the rest 2 = interior ([2] Eq. 8, two classes = their best).
Background is 0. Voxels are 1 mm isotropic after Spacingd, so voxels = mm^3 and distances in mm.

The network predicts softmax over (background + classes); the lesion probability is
1 - P(background) ([2]). Their MSL+DBL ensemble ([2] Eq. 3) is in ensemble_msl_dbl.py.
"""
from __future__ import annotations

import numpy as np
import torch
from monai.transforms import MapTransform
from scipy import ndimage

SCHEMES = {"binary": 1, "msl": 4, "dbl": 3}          # -> number of output channels
MSL_EDGES = (40.0, 103.0)
DBL_RADIUS = 1.0
_STRUCT26 = np.ones((3, 3, 3), bool)


def msl_labels(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask, structure=_STRUCT26)
    out = np.zeros(mask.shape, np.uint8)
    if n:
        sizes = np.bincount(lab.ravel())
        cls = np.where(sizes < MSL_EDGES[0], 1, np.where(sizes < MSL_EDGES[1], 2, 3)).astype(np.uint8)
        cls[0] = 0
        out = cls[lab]
    return out


def dbl_labels(mask: np.ndarray) -> np.ndarray:
    out = np.zeros(mask.shape, np.uint8)
    if mask.any():
        d = ndimage.distance_transform_edt(mask)
        out[mask] = np.where(d[mask] <= DBL_RADIUS, 1, 2)
    return out


class LesionClassLabeld(MapTransform):
    """Replace the binary label with MSL or DBL class indices (channel-first, [1, D, H, W])."""

    def __init__(self, scheme: str, keys="label"):
        super().__init__(keys)
        if scheme not in ("msl", "dbl"):
            raise ValueError(scheme)
        self.fn = msl_labels if scheme == "msl" else dbl_labels

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            lab = d[key]
            arr = np.asarray(lab.detach().cpu() if isinstance(lab, torch.Tensor) else lab)[0] > 0.5
            cls = torch.as_tensor(self.fn(arr)[None].astype(np.float32))
            d[key] = lab.clone().copy_(cls) if hasattr(lab, "meta") else cls
        return d


def lesion_prob(out: torch.Tensor, n_channels: int) -> torch.Tensor:
    """Network output -> lesion probability [B, 1, ...]. Works on logits (training) only via
    `logits=True`; here `out` is logits."""
    if n_channels == 1:
        return torch.sigmoid(out)
    return 1.0 - torch.softmax(out, dim=1)[:, :1]
