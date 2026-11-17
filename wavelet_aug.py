"""Wavelet-domain slice-thickness augmentation and test-time harmonisation (Phase B).

Thicker slices remove fine detail along the slice axis (Phase A1: the sym4 level-1 detail
energy along axis 2 is 0.29 of the in-plane energy at 2 mm, 0.095 at 3 mm, 0.05 at 4 mm).
Both tools below act on exactly that quantity: a 1-D multi-level DWT along one axis, whose
detail coefficients at levels 1..L are multiplied by gains and transformed back.

* RandWaveletSliceDegradationd (training): random gains in [0, 1] along the slice axis,
  i.e. simulate a thicker acquisition. Applied to the image only, never the label.
* harmonise (inference): attenuate the slice-axis detail of a scan that is sharper than
  the training data down to the training median (gains <= 1, never amplified).

With an orthogonal wavelet (haar, db2, sym4) the coefficient energy at a level scales by
gain**2 exactly, so the harmonised ratio hits the target up to boundary effects.
"""
from __future__ import annotations

import numpy as np
import pywt
import torch
from monai.transforms import MapTransform, RandomizableTransform
from scipy import ndimage

FAMILIES = ("haar", "db2", "sym4")
SLICE_AXIS = 2          # superior-inferior in the 1 mm MNI volumes (Phase A1)


def scale_axis_detail(x: np.ndarray, axis: int, gains, wavelet: str = "sym4") -> np.ndarray:
    """1-D DWT along `axis`, multiply the level-l detail by gains[l-1], invert.

    gains: sequence, gains[0] = finest level. Symmetric extension (no wrap-around at the
    crop border); the reconstruction is cropped back to the input length.
    """
    levels = len(gains)
    coeffs = pywt.wavedec(x, wavelet, mode="symmetric", level=levels, axis=axis)
    # coeffs = [cA_L, cD_L, ..., cD_1]
    for l, g in enumerate(gains, start=1):
        coeffs[-l] = coeffs[-l] * g
    y = pywt.waverec(coeffs, wavelet, mode="symmetric", axis=axis)
    return np.take(y, np.arange(x.shape[axis]), axis=axis).astype(x.dtype, copy=False)


def axis_detail_ratios(x: np.ndarray, brain: np.ndarray, axis: int = SLICE_AXIS,
                       wavelet: str = "sym4", levels: int = 2, erode: int = 6):
    """Per level: detail energy along `axis` / mean detail energy along the other axes,
    inside the eroded brain mask. Returns a list, finest level first."""
    inner = ndimage.binary_erosion(brain, iterations=erode) if erode else brain
    energy = {}
    for ax in range(3):
        coeffs = pywt.wavedec(x, wavelet, mode="symmetric", level=levels, axis=ax)
        e = []
        for l in range(1, levels + 1):
            d = coeffs[-l]
            n = d.shape[ax]
            # coefficient k sits at about voxel 2**l * k along `ax`
            idx = np.minimum(np.arange(n) * 2 ** l, x.shape[ax] - 1)
            m = np.take(inner, idx, axis=ax)
            e.append(float((d[m] ** 2).mean()) if m.any() else np.nan)
        energy[ax] = e
    others = [a for a in range(3) if a != axis]
    return [energy[axis][l] / np.mean([energy[a][l] for a in others]) for l in range(levels)]


def harmonise(x: np.ndarray, target, axis: int = SLICE_AXIS, wavelet: str = "sym4",
              brain: np.ndarray | None = None, iters: int = 3) -> tuple[np.ndarray, list]:
    """Attenuate slice-axis detail so each level's ratio is at most target[l].
    Returns (harmonised image, gains). Background (x == 0) stays 0."""
    if brain is None:
        brain = x != 0
    total = [1.0] * len(target)
    y = x
    for _ in range(iters):      # re-zeroing the background shifts the ratio a little: refine
        r = axis_detail_ratios(y, brain, axis, wavelet, levels=len(target))
        gains = [float(min(1.0, np.sqrt(t / ri))) if ri > 0 else 1.0 for t, ri in zip(target, r)]
        if all(g >= 0.99 for g in gains):
            break
        y = np.where(brain, scale_axis_detail(y, axis, gains, wavelet), 0).astype(x.dtype, copy=False)
        total = [a * g for a, g in zip(total, gains)]
    return y, total


class RandWaveletSliceDegradationd(RandomizableTransform, MapTransform):
    """Simulate a thicker slice acquisition by attenuating the wavelet detail along one axis.

    With probability `prob`: pick the slice axis (SLICE_AXIS with prob 1 - 2*other_axis_prob,
    each in-plane axis with other_axis_prob; one Phase A1 scan had its thick axis elsewhere),
    draw the finest-level gain g1 ~ U(0, 1) and the next levels' gains between the previous
    level's gain and 1 (coarser bands lose less), and apply them. Background stays 0.

    Flips run before this transform but don't change which axis is the slice axis.
    """

    def __init__(self, keys="image", wavelet: str = "sym4", prob: float = 0.5, levels: int = 2,
                 other_axis_prob: float = 0.05, allow_missing_keys: bool = False):
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        if wavelet not in FAMILIES:
            raise ValueError(f"wavelet must be one of {FAMILIES}")
        self.wavelet, self.levels, self.other_axis_prob = wavelet, levels, other_axis_prob

    def randomize(self, data=None):
        super().randomize(None)
        if not self._do_transform:
            return
        u = self.R.rand()
        p = self.other_axis_prob
        self._axis = 0 if u < p else 1 if u < 2 * p else SLICE_AXIS
        g = [self.R.uniform(0.0, 1.0)]
        for _ in range(self.levels - 1):
            g.append(self.R.uniform(g[-1], 1.0))
        self._gains = g

    def __call__(self, data):
        d = dict(data)
        self.randomize()
        if not self._do_transform:
            return d
        for key in self.key_iterator(d):
            img = d[key]
            is_t = isinstance(img, torch.Tensor)
            arr = np.asarray(img.detach().cpu() if is_t else img, dtype=np.float32)
            out = np.empty_like(arr)
            for c in range(arr.shape[0]):      # channel-first [C, D, H, W]
                x = arr[c]
                y = scale_axis_detail(x, self._axis, self._gains, self.wavelet)
                out[c] = np.where(x != 0, y, 0)
            if is_t:
                new = torch.as_tensor(out, dtype=img.dtype)
                d[key] = img.clone().copy_(new) if hasattr(img, "meta") else new
            else:
                d[key] = out
        return d
