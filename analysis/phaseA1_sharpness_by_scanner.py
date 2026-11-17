"""Phase A1: does slice thickness show up as missing fine detail along one axis?

For every train+val FLAIR scan (P1-P53, all timepoints; the test set is not used), take a
3-level sym4 DWT (periodization) of the brain-normalised image and measure the energy of the
single-axis detail bands ('daa' = detail along axis 0, 'ada' axis 1, 'aad' axis 2) inside an
eroded brain mask, so the skull-stripping edge does not dominate. Energies are relative to the
brain intensity variance. Output: per-scan CSV + summary per slice thickness.

Usage: python analysis/phaseA1_sharpness_by_scanner.py [wavelet]
"""
import os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import nibabel as nib
import pywt
from scipy import ndimage

WAVELET = sys.argv[1] if len(sys.argv) > 1 else "sym4"
LEVELS = 3
ERODE = 6
ROOT = "MSLesSeg_Dataset/train"
AXIS_KEYS = {"daa": 0, "ada": 1, "aad": 2}


def scan_path(p, t):
    return os.path.join(ROOT, p, t, f"{p}_{t}_FLAIR.nii.gz")


def measure(args):
    p, t = args
    x = nib.load(scan_path(p, t)).get_fdata().astype(np.float32)
    brain = x > 0
    mu, sd = x[brain].mean(), x[brain].std()
    x = np.where(brain, (x - mu) / sd, 0).astype(np.float32)
    inner = ndimage.binary_erosion(brain, iterations=ERODE)
    coeffs = pywt.wavedecn(x, WAVELET, mode="periodization", level=LEVELS)
    out = {"Patient": p, "Timepoint": t}
    # coeffs[1] is the coarsest detail level (= LEVELS), coeffs[-1] the finest (level 1)
    for i, det in enumerate(coeffs[1:]):
        lvl = LEVELS - i
        for key, ax in AXIS_KEYS.items():
            band = det[key]
            # brain mask at the band's resolution (coefficient k ~ voxel 2^lvl * k)
            m = inner[tuple(slice(0, band.shape[d] * 2 ** lvl, 2 ** lvl) for d in range(3))]
            m = m[: band.shape[0], : band.shape[1], : band.shape[2]]
            out[f"E_L{lvl}_ax{ax}"] = float((band[m] ** 2).mean())
    return out


if __name__ == "__main__":
    meta = pd.read_csv("MSLesSeg_Dataset/info_dataset/patient_scanners_info/"
                       "patient_scanners_info_FLAIR.csv", sep=";")
    meta["n"] = meta.Patient.str[1:].astype(int)
    meta = meta[meta.n <= 53].copy()
    meta = meta[[os.path.exists(scan_path(p, t)) for p, t in zip(meta.Patient, meta.Timepoint)]]
    with Pool(16) as pool:
        res = pd.DataFrame(pool.map(measure, list(zip(meta.Patient, meta.Timepoint))))
    d = meta.merge(res, on=["Patient", "Timepoint"])
    d["split"] = np.where(d.n <= 40, "train", "val")
    d["thickness"] = d["SliceThickness[mm]"]
    for lvl in range(1, LEVELS + 1):
        e = d[[f"E_L{lvl}_ax{a}" for a in range(3)]].to_numpy()
        for a in range(3):  # each axis relative to the mean of the other two
            others = [b for b in range(3) if b != a]
            d[f"ratio_L{lvl}_ax{a}"] = e[:, a] / e[:, others].mean(axis=1)
    os.makedirs("results/phaseA", exist_ok=True)
    d.to_csv(f"results/phaseA/A1_sharpness_per_scan_{WAVELET}.csv", index=False)
    cols = [f"E_L1_ax{a}" for a in range(3)] + [f"ratio_L{l}_ax{a}" for l in (1, 2) for a in range(3)]
    g = d.groupby(["thickness"])[cols].median().round(3)
    g.insert(0, "n_scans", d.groupby("thickness").size())
    g.to_csv(f"results/phaseA/A1_sharpness_by_thickness_{WAVELET}.csv")
    pd.set_option("display.width", 250)
    print(g.to_string())
    print("\nby scanner:")
    print(d.groupby(["SCANNER", "thickness"])[["ratio_L1_ax0", "ratio_L1_ax1", "ratio_L1_ax2"]]
          .median().round(3).assign(n=d.groupby(["SCANNER", "thickness"]).size()).to_string())
