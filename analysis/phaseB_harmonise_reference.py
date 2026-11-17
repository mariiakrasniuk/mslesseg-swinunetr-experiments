"""Phase B: training reference for test-time wavelet harmonisation.

For every train+val FLAIR scan (P1-P53), the slice-axis (axis 2) detail ratio at levels 1-2
(wavelet_aug.axis_detail_ratios, the quantity the harmonisation acts on). The target is the
median over TRAINING scans (P1-P40). Writes results/phaseB/harmonise_reference_<wavelet>.json
and the per-scan CSV. Usage: python analysis/phaseB_harmonise_reference.py [wavelet]
"""
import csv, json, os, sys
from multiprocessing import Pool
import numpy as np
import nibabel as nib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wavelet_aug import axis_detail_ratios

WAV = sys.argv[1] if len(sys.argv) > 1 else "sym4"
META = "MSLesSeg_Dataset/info_dataset/patient_scanners_info/patient_scanners_info_FLAIR.csv"


def path(p, t):
    return f"MSLesSeg_Dataset/train/{p}/{t}/{p}_{t}_FLAIR.nii.gz"


def measure(row):
    x = nib.load(path(row["Patient"], row["Timepoint"])).get_fdata().astype(np.float32)
    b = x > 0
    x = np.where(b, (x - x[b].mean()) / x[b].std(), 0).astype(np.float32)
    r1, r2 = axis_detail_ratios(x, b, 2, WAV, levels=2)
    return dict(row, ratio_L1=r1, ratio_L2=r2)


if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(META), delimiter=";")
            if int(r["Patient"][1:]) <= 53 and os.path.exists(path(r["Patient"], r["Timepoint"]))]
    with Pool(16) as pool:
        res = pool.map(measure, rows)
    for r in res:
        r["split"] = "train" if int(r["Patient"][1:]) <= 40 else "val"
    os.makedirs("results/phaseB", exist_ok=True)
    with open(f"results/phaseB/harmonise_ratios_{WAV}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    tr = [r for r in res if r["split"] == "train"]
    target = [float(np.median([r["ratio_L1"] for r in tr])), float(np.median([r["ratio_L2"] for r in tr]))]
    json.dump(dict(wavelet=WAV, axis=2, target=target, n_train_scans=len(tr)),
              open(f"results/phaseB/harmonise_reference_{WAV}.json", "w"), indent=1)
    print(f"{WAV}: target (train median) L1={target[0]:.3f} L2={target[1]:.3f}  ({len(tr)} scans)")
    th = sorted({r["SliceThickness[mm]"] for r in res})
    for t in th:
        for s in ("train", "val"):
            g = [r for r in res if r["SliceThickness[mm]"] == t and r["split"] == s]
            if g:
                print(f"  {s:5s} {t:>5s} mm  n={len(g):2d}  L1 {np.median([r['ratio_L1'] for r in g]):.3f}"
                      f"  L2 {np.median([r['ratio_L2'] for r in g]):.3f}"
                      f"  above target: {sum(r['ratio_L1'] > target[0] for r in g)}")
