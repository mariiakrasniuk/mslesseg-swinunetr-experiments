"""Phase B: sym4 wavelet slice augmentation (B1) vs baseline r2 (B0), both trained on this server.

Per split: per-patient metrics averaged over seeds 1-3, paired differences, Wilcoxon signed-rank,
patient bootstrap 95% CI. Small-lesion recall at matched FP via the threshold sweep (run first:
results/phaseB_<split>_all/sweep/). Usage: python analysis/phaseB_compare.py
"""
import os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

CFG = {"baseline_r2": "B0 baseline", "baseline_r2_wavaugsym4": "B1 sym4 aug"}
METRICS = ["dice", "lesion_f1", "lesion_recall", "lesion_precision", "n_fp_lesions", "hd95"]
rng = np.random.default_rng(0)
rows = []
for split in ("val", "test"):
    d = pd.concat([pd.read_csv(f"results/phaseB_{split}/per_patient.csv"),
                   pd.read_csv(f"results/phaseB_{split}_b0/per_patient.csv")])
    d["cfg"] = d.run.str.replace(r"_s\d+$", "", regex=True)
    d = d[d.cfg.isin(CFG)]
    print(f"\n== {split}: runs {sorted(d.run.unique())}")
    for m in METRICS:
        p = d.groupby(["cfg", "case"])[m].mean().unstack(0)
        diff = (p["baseline_r2_wavaugsym4"] - p["baseline_r2"]).to_numpy()
        boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
        row = dict(split=split, metric=m, b0=p["baseline_r2"].mean(), b1=p["baseline_r2_wavaugsym4"].mean(),
                   diff=diff.mean(), ci_lo=np.percentile(boots, 2.5), ci_hi=np.percentile(boots, 97.5),
                   wilcoxon_p=wilcoxon(diff).pvalue if np.any(diff) else 1.0,
                   b1_better=int((diff > 0).sum()), n=len(diff))
        rows.append(row)
    # per-seed Dice
    print(d.groupby("run")[["dice", "lesion_f1", "n_fp_lesions"]].mean().round(4).to_string())
    sw = f"results/phaseB_{split}_all/sweep/recall_at_fp.csv"
    if os.path.exists(sw):
        print(pd.read_csv(sw).round(3).to_string(index=False))
out = pd.DataFrame(rows)
out.to_csv("results/phaseB/B1_vs_B0.csv", index=False)
pd.set_option("display.width", 200)
print("\n", out.round(4).to_string(index=False))
