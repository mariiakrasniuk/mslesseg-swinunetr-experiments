"""Validation-tuned thresholds for the MSL models (and references), applied to test. CPU only.

For every run, the thresholds chosen on validation by threshold_sweep.py (selected_thresholds.csv:
t_dice = max mean val Dice, t_f1 = max val lesion F1) are applied to the test sweep (sweep_per_case.csv,
all thresholds already computed). Reported per config (mean over seeds): test Dice at t_dice, lesion F1,
FP lesions per case and small-lesion recall at t_f1, plus the same at the fixed 0.5. Paired Wilcoxon over
test patients (seed-averaged) against baseline_r2, each config at its own val-chosen threshold.

Usage: python analysis/msl_val_threshold.py   ->  results/phaseCmsl/val_threshold.csv
"""
import os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

STEMS = ["phaseCmsl", "phaseCmsl_{s}_ens", "phaseCmslbin", "exp7r2", "phaseB_{s}_all"]   # {s} = split
CONFIGS = ["baseline_r2", "detail_skip_db2_r2", "baseline_r2_msl", "detail_skip_db2_r2_msl",
           "baseline_r2_msldbl", "detail_skip_db2_r2_msldbl",
           "baseline_r2_mslbin", "detail_skip_db2_r2_mslbin"]   # mslbin: MSL + binary model, [2] Eq. 3
REF = "baseline_r2"


def path(stem, split, f):
    d = stem.format(s=split) if "{s}" in stem else f"{stem}_{split}"
    return os.path.join("results", d, "sweep", f)


def load(split, f):
    return pd.concat([pd.read_csv(path(s, split, f)) for s in STEMS])


sel = load("val", "selected_thresholds.csv").drop_duplicates("run").set_index("run")
pc = load("test", "sweep_per_case.csv").drop_duplicates(["run", "case", "threshold"])
pc["cfg"] = pc.run.str.replace(r"_s\d+$", "", regex=True)
pc = pc[pc.cfg.isin(CONFIGS)]
p = pc.n_tp / pc.n_pred.where(pc.n_pred > 0)
r = pc.n_det / pc.n_gt.where(pc.n_gt > 0)
pc["lesion_f1"] = (2 * p * r / (p + r)).fillna(0.0)


def at(kind):
    """per-case rows of each run at its threshold: kind = 't_dice' | 't_f1' | 0.5"""
    if kind == 0.5:
        return pc[np.isclose(pc.threshold, 0.5)]
    t = pc.run.map(sel[kind])
    return pc[np.isclose(pc.threshold, t)]


rows, per_patient = [], {}
for kind in ("t_dice", "t_f1", 0.5):
    d = at(kind)
    for cfg, g in d.groupby("cfg"):
        runs = g.groupby("run")
        small = runs.det_small.sum() / runs.gt_small.sum()           # pooled per run
        rows.append(dict(threshold=str(kind), config=cfg, n_seeds=g.run.nunique(),
                         t=", ".join(f"{sel.loc[x, kind]:g}" if kind != 0.5 else "0.5" for x in sorted(g.run.unique())),
                         dice=runs.dice.mean().mean(), lesion_f1=runs.lesion_f1.mean().mean(),
                         fp_per_case=runs.n_fp.mean().mean(), recall_small=small.mean()))
        per_patient[(str(kind), cfg)] = g.groupby("case")[["dice", "lesion_f1", "n_fp"]].mean()

tab = pd.DataFrame(rows)
for (kind, cfg), q in per_patient.items():
    if cfg == REF:
        continue
    ref = per_patient[(kind, REF)]
    for met in ("dice", "lesion_f1", "n_fp"):
        diff = (q[met] - ref[met]).dropna()
        i = (tab.threshold == kind) & (tab.config == cfg)
        tab.loc[i, f"p_{met}"] = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0

order = {c: i for i, c in enumerate(CONFIGS)}
tab = tab.sort_values(["threshold", "config"], key=lambda s: s.map(order) if s.name == "config" else s)
os.makedirs("results/phaseCmsl", exist_ok=True)
tab.to_csv("results/phaseCmsl/val_threshold.csv", index=False)
pd.set_option("display.width", 250)
print(tab.round(4).to_string(index=False))
