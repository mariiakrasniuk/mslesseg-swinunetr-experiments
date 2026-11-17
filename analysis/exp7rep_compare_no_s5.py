"""Replication of the db2 detail-skip small-recall lead (Phase A3) on seeds 4-6.

Same metric and bootstrap as analysis/phaseA3_bootstrap_small_recall.py: small-lesion recall at
6/7/8 FP lesions per case (FROC-interpolated per run, mean over seeds), paired patient bootstrap.
Reported for seeds 4-6 alone (the replication) and pooled with seeds 1-3 (results/exp7_*).
Also per-patient Dice / lesion F1 (seed-mean, Wilcoxon). Output: results/exp7rep/no_s5_.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

# same functions as analysis/phaseA3_bootstrap_small_recall.py
def cube(d, cfg):
    """-> runs, cases, thresholds, array [run, case, thr, (det_small, gt_small, n_fp)]"""
    d = d[d.cfg == cfg]
    runs, cases, thrs = sorted(d.run.unique()), sorted(d.case.unique()), sorted(d.threshold.unique())
    a = np.full((len(runs), len(cases), len(thrs), 3), np.nan)
    ri = {r: i for i, r in enumerate(runs)}; ci = {c: i for i, c in enumerate(cases)}
    ti = {t: i for i, t in enumerate(thrs)}
    for r in d.itertuples():
        a[ri[r.run], ci[r.case], ti[r.threshold]] = (r.det_small, r.gt_small, r.n_fp)
    return cases, a


def recall_at(a, idx, lvl):
    """a: [run, case, thr, 3]; idx: case indices (bootstrap sample). Mean over runs."""
    s = a[:, idx].sum(axis=1)                      # [run, thr, 3]
    out = []
    for r in range(s.shape[0]):
        rec = s[r, :, 0] / np.maximum(s[r, :, 1], 1)
        fp = s[r, :, 2] / len(idx)
        o = np.argsort(fp)
        fp, rec = fp[o], rec[o]
        out.append(np.interp(lvl, fp, rec) if fp.min() <= lvl <= fp.max() else np.nan)
    return np.nanmean(out) if not np.all(np.isnan(out)) else np.nan



N_BOOT, LEVELS = 2000, (6, 7, 8)
M, R = "detail_skip_db2", "detail_skip_plain"
rng = np.random.default_rng(0)


def sweep(stems, split):
    return _sweep(stems, split)[lambda d: ~d.run.str.endswith("_s5")]


def _sweep(stems, split):
    d = pd.concat([pd.read_csv(f"results/{s}_{split}/sweep/sweep_per_case.csv") for s in stems])
    d["cfg"] = d.run.str.replace(r"_s\d+$", "", regex=True)
    return d


rows, drows = [], []
for split in ("val", "test"):
    for label, stems in (("seeds 4-6", ["exp7rep"]), ("seeds 1-6", ["exp7", "exp7rep"])):
        d = sweep(stems, split)
        cm, am = cube(d, M); cr, ar = cube(d, R)
        assert cm == cr
        n = len(cm); full = np.arange(n)
        boots = [rng.integers(0, n, n) for _ in range(N_BOOT)]
        for lvl in LEVELS:
            diffs = np.array([recall_at(am, b, lvl) - recall_at(ar, b, lvl) for b in boots])
            ok = diffs[~np.isnan(diffs)]
            rows.append(dict(split=split, seeds=label, fp=lvl, db2=recall_at(am, full, lvl),
                             plain=recall_at(ar, full, lvl),
                             diff=recall_at(am, full, lvl) - recall_at(ar, full, lvl),
                             ci_lo=np.percentile(ok, 2.5), ci_hi=np.percentile(ok, 97.5),
                             p_gt0=(ok > 0).mean()))
        p = pd.concat([pd.read_csv(f"results/{s}_{split}/per_patient.csv") for s in stems])
        p = p[~p.run.str.endswith("_s5")]; p["cfg"] = p.run.str.replace(r"_s\d+$", "", regex=True)
        for met in ("dice", "lesion_f1", "lesion_recall", "n_fp_lesions"):
            q = p[p.cfg.isin([M, R])].groupby(["cfg", "case"])[met].mean().unstack(0)
            df = (q[M] - q[R]).to_numpy()
            drows.append(dict(split=split, seeds=label, metric=met, db2=q[M].mean(), plain=q[R].mean(),
                              diff=df.mean(), wilcoxon_p=wilcoxon(df).pvalue, db2_better=int((df > 0).sum()),
                              n=len(df)))
os.makedirs("results/exp7rep", exist_ok=True)
a, b = pd.DataFrame(rows), pd.DataFrame(drows)
a.to_csv("results/exp7rep/no_s5_small_recall_bootstrap.csv", index=False)
b.to_csv("results/exp7rep/no_s5_patient_metrics.csv", index=False)
pd.set_option("display.width", 200)
print(a.round(3).to_string(index=False)); print(); print(b.round(4).to_string(index=False))
