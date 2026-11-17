"""exp7r2: db2 detail skip vs plain skip vs baseline under recipe r2 (all trained here).

Originally: Replication of the db2 detail-skip small-recall lead (Phase A3) on seeds 4-6.

Same metric and bootstrap as analysis/phaseA3_bootstrap_small_recall.py: small-lesion recall at
6/7/8 FP lesions per case (FROC-interpolated per run, mean over seeds), paired patient bootstrap.
Reported for seeds 4-6 alone (the replication) and pooled with seeds 1-3 (results/exp7_*).
Also per-patient Dice / lesion F1 (seed-mean, Wilcoxon). Output: results/exp7rep/.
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
    d = pd.concat([pd.read_csv(f"results/{s}_{split}/sweep/sweep_per_case.csv") for s in stems])
    d["cfg"] = d.run.str.replace(r"_s\d+$", "", regex=True)
    return d



PAIRS = [("detail_skip_db2_r2", "detail_skip_plain_r2"), ("detail_skip_db2_r2", "baseline_r2"),
         ("detail_skip_plain_r2", "baseline_r2")]
STEMS = {"sweep": ["exp7r2_{s}", "phaseB_{s}_all"], "patient": ["exp7r2_{s}", "phaseB_{s}", "phaseB_{s}_b0"]}
rows, drows = [], []
for split in ("val", "test"):
    d = pd.concat([pd.read_csv(f"results/{x.format(s=split)}/sweep/sweep_per_case.csv") for x in STEMS["sweep"]])
    d["cfg"] = d.run.str.replace(r"_s\d+$", "", regex=True)
    p = pd.concat([pd.read_csv(f"results/{x.format(s=split)}/per_patient.csv") for x in STEMS["patient"]])
    p["cfg"] = p.run.str.replace(r"_s\d+$", "", regex=True)
    for M, R in PAIRS:
        cm, am = cube(d, M); cr, ar = cube(d, R)
        assert cm == cr
        n = len(cm); full = np.arange(n)
        boots = [rng.integers(0, n, n) for _ in range(N_BOOT)]
        for lvl in LEVELS:
            diffs = np.array([recall_at(am, b, lvl) - recall_at(ar, b, lvl) for b in boots])
            ok = diffs[~np.isnan(diffs)]
            rows.append(dict(split=split, method=M, ref=R, fp=lvl, m=recall_at(am, full, lvl),
                             r=recall_at(ar, full, lvl), diff=recall_at(am, full, lvl) - recall_at(ar, full, lvl),
                             ci_lo=np.percentile(ok, 2.5), ci_hi=np.percentile(ok, 97.5), p_gt0=(ok > 0).mean()))
        for met in ("dice", "lesion_f1", "lesion_recall", "n_fp_lesions"):
            q = p[p.cfg.isin([M, R])].groupby(["cfg", "case"])[met].mean().unstack(0)
            df = (q[M] - q[R]).to_numpy()
            drows.append(dict(split=split, method=M, ref=R, metric=met, m=q[M].mean(), r=q[R].mean(),
                              diff=df.mean(), wilcoxon_p=wilcoxon(df).pvalue, better=int((df > 0).sum()), n=len(df)))
    print(split, p[p.cfg.str.contains("r2") & ~p.cfg.str.contains("wavaug")].groupby("run")[["dice", "lesion_f1", "n_fp_lesions"]].mean().round(4).to_string(), sep="\n")
os.makedirs("results/exp7r2", exist_ok=True)
a, b = pd.DataFrame(rows), pd.DataFrame(drows)
a.to_csv("results/exp7r2/small_recall_bootstrap.csv", index=False)
b.to_csv("results/exp7r2/patient_metrics.csv", index=False)
pd.set_option("display.width", 220)
print(a.round(3).to_string(index=False)); print(); print(b.round(4).to_string(index=False))
