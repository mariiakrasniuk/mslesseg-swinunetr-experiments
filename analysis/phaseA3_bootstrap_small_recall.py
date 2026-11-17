"""Phase A3: patient-level paired bootstrap CIs for small-lesion recall at matched FP.

Same metric as threshold_sweep.py: per run, pooled recall over cases at each threshold,
FROC-interpolated at a fixed number of FP lesions per case, then averaged over seeds.
Patients are resampled with replacement (same resample for both configs = paired).

Usage: python analysis/phaseA3_bootstrap_small_recall.py [n_boot]
"""
import os, sys
import numpy as np
import pandas as pd

N_BOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
LEVELS = (6, 7, 8)
COMPARISONS = [  # (results dir stem, method, reference)
    ("exp7", "detail_skip_db2", "detail_skip_plain"),
    ("exp7", "detail_skip_sym4", "detail_skip_plain"),
    ("exp7", "detail_skip_db2", "baseline"),
    ("exp7", "detail_skip_sym4", "baseline"),
    ("exp8", "baseline_r2_hf1db2", "baseline_r2"),
    ("exp8", "baseline_r2_hf1sym4", "baseline_r2"),
    ("exp8", "baseline_r2_hf1db2", "baseline_r2_hf1"),
    ("exp8", "baseline_r2_hf1sym4", "baseline_r2_hf1"),
]


def load(stem, split):
    p = f"results/{stem}_{split}/sweep/sweep_per_case.csv"
    d = pd.read_csv(p)
    d["cfg"] = d.run.str.replace(r"_s\d+$", "", regex=True)
    return d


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


rng = np.random.default_rng(0)
rows = []
for split in ("val", "test"):
    cache = {}
    for stem, m, ref in COMPARISONS:
        if stem not in cache:
            cache[stem] = load(stem, split)
        d = cache[stem]
        cm, am = cube(d, m); cr, ar = cube(d, ref)
        assert cm == cr, "case lists differ"
        n = len(cm); full = np.arange(n)
        boots = [rng.integers(0, n, n) for _ in range(N_BOOT)]
        for lvl in LEVELS:
            obs = recall_at(am, full, lvl) - recall_at(ar, full, lvl)
            diffs = np.array([recall_at(am, b, lvl) - recall_at(ar, b, lvl) for b in boots])
            ok = diffs[~np.isnan(diffs)]
            rows.append(dict(split=split, method=m, reference=ref, fp_level=lvl,
                             method_recall=recall_at(am, full, lvl), ref_recall=recall_at(ar, full, lvl),
                             diff=obs, ci_lo=np.percentile(ok, 2.5) if len(ok) else np.nan,
                             ci_hi=np.percentile(ok, 97.5) if len(ok) else np.nan,
                             p_gt0=(ok > 0).mean() if len(ok) else np.nan,
                             valid_boot=len(ok) / N_BOOT))
        print(f"done {split} {m} vs {ref}", flush=True)

out = pd.DataFrame(rows)
os.makedirs("results/phaseA", exist_ok=True)
out.to_csv("results/phaseA/A3_small_recall_bootstrap.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))
