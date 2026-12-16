"""All RP3 results tables, recomputed from the per-patient and threshold-sweep CSVs. CPU only.

For every experiment group (one server, one recipe, one seed set) and split:
  singles : per configuration, mean ± sd over seeds of the per-run values
            - threshold 0.5: Dice, lesion F1 / recall / precision (per-patient means), FP lesions per patient,
              HD95, ASSD, AVD; lesion recall by size (pooled over patients, from the sweep at threshold 0.5)
            - matched FP: small-lesion recall at 6 / 7 / 8 FP lesions per patient (FROC-interpolated per run;
              runs whose FROC does not reach the level are left out and counted in n_reach)
  compare : method vs reference
            - small-lesion recall at 6/7/8 FP: diff of the seed-mean, paired patient bootstrap (2000), 95% CI, P(diff>0)
              (identical to analysis/compare_configs.py; rng seeded per comparison, so CIs can differ from older
              SUMMARY.md files in the third decimal)
            - Dice, lesion F1, lesion recall, FP lesions/patient, HD95: per-patient seed-mean, paired Wilcoxon

Outputs: results/rp3/singles.csv, results/rp3/compare.csv, results/rp3/TABLES.md
Usage:   python analysis/rp3_tables.py
"""
import os, re, zlib
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

N_BOOT, LEVELS = 2000, (6, 7, 8)
OUT = "results/rp3"

# group id -> (title, server, recipe/labels, seeds, sources [(stem, run regex)], comparisons [(method, ref)])
G = {}
G["patch_embed"] = ("Wavelet patch embedding (Phase 0 retrain)", "earlier server (Sep 2026)", "r1, binary", "1-3",
    [("seeds_{s}", r".*")],
    [(c, "baseline") for c in ("wavelet_ml_haar_l2", "wavelet_ml_haar_l3", "wavelet_ml_db2_l2", "wavelet_ml_sym4_l1")])
G["skip_r1"] = ("Detail skip, recipe r1 (Exp 2 + Exp 7)", "earlier server (Oct 2026)", "r1, binary", "1-3",
    [("exp7_{s}", r".*")],
    [(c, "baseline") for c in ("detail_skip_plain", "detail_skip_haar", "detail_skip_db2", "detail_skip_sym4")]
    + [(c, "detail_skip_plain") for c in ("detail_skip_haar", "detail_skip_db2", "detail_skip_sym4")])
G["skip_r1_rep"] = ("Detail skip replication, recipe r1, seeds 4-6", "cartesian (Nov 2026)", "r1, binary", "4-6",
    [("exp7rep_{s}", r".*")], [("detail_skip_db2", "detail_skip_plain")])
G["skip_r1_pool"] = ("Detail skip, recipe r1, seeds 1-6 pooled (1-3 earlier server, 4-6 cartesian)", "mixed (both arms equally)",
    "r1, binary", "1-6", [("exp7_{s}", r"detail_skip_(db2|plain)_s"), ("exp7rep_{s}", r".*")],
    [("detail_skip_db2", "detail_skip_plain")])
G["skip_r2"] = ("Detail skip, recipe r2, all families", "cartesian", "r2, binary", "1-3",
    [("phaseB_{s}", r"baseline_r2_s"), ("phaseB_{s}_b0", r".*"), ("phaseB_{s}_all", r"baseline_r2_s"),
     ("exp7r2_{s}", r".*"), ("exp7r2all_{s}", r".*")],
    [(c, "baseline_r2") for c in ("detail_skip_plain_r2", "detail_skip_haar_r2", "detail_skip_db2_r2", "detail_skip_sym4_r2")]
    + [(c, "detail_skip_plain_r2") for c in ("detail_skip_haar_r2", "detail_skip_db2_r2", "detail_skip_sym4_r2")]
    + [("detail_skip_db2_r2", "detail_skip_haar_r2")])
G["skip_r2_bin2"] = ("Two-model ensembles (seed k + k+1, plain average), recipe r2", "cartesian", "r2, binary",
    "pairs 1+2, 2+3, 3+1",
    [("phaseCbin2_{s}", r".*_bin2_s"), ("phaseCbin2all_{s}", r".*"), ("phaseCbin2plain_{s}", r".*"),
     ("phaseB_{s}", r"baseline_r2_s"), ("phaseB_{s}_b0", r".*"), ("phaseB_{s}_all", r"baseline_r2_s"),
     ("exp7r2_{s}", r".*"), ("exp7r2all_{s}", r".*")],
    [(f"{c}_bin2", "baseline_r2_bin2") for c in ("detail_skip_plain_r2", "detail_skip_haar_r2", "detail_skip_db2_r2", "detail_skip_sym4_r2")]
    + [(f"{c}_bin2", "detail_skip_plain_r2_bin2") for c in ("detail_skip_haar_r2", "detail_skip_db2_r2", "detail_skip_sym4_r2")]
    + [(f"{c}_bin2", c) for c in ("baseline_r2", "detail_skip_plain_r2", "detail_skip_haar_r2", "detail_skip_db2_r2", "detail_skip_sym4_r2")]
    + [("detail_skip_db2_r2_bin2", "baseline_r2")])
G["skip_r2_ens3"] = ("Three-model ensembles (seeds 1+2+3, plain average), recipe r2", "cartesian", "r2", "one ensemble of 1-3",
    [("ens3_{s}", r".*"), ("phaseB_{s}", r"baseline_r2_s"), ("phaseB_{s}_b0", r".*"), ("phaseB_{s}_all", r"baseline_r2_s"),
     ("exp7r2_{s}", r".*"), ("exp7r2all_{s}", r".*")],
    [(f"{c}_ens3", "baseline_r2_ens3") for c in ("detail_skip_plain_r2", "detail_skip_haar_r2", "detail_skip_db2_r2", "detail_skip_sym4_r2",
                                                 "baseline_r2_msl", "detail_skip_db2_r2_msl", "baseline_r2_dbl", "detail_skip_db2_r2_dbl",
                                                 "baseline_r2_wavaugsym4")]
    + [(f"{c}_ens3", "detail_skip_plain_r2_ens3") for c in ("detail_skip_haar_r2", "detail_skip_db2_r2", "detail_skip_sym4_r2")]
    + [(f"{c}_ens3", c) for c in ("baseline_r2", "detail_skip_plain_r2", "detail_skip_haar_r2", "detail_skip_db2_r2", "detail_skip_sym4_r2")]
    + [("detail_skip_db2_r2_msl_ens3", "baseline_r2_msl_ens3")])
G["ktu_msl"] = ("Detail skip + multi-size labels (all families)", "KTU (3x A100)", "r2, MSL", "1-3",
    [("ktu_msl_{s}", r".*")],
    [(c, "baseline_r2_msl") for c in ("detail_skip_haar_r2_msl", "detail_skip_db2_r2_msl", "detail_skip_sym4_r2_msl")]
    + [("detail_skip_db2_r2_msl", "detail_skip_haar_r2_msl"), ("detail_skip_db2_r2_msl", "detail_skip_sym4_r2_msl")])
G["decoder"] = ("Wavelet-synthesis decoder (Exp 5 + Exp 6)", "earlier server (Oct 2026)", "r2, binary", "1-3",
    [("exp6_{s}", r".*")],
    [(c, "baseline_r2") for c in ("waveup_haar_r2", "waveup_haar_learn_r2", "waveup_db2_r2", "waveup_db2_learn_r2",
                                  "waveup_sym4_r2", "waveup_sym4_learn_r2", "waveup_rand_learn_r2")]
    + [(c, "waveup_rand_learn_r2") for c in ("waveup_haar_r2", "waveup_haar_learn_r2")]
    + [("waveup_haar_learn_r2", "waveup_haar_r2"), ("waveup_db2_learn_r2", "waveup_db2_r2"), ("waveup_sym4_learn_r2", "waveup_sym4_r2")])
G["decoder_rep"] = ("Wavelet decoder replication, seeds 4-6", "earlier server (Oct 2026)", "r2, binary", "4-6",
    [("exp5c_{s}", r".*_s[456]$")],
    [("waveup_haar_r2", "baseline_r2"), ("waveup_rand_learn_r2", "baseline_r2"), ("waveup_haar_r2", "waveup_rand_learn_r2")])
G["decoder_6"] = ("Wavelet decoder, seeds 1-6 pooled", "earlier server (Oct 2026)", "r2, binary", "1-6",
    [("exp5c_{s}", r".*")],
    [("waveup_haar_r2", "baseline_r2"), ("waveup_rand_learn_r2", "baseline_r2"), ("waveup_haar_r2", "waveup_rand_learn_r2")])
G["loss_r1"] = ("Loss functions, recipe r1 (Exp 3)", "earlier server (Oct 2026)", "r1, binary", "1-3",
    [("exp3_{s}", r".*")],
    [("baseline_dicebce", "baseline"), ("baseline_dicebce_hf1", "baseline"), ("baseline_dicebce_hf1", "baseline_dicebce")])
G["loss_r2"] = ("Wavelet HF loss, recipe r2 (Exp 4 + Exp 8)", "earlier server (Oct 2026)", "r2, binary", "1-3",
    [("exp8_{s}", r".*")],
    [(c, "baseline_r2") for c in ("baseline_r2_hf1", "baseline_r2_hf1db2", "baseline_r2_hf1sym4")]
    + [("baseline_r2_hf1db2", "baseline_r2_hf1"), ("baseline_r2_hf1sym4", "baseline_r2_hf1")])
G["recipe"] = ("Recipe r1 vs r2 (Exp 4)", "earlier server (Oct 2026)", "binary", "1-3",
    [("r2_{s}", r".*")], [("baseline_r2", "baseline")])
G["wavaug"] = ("Wavelet slice-thickness augmentation (Phase B)", "cartesian", "r2, binary", "1-3",
    [("phaseB_{s}", r".*"), ("phaseB_{s}_b0", r".*"), ("phaseB_{s}_all", r".*")],
    [("baseline_r2_wavaugsym4", "baseline_r2")])
G["msl"] = ("Multi-size labels (Phase C rerun)", "cartesian", "r2, MSL vs binary", "1-3",
    [("phaseCmsl_{s}", r".*"), ("phaseB_{s}", r"baseline_r2_s"), ("phaseB_{s}_b0", r".*"), ("phaseB_{s}_all", r"baseline_r2_s"),
     ("exp7r2_{s}", r"detail_skip_db2")],
    [("baseline_r2_msl", "baseline_r2"), ("detail_skip_db2_r2_msl", "baseline_r2_msl"),
     ("detail_skip_db2_r2_msl", "detail_skip_db2_r2"), ("detail_skip_db2_r2_msl", "baseline_r2")])
G["dbl"] = ("Distance-based labels (Phase C)", "cartesian", "r2, DBL vs binary", "1-3",
    [("phaseC_{s}", r".*_dbl_s"), ("phaseB_{s}", r"baseline_r2_s"), ("phaseB_{s}_b0", r".*"), ("phaseB_{s}_all", r"baseline_r2_s"),
     ("exp7r2_{s}", r"detail_skip_db2")],
    [("baseline_r2_dbl", "baseline_r2"), ("detail_skip_db2_r2_dbl", "detail_skip_db2_r2"),
     ("detail_skip_db2_r2_dbl", "baseline_r2_dbl"), ("detail_skip_db2_r2_dbl", "baseline_r2")])
G["combos"] = ("Two-model combinations: MSL+DBL, MSL+binary, controls", "cartesian", "r2", "1-3 (same-seed pairs; bin2/bin2m: k + k+1)",
    [("phaseCmsl_{s}_ens", r".*"), ("phaseCmslbin_{s}", r".*"), ("phaseCbin2_{s}", r".*"), ("phaseCmsl_{s}", r".*"),
     ("phaseB_{s}", r"baseline_r2_s"), ("phaseB_{s}_b0", r".*"), ("phaseB_{s}_all", r"baseline_r2_s"), ("exp7r2_{s}", r"detail_skip_db2")],
    [("baseline_r2_msldbl", "baseline_r2"), ("detail_skip_db2_r2_msldbl", "baseline_r2"),
     ("baseline_r2_msldbl", "baseline_r2_msl"), ("detail_skip_db2_r2_msldbl", "detail_skip_db2_r2_msl"),
     ("baseline_r2_mslbin", "baseline_r2"), ("detail_skip_db2_r2_mslbin", "baseline_r2"),
     ("detail_skip_db2_r2_mslbin", "baseline_r2_mslbin"), ("detail_skip_db2_r2_mslbin", "detail_skip_db2_r2"),
     ("baseline_r2_mslbin", "baseline_r2_bin2"), ("detail_skip_db2_r2_mslbin", "detail_skip_db2_r2_bin2"),
     ("baseline_r2_mslbin", "baseline_r2_bin2m"), ("detail_skip_db2_r2_mslbin", "detail_skip_db2_r2_bin2m"),
     ("detail_skip_db2_r2_mslbin", "baseline_r2_bin2"), ("detail_skip_db2_r2_mslbin", "detail_skip_db2_r2_msldbl")])

SINGLE_M = ["dice", "lesion_f1", "lesion_recall", "lesion_precision", "n_fp_lesions", "hd95", "assd", "avd"]
PAIR_M = ["dice", "lesion_f1", "lesion_recall", "n_fp_lesions", "hd95"]
cfg_of = lambda r: re.sub(r"_s\d+$", "", r)


def load(sources, split):
    P, W = [], []
    for stem, pat in sources:
        d = f"results/{stem.format(s=split)}"
        for fn, L in (("per_patient.csv", P), ("sweep/sweep_per_case.csv", W)):
            f = os.path.join(d, fn)
            if os.path.exists(f):
                x = pd.read_csv(f)
                L.append(x[x.run.str.contains(pat, regex=True)])
    p = pd.concat(P).drop_duplicates(["run", "case"])
    w = pd.concat(W).drop_duplicates(["run", "case", "threshold"])
    p["cfg"], w["cfg"] = p.run.map(cfg_of), w.run.map(cfg_of)
    return p, w


def cube(w, cfg):
    d = w[w.cfg == cfg]
    runs, cases, thrs = sorted(d.run.unique()), sorted(d.case.unique()), sorted(d.threshold.unique())
    a = np.full((len(runs), len(cases), len(thrs), 4), np.nan)
    ri = {r: i for i, r in enumerate(runs)}; ci = {c: i for i, c in enumerate(cases)}; ti = {t: i for i, t in enumerate(thrs)}
    for r in d.itertuples():
        a[ri[r.run], ci[r.case], ti[r.threshold]] = (r.det_small, r.gt_small, r.n_fp, r.n_det)
    return runs, cases, a


def per_run_at(a, idx, lvl, col=0, gtcol=1, ngt=None):
    """per run: recall (det col / gt col, pooled over idx) interpolated at FP/case = lvl; NaN if not reached."""
    s = a[:, idx].sum(axis=1)
    out = []
    for r in range(s.shape[0]):
        den = s[r, :, gtcol] if ngt is None else ngt[r]
        rec = s[r, :, col] / np.maximum(den, 1)
        fp = s[r, :, 2] / len(idx)
        o = np.argsort(fp, kind="stable")
        fp, rec = fp[o], rec[o]
        out.append(np.interp(lvl, fp, rec) if fp.min() <= lvl <= fp.max() else np.nan)
    return np.array(out)


def mean_runs(v):
    return np.nanmean(v) if not np.all(np.isnan(v)) else np.nan


def singles(p, w, split, gid):
    rows = []
    for cfg in sorted(p.cfg.unique()):
        pr = p[p.cfg == cfg].groupby("run")[SINGLE_M].mean()
        row = dict(group=gid, split=split, cfg=cfg, n_runs=len(pr))
        for m in SINGLE_M:
            row[m], row[m + "_sd"] = pr[m].mean(), (pr[m].std(ddof=1) if len(pr) > 1 else np.nan)
        if (w.cfg == cfg).any():
            w5 = w[(w.cfg == cfg) & (np.isclose(w.threshold, 0.5))].groupby("run")[
                ["det_small", "gt_small", "det_medium", "gt_medium", "det_large", "gt_large", "n_det", "n_gt"]].sum()
            for b in ("small", "medium", "large"):
                v = w5[f"det_{b}"] / w5[f"gt_{b}"]
                row[f"recall_{b}"], row[f"recall_{b}_sd"] = v.mean(), (v.std(ddof=1) if len(v) > 1 else np.nan)
            runs, cases, a = cube(w, cfg)
            full = np.arange(len(cases))
            for lvl in LEVELS:
                v = per_run_at(a, full, lvl)
                row[f"small@{lvl}"] = mean_runs(v)
                row[f"small@{lvl}_sd"] = np.nanstd(v, ddof=1) if np.sum(~np.isnan(v)) > 1 else np.nan
                row[f"n_reach@{lvl}"] = int(np.sum(~np.isnan(v)))
            # overall lesion recall at 7 FP: n_det / n_gt
            ng = w[w.cfg == cfg].groupby(["run", "threshold"]).n_gt.sum().groupby("run").first().reindex(runs).to_numpy()
            v = per_run_at(a, full, 7, col=3, ngt=ng)
            row["lesion_recall@7"] = mean_runs(v)
        rows.append(row)
    return rows


def compare(job):
    gid, split, M, R = job
    sources = G[gid][4]
    p, w = load(sources, split)
    rng = np.random.default_rng(zlib.crc32(f"{gid}|{split}|{M}|{R}".encode()))
    out = []
    _, cm, am = cube(w, M); _, cr, ar = cube(w, R)
    assert cm == cr, (M, R)
    n = len(cm); full = np.arange(n)
    boots = [rng.integers(0, n, n) for _ in range(N_BOOT)]
    for lvl in LEVELS:
        dm = np.array([mean_runs(per_run_at(am, b, lvl)) - mean_runs(per_run_at(ar, b, lvl)) for b in boots])
        ok = dm[~np.isnan(dm)]
        m, r = mean_runs(per_run_at(am, full, lvl)), mean_runs(per_run_at(ar, full, lvl))
        out.append(dict(group=gid, split=split, method=M, ref=R, metric=f"small@{lvl}", m=m, r=r, diff=m - r,
                        ci_lo=np.percentile(ok, 2.5) if len(ok) else np.nan, ci_hi=np.percentile(ok, 97.5) if len(ok) else np.nan,
                        p_gt0=(ok > 0).mean() if len(ok) else np.nan, p=np.nan, better=np.nan, n=n))
    for met in PAIR_M:
        q = p[p.cfg.isin([M, R])].groupby(["cfg", "case"])[met].mean().unstack(0).dropna()
        df = (q[M] - q[R]).to_numpy()
        pv = wilcoxon(df).pvalue if np.any(df != 0) else np.nan
        out.append(dict(group=gid, split=split, method=M, ref=R, metric=met, m=q[M].mean(), r=q[R].mean(), diff=df.mean(),
                        ci_lo=np.nan, ci_hi=np.nan, p_gt0=np.nan, p=pv, better=int((df > 0).sum()), n=len(df)))
    return out


def fmt(m, sd, d=3):
    if pd.isna(m):
        return "–"
    return f"{m:.{d}f} ± {sd:.{d}f}" if not pd.isna(sd) else f"{m:.{d}f}"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    S = []
    for gid, (_, _, _, _, src, _) in G.items():
        for split in ("val", "test"):
            p, w = load(src, split)
            S += singles(p, w, split, gid)
    S = pd.DataFrame(S); S.to_csv(f"{OUT}/singles.csv", index=False)
    jobs = [(gid, split, M, R) for gid, g in G.items() for split in ("val", "test") for M, R in g[5]]
    with Pool(24) as pool:
        C = pd.DataFrame([r for rr in pool.map(compare, jobs) for r in rr])
    C.to_csv(f"{OUT}/compare.csv", index=False)

    md = ["# RP3 results tables (generated by analysis/rp3_tables.py)", ""]
    for gid, (title, server, recipe, seeds, src, pairs) in G.items():
        md += [f"## {gid}: {title}", f"Server: {server} | recipe/labels: {recipe} | seeds: {seeds} | sources: "
               + ", ".join(f"`results/{s.format(s='<split>')}`" for s, _ in src), ""]
        for split in ("val", "test"):
            s = S[(S.group == gid) & (S.split == split)]
            md += [f"**{split}** (mean ± sd over runs; n = runs)", "",
                   "| config | n | Dice | lesion F1 | lesion recall | lesion prec. | FP/pt | HD95 | ASSD | small rec. @0.5 | med. rec. | large rec. | small @6 FP | small @7 FP | small @8 FP | reach 6/7/8 |",
                   "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for g in s.to_dict("records"):   # (itertuples renames columns such as 'small@6')
                md.append(f"| {g['cfg']} | {g['n_runs']} | " + " | ".join(
                    [fmt(g[m], g[m + '_sd']) for m in ("dice", "lesion_f1", "lesion_recall", "lesion_precision")]
                    + [fmt(g["n_fp_lesions"], g["n_fp_lesions_sd"], 2), fmt(g["hd95"], g["hd95_sd"], 1), fmt(g["assd"], g["assd_sd"], 2)]
                    + [fmt(g.get(f"recall_{b}"), g.get(f"recall_{b}_sd")) for b in ("small", "medium", "large")]
                    + [fmt(g.get(f"small@{l}"), g.get(f"small@{l}_sd")) for l in LEVELS]
                    + ["/".join(str(int(g.get(f"n_reach@{l}"))) if not pd.isna(g.get(f"n_reach@{l}")) else "–" for l in LEVELS)]) + " |")
            md.append("")
        md += ["**Comparisons** (small recall: diff [95% CI] P(>0); others: method vs ref, diff (Wilcoxon p), patients where method is HIGHER / n)", "",
               "| method vs ref | split | small @6 FP | small @7 FP | small @8 FP | Dice | lesion F1 | lesion recall | FP/pt | HD95 |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for M, R in pairs:
            for split in ("val", "test"):
                c = C[(C.group == gid) & (C.split == split) & (C.method == M) & (C.ref == R)].set_index("metric")
                cells = []
                for l in LEVELS:
                    x = c.loc[f"small@{l}"]
                    cells.append("–" if pd.isna(x["diff"]) else f"{x['diff']:+.3f} [{x.ci_lo:+.3f}, {x.ci_hi:+.3f}] {x.p_gt0:.2f}")
                for met in PAIR_M:
                    x = c.loc[met]
                    d = 2 if met in ("n_fp_lesions", "hd95") else 4
                    cells.append(f"{x['m']:.{d}f} vs {x['r']:.{d}f}, {x['diff']:+.{d}f} (p={x.p:.3g}) {int(x.better)}/{int(x.n)}")
                md.append(f"| {M} vs {R} | {split} | " + " | ".join(cells) + " |")
        md.append("")
    open(f"{OUT}/TABLES.md", "w").write("\n".join(md) + "\n")
    print(f"written {OUT}/singles.csv, compare.csv, TABLES.md; {len(S)} single rows, {len(C)} comparison rows")
