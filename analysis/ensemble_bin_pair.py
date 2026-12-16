"""Control for the MSL + binary combination: two BINARY models of the same config, no MSL. CPU only.

Question: is the MSL/bin gain just "two models are better than one"?
For seed k the partner is seed k+1 (1+2, 2+3, 3+1), so each control run uses two trained models,
exactly like an MSL/bin run.
  bin2  : p = (p_k + p_k+1) / 2 everywhere (plain 2-model ensemble; the strongest generic control)
  bin2m : the Eq. 3 form of the MSL/bin combination with p_MSL replaced by the other binary model:
          p = 0.8 p_k+1 + 0.2 p_k on voxels the seed-k MSL model labels small, else p_k.
          Same voxels touched as MSL/bin, so it isolates what the MSL probabilities add.
Outputs results/<out>_<split>/{probs/<run>, per_patient.csv, summary.csv}; run names <cfg>_bin2_s<k> etc.

Usage: python analysis/ensemble_bin_pair.py --split val --out phaseCbin2 --workers 8
       python analysis/ensemble_bin_pair.py --split val --out phaseCbin2all --configs detail_skip_haar_r2 detail_skip_sym4_r2
bin2m is produced only where the seed-k MSL probability map exists.
"""
import argparse, csv, glob, os, sys
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lesion_metrics import lesion_metrics, soft_dice, surface_metrics, voxel_metrics  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["val", "test"])
ap.add_argument("--out", default="phaseCbin2")
ap.add_argument("--lam", type=float, default=0.8)
ap.add_argument("--threshold", type=float, default=0.5)
ap.add_argument("--min_lesion_size", type=int, default=3)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--configs", nargs="+", default=["baseline_r2", "detail_skip_db2_r2"])
ap.add_argument("--bin_dir", default=None, help="one probs dir holding all binary runs (e.g. on the KTU server); "
                                               "default: the cartesian result dirs below")
ap.add_argument("--msl_dir", default=None, help="probs dir of the MSL runs (for bin2m); default results/phaseCmsl_<split>/probs")
args = ap.parse_args()
S = args.split
ALL = {"baseline_r2": f"results/phaseB_{S}_all/probs", "detail_skip_db2_r2": f"results/exp7r2_{S}/probs",
       "detail_skip_haar_r2": f"results/exp7r2all_{S}/probs", "detail_skip_sym4_r2": f"results/exp7r2all_{S}/probs",
       "detail_skip_plain_r2": f"results/exp7r2_{S}/probs"}
BIN = {c: (args.bin_dir or ALL[c]) for c in args.configs}
MSL = args.msl_dir or f"results/phaseCmsl_{S}/probs"
OUT = f"results/{args.out}_{S}"


def one(job):
    cfg, k, case = job
    kk = k % 3 + 1
    a = np.load(os.path.join(BIN[cfg], f"{cfg}_s{k}", case))
    b = np.load(os.path.join(BIN[cfg], f"{cfg}_s{kk}", case))
    assert (a["gt"] == b["gt"]).all()
    pa, pb = a["prob"].astype(np.float32), b["prob"].astype(np.float32)
    gt = a["gt"].astype(bool)
    variants = [("bin2", 0.5 * (pa + pb))]
    mf = os.path.join(MSL, f"{cfg}_msl_s{k}", case)
    if os.path.exists(mf):                     # bin2m needs the seed-k MSL map (not available for Haar/sym4 here)
        m = np.load(mf)
        assert (a["gt"] == m["gt"]).all()
        variants.append(("bin2m", np.where(m["msl_cls"] == 1, args.lam * pb + (1 - args.lam) * pa, pa)))
    rows = []
    for tag, p in variants:
        run = f"{cfg}_{tag}_s{k}"
        d = os.path.join(OUT, "probs", run)
        os.makedirs(d, exist_ok=True)
        p16 = p.astype(np.float16); p16[p < 0.01] = 0
        np.savez_compressed(os.path.join(d, case), prob=p16, gt=gt)
        pred = p > args.threshold
        row = {"run": run, "case": case[:-4], "soft_dice": soft_dice(p, gt)}
        row.update(voxel_metrics(pred, gt))
        row.update(surface_metrics(pred, gt, (1.0, 1.0, 1.0)))
        row.update(lesion_metrics(pred, gt, p, min_size=args.min_lesion_size, voxel_volume=1.0)[0])
        rows.append(row)
    return rows


jobs = [(cfg, k, os.path.basename(f)) for cfg in BIN for k in (1, 2, 3)
        for f in sorted(glob.glob(os.path.join(BIN[cfg], f"{cfg}_s{k}", "*.npz")))]
with Pool(args.workers) as pool:
    rows = [r for rr in pool.map(one, jobs) for r in rr]
with open(os.path.join(OUT, "per_patient.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summ = []
for r in sorted({x["run"] for x in rows}):
    rr = [x for x in rows if x["run"] == r]
    summ.append({"run": r, "n_cases": len(rr), **{k: float(np.nanmean([x[k] for x in rr]))
                 for k in ("dice", "lesion_f1", "lesion_recall", "lesion_precision", "n_fp_lesions", "hd95")}})
with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
for s in summ:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
