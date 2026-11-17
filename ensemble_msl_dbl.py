"""MSL + DBL ensemble of Shang et al., Pattern Recognit. Lett. 2025 ([2] Eq. 3), CPU only.

For voxels the MSL model assigns to the 'small' class, p = lam * p_MSL + (1 - lam) * p_DBL;
everywhere else p = p_DBL. lam = 0.8 as in [2]. (The paper decides 'classified as small by MSL'
per lesion; here it is per voxel via the MSL argmax, which is the same for the voxels of a lesion
the MSL model labels small throughout.)

Inputs: probability maps saved by `evaluate_lesions.py --save_probs` for an MSL run and a DBL run
(the MSL maps carry `msl_cls`). Output: a probs dir per ensemble run (for threshold_sweep.py) plus
per_patient.csv / summary.csv at the given threshold, with the same metrics as evaluate_lesions.py.

Usage:
  python ensemble_msl_dbl.py --probs_dir results/X_val/probs \
      --pairs baseline_r2_msl_s1:baseline_r2_dbl_s1 ... --out_dir results/X_val_ens
  Ensemble run name = MSL run name with '_msl' replaced by '_msldbl'.
"""
import argparse, csv, os, glob
from multiprocessing import Pool
import numpy as np
from lesion_metrics import lesion_metrics, soft_dice, surface_metrics, voxel_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--probs_dir", required=True)
ap.add_argument("--pairs", nargs="+", required=True, help="msl_run:dbl_run")
ap.add_argument("--out_dir", required=True)
ap.add_argument("--lam", type=float, default=0.8)
ap.add_argument("--threshold", type=float, default=0.5)
ap.add_argument("--min_lesion_size", type=int, default=3)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--tag", default="msldbl",
                help="ensemble run name = MSL run name with '_msl' -> '_<tag>' (e.g. 'mslbin' when the "
                     "second model is the binary one instead of DBL)")
args = ap.parse_args()


def one(job):
    msl_run, dbl_run, ens_run, case = job
    a = np.load(os.path.join(args.probs_dir, msl_run, case))
    b = np.load(os.path.join(args.probs_dir, dbl_run, case))
    assert (a["gt"] == b["gt"]).all()
    pm, pd_, small = a["prob"].astype(np.float32), b["prob"].astype(np.float32), a["msl_cls"] == 1
    p = np.where(small, args.lam * pm + (1 - args.lam) * pd_, pd_)
    gt = a["gt"].astype(bool)
    d = os.path.join(args.out_dir, "probs", ens_run)
    os.makedirs(d, exist_ok=True)
    p16 = p.astype(np.float16); p16[p < 0.01] = 0
    np.savez_compressed(os.path.join(d, case), prob=p16, gt=gt)
    pred = p > args.threshold
    row = {"run": ens_run, "case": case[:-4], "soft_dice": soft_dice(p, gt)}
    row.update(voxel_metrics(pred, gt))
    row.update(surface_metrics(pred, gt, (1.0, 1.0, 1.0)))
    row.update(lesion_metrics(pred, gt, p, min_size=args.min_lesion_size, voxel_volume=1.0)[0])
    return row


jobs = []
for pair in args.pairs:
    msl_run, dbl_run = pair.split(":")
    ens = msl_run.replace("_msl", f"_{args.tag}")
    for f in sorted(glob.glob(os.path.join(args.probs_dir, msl_run, "*.npz"))):
        jobs.append((msl_run, dbl_run, ens, os.path.basename(f)))
with Pool(args.workers) as pool:
    rows = pool.map(one, jobs)
os.makedirs(args.out_dir, exist_ok=True)
with open(os.path.join(args.out_dir, "per_patient.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
runs = sorted({r["run"] for r in rows})
summ = []
for r in runs:
    rr = [x for x in rows if x["run"] == r]
    summ.append({"run": r, "n_cases": len(rr), **{k: float(np.nanmean([x[k] for x in rr]))
                 for k in ("dice", "lesion_f1", "lesion_recall", "lesion_precision", "n_fp_lesions", "hd95")}})
with open(os.path.join(args.out_dir, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
for s in summ:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
