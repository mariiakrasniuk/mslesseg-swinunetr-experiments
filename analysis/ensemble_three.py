"""Three-model (3-seed) ensembles for the cartesian recipe-r2 runs, from saved probability maps. CPU only.

p = (p_s1 + p_s2 + p_s3) / 3, thresholded at 0.5, same metrics as evaluate_lesions.py
(per-patient values; lesion F1 = per-patient mean, like every summary.csv). One ensemble per config,
so there is no seed spread; compare with the patient bootstrap / Wilcoxon instead.
Run name: <cfg>_ens3_s0 (the _s0 suffix keeps the cfg parsing of compare_configs.py working).

Usage: python analysis/ensemble_three.py --split val   (then threshold_sweep.py --probs_dir results/ens3_<split>/probs)
"""
import argparse, csv, glob, os, sys
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lesion_metrics import lesion_metrics, soft_dice, surface_metrics, voxel_metrics  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["val", "test"])
ap.add_argument("--threshold", type=float, default=0.5)
ap.add_argument("--min_lesion_size", type=int, default=3)
ap.add_argument("--workers", type=int, default=16)
args = ap.parse_args()
S = args.split
SRC = {  # config -> probs dir holding its seeds 1-3 (all trained on cartesian, recipe r2)
    "baseline_r2": f"results/phaseB_{S}_all/probs",
    "baseline_r2_wavaugsym4": f"results/phaseB_{S}_all/probs",
    "detail_skip_plain_r2": f"results/exp7r2_{S}/probs",
    "detail_skip_db2_r2": f"results/exp7r2_{S}/probs",
    "detail_skip_haar_r2": f"results/exp7r2all_{S}/probs",
    "detail_skip_sym4_r2": f"results/exp7r2all_{S}/probs",
    "baseline_r2_msl": f"results/phaseCmsl_{S}/probs",
    "detail_skip_db2_r2_msl": f"results/phaseCmsl_{S}/probs",
    "baseline_r2_dbl": f"results/phaseC_{S}/probs",
    "detail_skip_db2_r2_dbl": f"results/phaseC_{S}/probs",
}
OUT = f"results/ens3_{S}"


def one(job):
    cfg, case = job
    zs = [np.load(os.path.join(SRC[cfg], f"{cfg}_s{k}", case)) for k in (1, 2, 3)]
    gt = zs[0]["gt"].astype(bool)
    assert all((z["gt"] == zs[0]["gt"]).all() for z in zs)
    p = sum(z["prob"].astype(np.float32) for z in zs) / 3.0
    run = f"{cfg}_ens3_s0"
    d = os.path.join(OUT, "probs", run)
    os.makedirs(d, exist_ok=True)
    p16 = p.astype(np.float16); p16[p < 0.01] = 0
    np.savez_compressed(os.path.join(d, case), prob=p16, gt=gt)
    pred = p > args.threshold
    row = {"run": run, "case": case[:-4], "soft_dice": soft_dice(p, gt)}
    row.update(voxel_metrics(pred, gt))
    row.update(surface_metrics(pred, gt, (1.0, 1.0, 1.0)))
    row.update(lesion_metrics(pred, gt, p, min_size=args.min_lesion_size, voxel_volume=1.0)[0])
    return row


jobs = [(cfg, os.path.basename(f)) for cfg in SRC
        for f in sorted(glob.glob(os.path.join(SRC[cfg], f"{cfg}_s1", "*.npz")))]
with Pool(args.workers) as pool:
    rows = pool.map(one, jobs)
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "per_patient.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summ = []
for r in sorted({x["run"] for x in rows}):
    rr = [x for x in rows if x["run"] == r]
    summ.append({"run": r, "n_cases": len(rr), **{k: float(np.nanmean([x[k] for x in rr]))
                 for k in ("dice", "lesion_f1", "lesion_recall", "lesion_precision", "n_fp_lesions", "hd95", "assd")}})
with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
for s in summ:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
