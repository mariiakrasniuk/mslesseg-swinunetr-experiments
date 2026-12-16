# Two-model control, all wavelet families (Haar / sym4 / db2 detail skip), recipe r2, 2026-11-19, CPU only

Same control as results/phaseCbin2 (db2 + baseline), extended to Haar and sym4 detail skip (all-families rule).
Two-model ensembles = plain average of seed k and seed k+1 (1+2, 2+3, 3+1); bin2m (needs MSL maps) not possible for
Haar/sym4 here. Script: analysis/ensemble_bin_pair.py --configs ...; results/phaseCbin2all_{val,test};
comparisons small_recall_bootstrap.csv, patient_metrics.csv. Binary single models trained on cartesian (exp7r2, exp7r2all).

Small-lesion recall at matched FP/case vs baseline two-model ensemble, diff [95% CI lower bound]:

| two-model ensemble | val @6 / 7 / 8 FP | test @6 / 7 / 8 FP | Dice val / test (p) | lesion F1 test (p) |
|---|---|---|---|---|
| Haar skip | +0.068 [0.030] / +0.065 [0.030] / +0.068 [0.019] | +0.042 [0.007] / +0.045 [0.013] / +0.047 [0.011] | 0.765 vs 0.756 (p=0.009) / 0.693 vs 0.699 (n.s.) | 0.715 vs 0.710 (n.s.) |
| db2 skip | +0.043 [0.004] / +0.050 [0.009] / +0.062 [0.006] | +0.035 [0.010] / +0.038 [0.008] / +0.039 [0.002] | 0.759 vs 0.756 / **0.704** vs 0.699 (n.s.) | **0.728** vs 0.710 (p=0.04) |
| sym4 skip | +0.031 / +0.027 / +0.022 (n.s.) | +0.037 [0.000] / +0.038 [0.007] / +0.039 [0.007] | 0.754 / 0.691 (p=0.085) | 0.713 (n.s.) |

- All three families beat the baseline at equal model count in small-lesion recall on TEST, CI > 0 at every FP level
  (sym4 @6 FP CI lower bound 0.000). On VAL: Haar (strongest) and db2 CI > 0; sym4 positive but n.s.
- Haar vs db2: small recall equal on test (+0.007, n.s.), Haar test Dice lower (0.693 vs 0.704, p=0.005).
- Only db2 also keeps / improves test Dice and lesion F1. Haar is best on val (Dice +0.009, p=0.009).
- Ensembling itself (two vs one model, same family) mainly removes FP (-1.7..-2.2 per case, p<0.001) and adds
  +0.004..+0.010 Dice; small recall at matched FP +0.00..+0.04, mostly n.s. (as for baseline: +0.017/+0.011/+0.004).

Verdict: the detail-skip small-lesion gain holds for all three wavelet families at equal model count (test, all CIs > 0).
db2 is the recommended family: same small-lesion gain with the best Dice / lesion F1; Haar strongest on val.
