# Two-model control for the MSL + binary combination, 2026-11-17, CPU only

Question: is the MSL/bin gain just "two models beat one"? Controls use two BINARY models of the same config
(seed k + seed k+1: 1+2, 2+3, 3+1), so every compared method uses two trained models.
- bin2  : plain average p = (p_k + p_k+1)/2
- bin2m : Eq. 3 form with p_MSL replaced by the other binary model (0.8 p_k+1 + 0.2 p_k on voxels the seed-k MSL
          model labels small, else p_k): same voxels touched as MSL/bin, isolates the MSL probabilities.
Script: analysis/ensemble_bin_pair.py; results/phaseCbin2_{val,test}; comparisons small_recall_bootstrap.csv,
patient_metrics.csv. Small-lesion recall at matched FP/case, paired patient bootstrap (2000).

| comparison | small recall @6/7/8 FP val [CI low] | test [CI low] | Dice test |
|---|---|---|---|
| baseline bin2 vs baseline (1 model) | +0.011/-0.010/-0.018 [<0] | +0.017/+0.011/+0.004 [0.000/<0/<0] | 0.699 vs 0.693 (p=0.02) |
| **db2 bin2 vs baseline bin2** (wavelet, 2 vs 2 models) | +0.043/+0.050/+0.062 [0.003/0.008/0.005] | +0.035/+0.038/+0.039 [0.009/0.008/0.001] | 0.704 vs 0.699 (p=0.20) |
| db2 bin2 vs baseline (1 model) | +0.054/+0.040/+0.044 [0.007/0.006/0.003] | +0.052/+0.048/+0.043 [0.022/0.015/0.005] | 0.704 vs 0.693 (p=0.03) |
| db2 MSL/bin vs db2 bin2 | +0.008/+0.051/+0.077 [<0/<0/0.014] | +0.011/+0.029/+0.050 [<0/<0/0.002] | 0.698 vs 0.704 (p=0.046) |
| db2 MSL/bin vs db2 bin2m | +0.007/+0.019/+0.076 [<0/<0/0.008] | +0.032/+0.049/+0.058 [0.008/0.014/0.018] | 0.698 vs 0.697 |

- Ensembling alone does NOT raise small-lesion recall at matched FP (baseline bin2 ~ baseline); it mainly cuts FP
  and adds ~+0.006 Dice.
- The wavelet (db2 detail skip) gain survives at equal model count: +0.04..+0.06 small recall, CIs > 0 on BOTH
  splits at all three FP levels; lesion F1 test 0.728 vs 0.710 (p=0.04). db2 bin2 is the best-Dice model so far (0.704).
- MSL adds on top only at the high-FP end (8 FP: +0.05 test, +0.08 val, CI > 0) and costs ~0.006 test Dice vs db2 bin2.
  Against bin2m (same voxels) MSL probabilities help on test at all FP levels, val only at 8 FP.
- Caveat: control pairs share models across "seeds" (1+2, 2+3, 3+1), so the three runs are not independent.
