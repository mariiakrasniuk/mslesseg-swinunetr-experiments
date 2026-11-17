# MSL + binary model combination ([2] Eq. 3 with the binary model in place of DBL), 2026-11-17, CPU only

p = 0.8 p_MSL + 0.2 p_bin on voxels the MSL model labels 'small', else p_bin. Pairs: same seed, same architecture
(baseline_r2_msl + baseline_r2; detail_skip_db2_r2_msl + detail_skip_db2_r2). `ensemble_msl_dbl.py --tag mslbin`.
Results: results/phaseCmslbin_{val,test}; comparisons: small_recall_bootstrap.csv, patient_metrics.csv; val-tuned
thresholds in results/phaseCmsl/val_threshold.csv.

| vs baseline r2 (3 seeds) | small recall @6/7/8 FP val [CI low] | test [CI low] | Dice val / test | FP/case @0.5 test |
|---|---|---|---|---|
| baseline + MSL/bin | +0.027/+0.082/+0.112 [-0.008/0.010/0.033] | +0.010/+0.049/+0.091 [-0.009/0.002/0.010] | +0.001 / +0.001 | 8.9 vs 7.2 |
| db2 skip + MSL/bin | +0.061/+0.091/+0.122 [0.018/0.034/0.044] | +0.063/+0.077/+0.093 [0.040/0.044/0.048] | +0.001 / +0.005 (p=0.07) | 8.8 vs 7.2 |

- db2 skip + MSL/bin: first model whose small-lesion gain at matched FP has CIs excluding 0 on BOTH splits, with no Dice loss
  (test 0.698 vs 0.693). vs db2 skip alone: test small recall +0.03..+0.06 (P >= 0.996), Dice equal.
- Unlike MSL alone, the combination keeps Dice (test 0.694 / 0.698 vs MSL-only 0.671 / 0.682).
- Wavelet share: db2 vs baseline within the combination is small (test @6 FP +0.053 P 0.94, @8 +0.001; val n.s.).
- Caveat: it combines TWO trained models. Control still needed: a 2-model seed ensemble of the binary models at matched FP.
