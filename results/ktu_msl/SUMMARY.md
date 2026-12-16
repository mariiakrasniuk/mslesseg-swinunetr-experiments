# KTU server: detail skip (Haar / sym4 / db2) + MSL labels vs baseline + MSL, recipe r2, 3 seeds, 2026-11-18

All 12 runs trained and evaluated on the KTU server (3x A100, torch 2.11, monai 1.6.1), so every comparison is
within one server. Inputs: results/ktu_msl_{val,test}. Script: analysis/compare_configs.py (stems ktu_msl_{s}).
Outputs: small_recall_bootstrap.csv, patient_metrics.csv. Small-lesion recall at matched FP/case, paired patient
bootstrap (2000).

| vs baseline + MSL | small recall @6/7/8 FP val [P>0] | test [P>0] | Dice val / test | lesion F1 test (p) |
|---|---|---|---|---|
| **db2 skip + MSL** | +0.044/+0.057/+0.052 [0.95/0.96/0.95] | +0.011/+0.066/+0.071 [0.81/0.94/0.99, @8 CI > 0] | 0.744 vs 0.741 / 0.682 vs 0.672 (p=0.12) | 0.698 vs 0.660 (p=0.0001) |
| Haar skip + MSL | +0.025/+0.026/+0.024 [0.86] | -0.017/+0.027/+0.021 [0.50/0.70/0.84] | 0.749 / 0.675 | 0.693 (p=0.0009) |
| sym4 skip + MSL | +0.018/+0.021/+0.027 [0.78-0.80] | -0.036/+0.001/+0.022 [0.29/0.52/0.75] | 0.741 / 0.675 | 0.684 (p=0.06) |
| Haar vs db2 (both + MSL) | -0.019/-0.031/-0.028 | -0.027/-0.038/-0.050 [@8 CI < 0] | 0.749 vs 0.744 / 0.675 vs 0.682 (p=0.009) | n.s. |

Per seed (test, small recall @7 FP): db2 0.462 / 0.459 / 0.436; baseline 0.421 / 0.352 / (s1 does not reach 7 FP).
Every db2 seed is above every baseline seed on test; on val db2 0.530 / 0.473 / 0.530 vs baseline 0.428 / 0.468 / 0.464.

Caveats
- baseline_r2_msl_s1 over-predicts (15.3 FP/case on test, 12.9 on val; its FROC never gets down to 8 FP on test).
  So the baseline matched-FP reference on test is seeds 2-3 (seed 2 only at 6 FP, which explains the negative @6
  values for Haar / sym4), and the FP-at-0.5 reduction (-3.0 to -3.6 per case) is mostly this one seed: without
  s1 the baseline has 10.3 FP/case on test vs db2 8.5, Haar 8.4, sym4 8.9.

Cross-server reproducibility (same configs trained on cartesian, results/phaseCmsl):
- Test Dice almost identical: baseline + MSL 0.672 (KTU) vs 0.671 (cartesian); db2 + MSL 0.682 vs 0.682.
- db2 + MSL vs baseline + MSL small recall on test: cartesian +0.056/+0.048/+0.025, KTU +0.011/+0.066/+0.071.
  On val: cartesian flat (-0.022/+0.010/+0.007), KTU +0.044/+0.057/+0.052.

Verdict: with MSL labels, db2 skip > baseline is reproduced on a second server (test on both servers, val on KTU),
and db2 is the best family. Haar and sym4 point the same way but are not significant, and Haar is below db2 on test.
