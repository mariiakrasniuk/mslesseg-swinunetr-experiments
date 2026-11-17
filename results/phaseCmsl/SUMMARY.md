# Phase C, MSL rerun (include_background fix), recipe r2, 3 seeds each, trained 2026-11-15/16 on GPU 1

Script: `analysis/compare_configs.py` (stems: phaseCmsl_{s}, phaseCmsl_{s}_ens, phaseC_{s} DBL rows only,
exp7r2_{s}, phaseB_{s}_all / phaseB_{s} / phaseB_{s}_b0). Baselines are the ones trained on this server.
Outputs: small_recall_bootstrap.csv, patient_metrics.csv.

| Comparison | Small recall @6/7/8 FP, val (P>0) | Small recall @6/7/8 FP, test (P>0) | Dice val / test (p) | FP/case at 0.5, test |
|---|---|---|---|---|
| baseline+MSL vs baseline | +0.114/+0.101/+0.108 (1.00/1.00/1.00, CI excl. 0) | +0.037/+0.037/+0.059 (0.98/0.96/0.96) | -0.012 (0.11) / -0.022 (0.007) | 10.2 vs 7.2 (p<0.001) |
| db2 skip+MSL vs baseline+MSL | -0.022/+0.010/+0.007 (n.s.) | +0.056/+0.048/+0.025 (0.99/0.98/0.95) | -0.001 / +0.010 (0.12) | 8.9 vs 10.2 (n.s.) |
| db2 skip+MSL vs db2 skip | +0.062/+0.070/+0.092 (0.92/0.97/0.99) | +0.063/+0.048/+0.053 (0.97/0.99/0.99) | -0.014 (0.11) / -0.016 (0.001) | 8.9 vs 6.9 (p=0.003) |
| baseline MSL+DBL ens. vs baseline | +0.03..+0.10 (0.87-0.97) | -0.022/-0.013/+0.016 (n.s.) | -0.002 / -0.006 (n.s.) | 10.6 vs 7.2 |
| db2 MSL+DBL ens. vs baseline | +0.023/+0.057/+0.086 | +0.025/+0.056/+0.081 (0.90/0.97/0.99) | -0.009 (0.007) / -0.007 (0.12) | 8.8 vs 7.2 (p=0.009) |

- MSL labels give the largest small-lesion gain of anything tried (val CI excludes 0), but cost Dice on
  test (-0.022) and produce ~3 more FP lesions per case at threshold 0.5. Per-seed results are consistent.
- db2 skip on top of MSL helps on test only (small recall +0.03-0.06, FP -1.2, Dice +0.01, n.s.), not on val.
- Shang's MSL+DBL ensemble is not better than MSL alone here.
- Not yet done: validation-tuned threshold for MSL models (may recover Dice / FP); Haar and sym4 skip + MSL.

## Validation-tuned thresholds (analysis/msl_val_threshold.py -> val_threshold.csv), 2026-11-17
Thresholds chosen per run on val (max Dice / max lesion F1), applied to test; p = Wilcoxon vs baseline_r2 at its own val threshold.
- Threshold tuning does NOT recover the MSL Dice loss: at the val-best-Dice threshold baseline+MSL test Dice 0.667
  (vs 0.693, p=0.007), db2+MSL 0.682 (p=0.11). Even test-optimal (oracle) thresholds give MSL 0.664-0.691.
- At the val-best-F1 threshold: db2+MSL lesion F1 0.698 vs 0.700 (n.s.), small recall 0.42 vs 0.29, but FP 7.1 vs 5.0 per case (p<0.001).
- So MSL is a real trade-off (more small lesions, more FP, -0.01..-0.02 Dice), not a threshold artefact.
