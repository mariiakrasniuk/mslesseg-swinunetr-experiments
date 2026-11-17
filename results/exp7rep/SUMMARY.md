# db2 detail skip vs plain skip: replication on seeds 4-6 (recipe r1, 2026-11-12)

Scripts: `analysis/exp7rep_compare.py` (all seeds), `analysis/exp7rep_compare_no_s5.py`
(sensitivity: drops seed 5). Raw evals: `results/exp7rep_{val,test}/`.

Small-lesion recall at matched FP lesions per case (diff db2 - plain, [95% CI], P(diff > 0)):

| | Val @7 | Val @8 | Test @7 | Test @8 |
|---|---|---|---|---|
| Seeds 1-3 (Phase A3) | +0.057, 0.93 | +0.058, 0.97 | +0.043, 0.94 | +0.026, 0.98 |
| Seeds 4-6 (replication) | +0.028, 0.89 | +0.042, 0.89 | +0.032, 0.75 | +0.020, 0.91 |
| Seeds 1-6 pooled | +0.044 [-0.01, 0.08], 0.96 | +0.050 [+0.00, 0.08], 0.98 | +0.039, 0.90 | +0.024 [+0.00, 0.08], 0.98 |
| Seeds 1-6 without seed 5 | +0.036, 0.92 | +0.044, 0.97 | +0.033, 0.84 | +0.024, 0.97 |

- Same direction on all new seeds and both splits, about half the original size at 7 FP. Modest,
  CI lower bound about 0.
- At threshold 0.5 seeds 4-6 look like a big win (lesion F1 +0.03/+0.04, p<=0.002, 3 fewer FP
  per case), but that is ONE bad control: plain_s5 early-stopped at epoch 39 and over-segments
  (13.8 / 15.9 FP per case). Without seed 5: Dice +0.002, F1 +0.002/+0.006 (n.s.). Lesion recall
  stays +0.02 on both splits (p 0.03 / 0.001), but with +0.7 to +1.1 more FP.
- Verdict: a small, consistent small-lesion detection gain with no Dice gain. It is the only
  wavelet-vs-control effect that survived replication.
