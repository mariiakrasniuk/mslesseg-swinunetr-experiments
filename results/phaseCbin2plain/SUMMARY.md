# Two-model control vs the PLAIN skip (same extra connection, no wavelet), recipe r2, 2026-11-23, CPU only

Plain-skip two-model ensembles (seeds 1+2, 2+3, 3+1, plain average), compared with the wavelet two-model ensembles
(results/phaseCbin2, phaseCbin2all). Script analysis/ensemble_bin_pair.py --configs detail_skip_plain_r2;
comparisons small_recall_bootstrap.csv, patient_metrics.csv.

Small-lesion recall at matched FP/case, diff [P>0]; FP lesions/case at threshold 0.5 (Wilcoxon p):

| two-model ensembles | val @6/7/8 FP | test @6/7/8 FP | FP/case val | FP/case test | Dice test |
|---|---|---|---|---|---|
| plain vs baseline | +0.063/+0.063/+0.061 (CI > 0) | +0.020/+0.019/+0.021 (0.83-0.88) | 5.8 vs 4.9 (p=0.05) | 6.4 vs 5.2 (p=0.003) | 0.698 vs 0.699 |
| db2 vs plain | -0.020/-0.013/+0.001 | +0.015/+0.019/+0.018 (0.84-0.90) | 4.7 vs 5.8 (p=0.011) | 4.6 vs 6.4 (p=0.003) | 0.704 vs 0.698 (n.s.) |
| Haar vs plain | +0.006/+0.002/+0.007 | +0.023/+0.026/+0.026 (0.96-0.98) | 4.6 vs 5.8 (p=0.011) | 5.3 vs 6.4 (p=0.015) | 0.693 (n.s.) |
| sym4 vs plain | -0.032/-0.036/-0.038 | +0.017/+0.019/+0.018 (n.s.) | 5.9 vs 5.8 | 5.7 vs 6.4 (n.s.) | 0.691 (p=0.08) |

Reading
- At matched FP, most of the small-lesion gain over the baseline comes from the EXTRA CONNECTION itself: the plain
  skip gets it on val (+0.06, CI > 0) and partly on test (+0.02, n.s.).
- What the wavelet adds on that connection: db2 and Haar remove the extra false positives the plain skip produces
  (about -1.1 per case on val and -1.1 to -1.7 on test, p <= 0.015) at equal Dice, and on test a further small
  matched-FP gain (+0.015..+0.026; Haar P 0.96-0.98, db2 n.s.) that val does not show. sym4 does neither.
- Revises the earlier "+0.04..+0.06 vs baseline" framing: that number is connection + wavelet together.
