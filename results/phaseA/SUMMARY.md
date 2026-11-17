# Phase A: checks before training (2026-11-10, CPU only)

Scripts: `analysis/phaseA1_sharpness_by_scanner.py`, `analysis/phaseA2_label_agreement.py`,
`analysis/phaseA3_bootstrap_small_recall.py`. The test set was not used in A1 or A2.

## A1. Does slice thickness show up in the wavelet bands? Yes.

sym4, 3 levels, train+val FLAIR (P1–P53, 88 scans). The value is the level-1 detail energy along
axis 2 (superior–inferior) divided by the mean along the other two axes, as a median per thickness.

| Slice thickness | Scans | Axis-2 fine-detail ratio |
|---|---|---|
| 2 mm (Ingenia) | 10 | 0.29 |
| 2.3 mm (Achieva dStream) | 20 | 0.24 |
| **3 mm (Ingenia, dominant in training)** | 49 | **0.095** |
| 4 mm (GE Signa) | 3 | 0.05 |
| 5 mm (Ingenia) | 5 | 0.125 |

- Thicker slices have much less fine detail along the slice axis. 2 mm scans have about 3x more
  than the 3 mm scans that dominate training.
- The slice axis is axis 2 for nearly all scans. One GE Optima 2.0 mm scan lacks detail along
  axis 0 instead (probably a sagittal acquisition).
- Consequence: the test set's thin-slice scans are *sharper* than most training data. Pure
  degradation augmentation cannot create that detail. Wavelet harmonisation at test time
  (attenuate axis-2 detail to the training level) is a cheap complement, needing inference only.
- Baseline r2 validation Dice by thickness: 2 mm 0.728 (n=7), 2.3 mm 0.801 (n=7). This is
  confounded by lesion load and the samples are tiny, so it is not evidence either way.

## A2. Do wavelet-defined labels differ from Shang et al.'s labels? Barely.

1,951 training lesions (P1–P40, 26-connected, at least 3 voxels).

**Size.** Wavelet scale = the last undecimated-Haar low-pass level at which the lesion fills
at least half of a 2^j cube.
- With dyadic cut-offs, 69% agree with the MSL volume classes. The disagreement comes from the
  cut-offs: only 217 lesions are "large" vs 692.
- **Proportion-matched, 92.9% agree. Spearman(volume, width score) = 0.991.** The wavelet scale
  ranks lesions almost exactly like volume; only about 7% (elongated or irregular lesions) move class.

**Boundary.** Exact `pywt.swtn` Haar detail of the mask.
- Level-1 "edge" = lesion voxels with background within chessboard distance 1: **73.7%** of
  lesion voxels, against 51.4% for DBL (<=1 mm Euclidean).
- Every DBL boundary voxel is also a wavelet edge voxel.
- Level-2 "near-edge" covers 25.7%, leaving **0.6% interior**. MS lesions are thin, so a 3-class
  wavelet boundary scheme is degenerate. With 2 classes it is just a slightly wider DBL.
- Verified: the closed form equals `pywt.swtn` exactly (levels 1 and 2, 10 lesions, `A2_swt_check.csv`).

**Verdict:** the wavelet label variants are essentially re-parameterisations of MSL and DBL.

## A3. Bootstrap CIs for the db2/sym4 small-lesion lead (2,000 patient resamples, paired)

Small-lesion recall at 7 / 8 FP lesions per patient. Difference to the matched reference, then the 95% CI and P(diff > 0).

| Method vs reference | Val @7 | Val @8 | Test @7 | Test @8 |
|---|---|---|---|---|
| **db2 detail skip vs plain skip** | +0.057 [−0.03, 0.10] 0.93 | +0.058 [−0.00, 0.11] 0.97 | +0.043 [−0.01, 0.11] 0.94 | +0.026 [+0.00, 0.11] 0.98 |
| sym4 detail skip vs plain skip | +0.021, 0.80 | +0.028, 0.87 | +0.022, 0.69 | +0.027, 0.89 |
| db2 HF loss vs Haar HF loss (r2) | −0.013, 0.22 | −0.016, 0.12 | +0.037, 0.90 | +0.026, 0.91 |
| sym4 HF loss vs Haar HF loss (r2) | −0.029, 0.04 | −0.022, 0.03 | +0.025, 0.82 | +0.027, 0.88 |

- **The db2 detail skip is the only wavelet-vs-control lead that is consistent on val and test.**
  CI lower bounds sit at about 0, it is one of 8 comparisons, and some seeds don't reach 8 FP.
  The Haar decoder looked similar (P 0.94 / 0.80) and failed replication with seeds 4–6.
  Needs the same replication before any claim.
- db2/sym4 HF loss: positive on test but negative on val compared with the Haar loss, so it is not a lead.
