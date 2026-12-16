# RP3 results chapter: verified experimental data

Every number below was recomputed on 29 November 2026 from the per-patient and threshold-sweep CSVs in `results/`. The one exception is the earlier-server 3-seed ensemble tables, which are quoted from their saved `summary.md`.

- **Script:** [analysis/rp3_tables.py](analysis/rp3_tables.py).
- **Outputs:** [results/rp3/TABLES.md](results/rp3/TABLES.md) (all tables, every comparison), plus `results/rp3/singles.csv` and `results/rp3/compare.csv`.
- **Group identifiers:** each table names its group (for example `skip_r2`). The group is the key into `TABLES.md` and the CSVs, which also list the source directories.

---

## 0. Conditions shared by all experiments

### 0.1 Data

| Split | Patients | Scans | GT lesions (small / medium / large) |
|---|---|---|---|
| Train | P1–P40 | 75 | – |
| Validation | P41–P53 | 18 (some patients have two time points) | 517 (158 / 174 / 185) |
| Test | P54–P75 | 22 (one time point each) | 858 (280 / 297 / 281) |

- Input: FLAIR only, resampled to 1 mm isotropic, z-score normalised inside the brain (`NormalizeIntensityd(nonzero=True)`).
- The test set was never used to choose thresholds, checkpoints or settings.

### 0.2 Evaluation definitions

| Item | Definition (code: `lesion_metrics.py`, `evaluate_lesions.py`, `threshold_sweep.py`) |
|---|---|
| Binarisation | probability > 0.5 unless stated otherwise |
| Lesion | 26-connected component of at least 3 voxels (smaller components removed from both GT and prediction) |
| Detected GT lesion | overlaps at least one predicted lesion voxel |
| False-positive (FP) lesion | predicted component with no GT voxel |
| Size bins (evaluation) | small < 40 mm³; medium 40–115 mm³; large ≥ 115 mm³ |
| Dice, lesion F1, recall, precision, FP / patient, HD95, ASSD | computed per patient, then averaged over patients |
| Size-stratified recall | pooled over patients (detected / GT lesions of that size) |
| Matched-FP small-lesion recall | Per run, the threshold is swept from 0.01 to 0.999. Small-lesion recall is interpolated at 6, 7 and 8 FP lesions per patient. A run whose FROC curve never reaches that FP level is left out of the mean; the "reach" column reports how many seeds reached it. |
| Inference | sliding window 96³, batch 2 |

Note: the evaluation medium/large edge (115 mm³) differs from the multi-size-label training classes (103 mm³, section 3.1).

### 0.3 Statistics

- **Mean ± sd:** across seeds, sample sd, usually n = 3.
- **Paired Wilcoxon signed-rank test:** across patients (18 val / 22 test), on each patient's value averaged over seeds. Used for Dice, lesion F1, lesion recall, FP / patient and HD95.
- **Small-lesion recall at matched FP:** difference of the seed means.
  - 95% CI and P(diff > 0) from a paired patient bootstrap, 2,000 resamples. The same resampled patient set is used for both methods.
- **Significance notation in the text:**
  - "CI > 0" means the 95% bootstrap interval excludes 0.
  - "n.s." means not significant (Wilcoxon p ≥ 0.05, or the CI includes 0).

### 0.4 Training recipes

Common to all runs:
- AdamW, learning rate 1e-4, weight decay 1e-5.
- 96³ crops, 4 crops per volume per step, 1 volume per batch.
- Random flips on all three axes (p = 0.5 each).
- Checkpoint selected by validation Dice at 0.5.

| | Recipe r1 | Recipe r2 |
|---|---|---|
| Epochs | up to 150, early stopping on val loss (patience 20) | fixed 100, no early stopping |
| LR schedule | constant | linear warm-up over 5 epochs from 0.1 × LR, then cosine to 0 |
| Crop sampling | `RandCropByPosNegLabeld` pos = 1, neg = 1 (crop centres proportional to lesion *voxels*) | lesion-balanced: 50% of the sampling mass split equally between lesion components, 50% uniform over non-lesion brain |
| Intensity augmentation | none | scale ±0.1 (p 0.5), shift ±0.1 (p 0.5), Gaussian noise sd 0.05 (p 0.2) |
| Loss (binary) | Dice (MONAI `DiceLoss`, sigmoid) | Dice |

### 0.5 Servers and their baselines

Results from different servers must not be compared directly. The same configuration differs by up to about 0.005–0.01 Dice between servers.

| Server | Used for | Baseline (seeds) | Val Dice | Test Dice |
|---|---|---|---|---|
| **Earlier GPU server** (Sep–Oct 2026; checkpoints and logs are not in this repo) | Phase 0, Exp 2–8: patch embedding, detail skip r1, losses, decoder | baseline r1 (s1–3) | 0.748 ± 0.013 | 0.680 ± 0.010 |
| | | baseline r2 (s1–3) | 0.758 ± 0.005 | 0.689 ± 0.004 |
| | | baseline r2 (s1–6) | 0.753 ± 0.010 | 0.692 ± 0.005 |
| **cartesian** (Nov 2026; one GPU; torch 2.5.1 + cu121, MONAI 1.5.1) | detail skip r1 seeds 4–6; detail skip r2 (all families); slice-thickness augmentation; multi-size labels; distance-based labels; all ensembles | baseline r2 (s1–3) | 0.753 ± 0.006 | 0.693 ± 0.004 |
| **KTU JupyterHub** (Nov 2026; 3× A100; torch 2.11, MONAI 1.6.1, Python 3.13) | detail skip (Haar / db2 / sym4) + multi-size labels | baseline r2 + multi-size labels (s1–3); **no binary baseline on KTU** | 0.741 ± 0.001 | 0.672 ± 0.016 |

---

## 1. Wavelet-based high-resolution skip connection ("detail skip")

**Variants:**
- *plain*: the stage-1 Swin features (48³, before patch merging) are added to the decoder's 48³ skip through a residual block and a zero-initialised 1×1×1 conv.
- *Haar / db2 / sym4*: the same connection, with only the high-frequency part of those features. Per channel: DWT, LLL band set to 0, inverse DWT. Haar uses an exact 2×2×2 transform; db2 and sym4 use a separable periodic transform.
- All variants add the same 127k parameters and equal the baseline at initialisation.

### 1.1 Recipe r2, single models (main configuration)

Group `skip_r2`. Server: cartesian. Seeds 1–3. Reference: baseline r2 trained on cartesian.
Sources: `results/phaseB_{val,test}`, `phaseB_*_b0`, `phaseB_*_all` (baseline), `exp7r2_*` (plain, db2), `exp7r2all_*` (Haar, sym4).

**Table 1.1a – Validation (mean ± sd over 3 seeds)**

| Model | Dice | Lesion F1 | Lesion recall | Lesion precision | FP / patient | HD95 (mm) | ASSD (mm) | Small recall @0.5 | Small recall @6 / 7 / 8 FP (reach) |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0.753 ± 0.006 | 0.726 ± 0.013 | 0.739 ± 0.016 | 0.765 ± 0.012 | 6.52 ± 0.06 | 20.2 ± 0.9 | 2.62 ± 0.14 | 0.354 ± 0.019 | 0.335 / 0.373 / 0.399 (3/3/3) |
| Plain skip | 0.753 ± 0.008 | 0.736 ± 0.014 | 0.775 ± 0.018 | 0.743 ± 0.038 | 7.78 ± 1.68 | 19.7 ± 0.9 | 2.52 ± 0.20 | 0.424 ± 0.038 | 0.364 / 0.400 / 0.435 (2/3/3) |
| Haar skip | **0.761 ± 0.001** | **0.754 ± 0.003** | 0.774 ± 0.022 | 0.780 ± 0.029 | 6.35 ± 1.23 | **18.3 ± 1.6** | **2.33 ± 0.06** | 0.407 ± 0.041 | **0.387 / 0.426 / 0.444** (3/3/2) |
| db2 skip | 0.754 ± 0.002 | 0.749 ± 0.007 | 0.763 ± 0.025 | 0.782 ± 0.025 | 6.30 ± 1.22 | 20.2 ± 0.9 | 2.61 ± 0.10 | 0.384 ± 0.024 | 0.365 / 0.414 / 0.421 (3/3/2) |
| sym4 skip | 0.747 ± 0.005 | 0.725 ± 0.010 | 0.763 ± 0.018 | 0.739 ± 0.017 | 7.87 ± 0.54 | 19.7 ± 1.7 | 2.75 ± 0.25 | 0.397 ± 0.035 | 0.339 / 0.369 / 0.408 (3/3/3) |

**Table 1.1b – Test (mean ± sd over 3 seeds)**

| Model | Dice | Lesion F1 | Lesion recall | Lesion precision | FP / patient | HD95 (mm) | ASSD (mm) | Small recall @0.5 | Small recall @6 / 7 / 8 FP (reach) |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0.693 ± 0.004 | 0.688 ± 0.001 | 0.727 ± 0.010 | 0.714 ± 0.012 | 7.24 ± 0.49 | 23.1 ± 1.4 | 3.29 ± 0.26 | 0.350 ± 0.011 | 0.320 / 0.342 / 0.364 (3/3/3) |
| Plain skip | 0.688 ± 0.007 | 0.683 ± 0.008 | 0.753 ± 0.013 | 0.683 ± 0.017 | 8.85 ± 0.41 | 23.4 ± 1.2 | 3.27 ± 0.12 | 0.399 ± 0.029 | 0.340 / 0.357 / 0.383 (2/3/3) |
| Haar skip | 0.690 ± 0.009 | 0.687 ± 0.006 | 0.722 ± 0.019 | 0.710 ± 0.030 | 7.36 ± 1.42 | 22.8 ± 0.9 | 3.32 ± 0.34 | 0.383 ± 0.041 | 0.356 / 0.381 / 0.404 (3/3/3) |
| db2 skip | **0.698 ± 0.004** | **0.701 ± 0.013** | 0.734 ± 0.013 | 0.722 ± 0.034 | **6.91 ± 1.42** | 22.1 ± 2.9 | 3.03 ± 0.38 | 0.379 ± 0.031 | 0.350 / 0.380 / 0.396 (3/3/3) |
| sym4 skip | 0.681 ± 0.004 | 0.686 ± 0.006 | 0.736 ± 0.015 | 0.697 ± 0.016 | 7.80 ± 1.18 | 21.7 ± 2.0 | 3.27 ± 0.45 | 0.396 ± 0.025 | 0.343 / 0.387 / 0.391 (2/2/3) |

**Medium / large lesion recall at 0.5:**
- Val: baseline 0.810 / 0.912; plain 0.845 / 0.932; Haar 0.839 / 0.933; db2 0.837 / 0.928; sym4 0.837 / 0.917.
- Test: baseline 0.721 / 0.936; plain 0.758 / 0.955; Haar 0.715 / 0.919; db2 0.718 / 0.935; sym4 0.715 / 0.935.

**Table 1.1c – Paired comparisons, recipe r2, single models**

Cell format:
- small recall: diff [95% CI] P(diff > 0);
- other metrics: diff (Wilcoxon p).

| Comparison | Split | Small @6 FP | Small @7 FP | Small @8 FP | Dice | Lesion F1 | FP / patient |
|---|---|---|---|---|---|---|---|
| Plain vs baseline | val | +0.029 [−0.011, +0.072] 0.94 | +0.026 [−0.011, +0.068] 0.93 | +0.036 [−0.007, +0.073] 0.94 | +0.000 (0.90) | +0.010 (0.25) | **+1.26 (0.013)** |
| | test | +0.020 [−0.012, +0.062] 0.91 | +0.014 [−0.020, +0.053] 0.86 | +0.019 [−0.023, +0.050] 0.83 | −0.005 (0.63) | −0.006 (0.85) | **+1.61 (0.0015)** |
| Haar vs baseline | val | **+0.052 [+0.018, +0.096] 1.00** | **+0.053 [+0.014, +0.090] 1.00** | **+0.046 [+0.010, +0.089] 0.99** | **+0.008 (0.027)** | **+0.028 (0.005)** | −0.17 (0.64) |
| | test | **+0.036 [+0.005, +0.081] 0.99** | +0.039 [−0.001, +0.078] 0.97 | +0.040 [−0.001, +0.078] 0.97 | −0.003 (0.34) | −0.002 (0.75) | +0.12 (0.35) |
| db2 vs baseline | val | +0.030 [−0.005, +0.090] 0.96 | +0.041 [−0.012, +0.081] 0.92 | +0.023 [−0.016, +0.068] 0.89 | +0.001 (0.52) | **+0.023 (0.016)** | −0.22 (0.64) |
| | test | **+0.030 [+0.004, +0.079] 0.99** | +0.037 [−0.004, +0.074] 0.96 | +0.031 [−0.006, +0.077] 0.95 | +0.005 (0.13) | +0.013 (0.15) | −0.33 (0.68) |
| sym4 vs baseline | val | +0.004 [−0.038, +0.054] 0.63 | −0.004 [−0.037, +0.048] 0.58 | +0.009 [−0.038, +0.044] 0.63 | −0.006 (0.70) | −0.002 (0.64) | +1.35 (0.088) |
| | test | +0.023 [−0.010, +0.069] 0.93 | +0.045 [−0.003, +0.075] 0.96 | +0.027 [−0.004, +0.075] 0.96 | **−0.012 (0.017)** | −0.002 (1.0) | +0.56 (0.20) |
| Haar vs plain | val | +0.023 [−0.019, +0.071] 0.85 | +0.027 [−0.022, +0.068] 0.82 | +0.010 [−0.026, +0.058] 0.80 | +0.008 (0.44) | **+0.018 (0.030)** | **−1.43 (0.011)** |
| | test | +0.016 [−0.020, +0.058] 0.83 | +0.025 [−0.011, +0.059] 0.88 | +0.021 [−0.008, +0.057] 0.92 | +0.002 (0.82) | +0.004 (0.98) | **−1.48 (0.020)** |
| db2 vs plain | val | +0.001 [−0.050, +0.066] 0.57 | +0.015 [−0.049, +0.062] 0.51 | −0.013 [−0.057, +0.045] 0.37 | +0.001 (1.0) | +0.013 (0.18) | **−1.48 (0.002)** |
| | test | +0.011 [−0.029, +0.053] 0.67 | +0.023 [−0.024, +0.059] 0.72 | +0.012 [−0.025, +0.062] 0.73 | **+0.010 (0.043)** | +0.019 (0.29) | **−1.94 (0.008)** |
| sym4 vs plain | val | −0.025 [−0.073, +0.021] 0.14 | −0.030 [−0.072, +0.021] 0.14 | −0.027 [−0.076, +0.017] 0.11 | −0.006 (0.64) | −0.011 (0.14) | +0.09 (0.98) |
| | test | +0.003 [−0.042, +0.046] 0.66 | +0.031 [−0.021, +0.054] 0.77 | +0.008 [−0.017, +0.064] 0.76 | −0.007 (0.063) | +0.004 (0.70) | **−1.05 (0.042)** |
| db2 vs Haar | val | −0.022 [−0.058, +0.024] 0.21 | −0.012 [−0.057, +0.023] 0.18 | −0.023 [−0.064, +0.012] 0.11 | −0.007 (0.081) | −0.005 (0.37) | −0.06 (0.76) |
| | test | −0.005 [−0.035, +0.033] 0.32 | −0.001 [−0.033, +0.026] 0.34 | −0.009 [−0.040, +0.029] 0.37 | **+0.008 (0.001)** | +0.014 (0.079) | −0.45 (0.33) |

**HD95 differences that reached p < 0.05:**
- Haar vs baseline, val: −1.88 mm (p = 0.018);
- sym4 vs baseline, test: −1.45 mm (p = 0.028);
- sym4 vs plain, test: −1.67 mm (p = 0.039).

All other HD95 differences are n.s.

**Table 1.1d – Per-seed values, test (Dice / FP per patient / small recall @7 FP)**

| Model | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Baseline | 0.697 / 7.59 / 0.342 | 0.693 / 6.68 / 0.339 | 0.690 / 7.45 / 0.346 |
| Plain | 0.680 / 9.23 / 0.382 | 0.693 / 8.41 / 0.352 | 0.691 / 8.91 / 0.336 |
| Haar | 0.688 / 8.23 / 0.382 | 0.699 / 5.73 / 0.372 | 0.682 / 8.14 / 0.389 |
| db2 | 0.694 / 8.05 / 0.376 | 0.701 / 5.32 / 0.382 | 0.698 / 7.36 / 0.382 |
| sym4 | 0.679 / 6.91 / 0.411 | 0.678 / 7.36 / 0.364 | 0.686 / 9.14 / not reached |

- On test, every db2 seed and every Haar seed is above every baseline seed in small-lesion recall at 7 FP.
- Best checkpoint epochs (of 100), from `logs/train_*.log`:
  - baseline 80 / 89 / 67;
  - plain 53 / 70 / 71;
  - Haar 62 / 69 / 71;
  - db2 73 / 78 / 90;
  - sym4 53 / 37 / 72.

### 1.2 Recipe r1 (earlier experiments) and replication

**Table 1.2a – Recipe r1, single models**

Group `skip_r1`. Server: earlier server. Seeds 1–3. Reference: baseline r1. Source: `results/exp7_{val,test}`. This group contains the Exp 2 runs: baseline, plain and Haar.

| Model | Val Dice | Val FP / pt | Val small @6 / 7 / 8 FP | Test Dice | Test lesion F1 | Test FP / pt | Test HD95 | Test small @6 / 7 / 8 FP (reach) |
|---|---|---|---|---|---|---|---|---|
| Baseline r1 | 0.748 ± 0.013 | 6.65 ± 0.46 | 0.313 / 0.353 / 0.377 | 0.680 ± 0.010 | 0.685 ± 0.003 | 6.61 ± 0.94 | 21.9 ± 0.8 | 0.301 / 0.340 / 0.356 (3/3/2) |
| Plain | 0.747 ± 0.006 | 7.06 ± 1.41 | 0.331 / 0.367 / 0.397 | 0.689 ± 0.005 | 0.683 ± 0.014 | 8.23 ± 1.77 | 22.3 ± 1.2 | 0.357 / 0.336 / 0.354 (1/3/3) |
| Haar | 0.746 ± 0.004 | 8.80 ± 1.30 | 0.311 / 0.352 / 0.387 | 0.678 ± 0.001 | 0.670 ± 0.014 | 9.18 ± 1.61 | 23.7 ± 0.6 | 0.286 / 0.314 / 0.340 (2/3/3) |
| db2 | 0.753 ± 0.003 | 8.56 ± 2.12 | 0.366 / 0.421 / 0.455 (2/3/3) | 0.689 ± 0.003 | 0.686 ± 0.026 | 9.50 ± 3.35 | 20.8 ± 0.7 | 0.389 / 0.379 / 0.380 (**1/2/2**) |
| sym4 | 0.753 ± 0.006 | 6.96 ± 0.59 | 0.349 / 0.388 / 0.424 | **0.692 ± 0.004** | 0.692 ± 0.013 | 7.15 ± 1.10 | 22.3 ± 1.3 | 0.331 / 0.358 / 0.381 (3/3/3) |

Key r1 comparisons:
- **db2 vs baseline, small recall at 6 / 7 / 8 FP:**
  - val: +0.053 [+0.008, +0.116] / +0.068 [+0.012, +0.117] / +0.078 [+0.000, +0.115];
  - test: +0.088 / +0.039 [+0.004, +0.132] / +0.024. The test @6 value rests on 1 seed.
  - But db2 makes more FP at threshold 0.5: +1.91 (val, p = 0.006) and +2.89 (test, p = 0.0001).
- **db2 vs plain, small recall @7 / 8 FP:**
  - val: +0.054 (P 0.93) / +0.058 (P 0.97);
  - test: +0.043 (P 0.95) / +0.026 [+0.003, +0.106] (P 0.98);
  - test Dice +0.000 (p = 1.0).
- **sym4 vs baseline:** test Dice +0.012 (p = 0.033); small recall n.s.
- **Haar vs plain:** test Dice −0.011 (p = 0.003); test small @6 FP −0.071 [−0.117, −0.000].
- **Plain vs baseline:** test Dice +0.0095 (p = 0.074), FP +1.62 (p = 0.0004); small recall n.s.

**Table 1.2b – Replication of db2 vs plain, recipe r1**

Groups `skip_r1_rep` and `skip_r1_pool`. Seeds 4–6 trained on **cartesian**. Seeds 1–3 come from the earlier server. No r1 baseline was trained for seeds 4–6.

| Comparison (db2 vs plain) | Split | Small @6 FP | Small @7 FP | Small @8 FP | Dice | Lesion F1 | FP / patient |
|---|---|---|---|---|---|---|---|
| Seeds 4–6 | val | +0.038 [−0.046, +0.070] 0.78 | +0.028 [−0.020, +0.078] 0.90 | +0.041 [−0.022, +0.085] 0.89 | +0.004 (0.30) | +0.029 (0.002) | −2.41 (0.0003) |
| | test | −0.013 [−0.042, +0.051] 0.56 | +0.032 [−0.043, +0.057] 0.74 | +0.020 [−0.028, +0.074] 0.91 | +0.011 (0.068) | +0.043 (0.001) | −3.59 (<0.001) |
| Seeds 1–6 pooled | val | +0.041 [−0.037, +0.072] 0.88 | +0.043 [−0.004, +0.078] 0.97 | **+0.050 [+0.004, +0.087] 0.98** | +0.005 (0.28) | **+0.015 (0.014)** | −0.45 (0.24) |
| | test | −0.003 [−0.032, +0.053] 0.67 | +0.039 [−0.018, +0.064] 0.89 | **+0.024 [+0.004, +0.076] 0.98** | +0.005 (0.21) | **+0.023 (0.001)** | **−1.16 (0.008)** |

**Single-model values, seeds 4–6:**
- db2: val Dice 0.752 ± 0.010, test 0.691 ± 0.008.
- plain: val Dice 0.748 ± 0.004, test 0.680 ± 0.013.

**The seed 4–6 F1 and FP "gains" come from one control run:**
- `detail_skip_plain_s5` early-stopped (best epoch 39 of 59) and over-predicts: 13.8 FP per patient on val, 15.9 on test.
- Other r1 runs on cartesian stopped at 62/82, 108/128 and 51/71 epochs (db2 s4–6) and 104/124 and 50/70 (plain s4, s6).
- A sensitivity analysis without seed 5 is in `results/exp7rep/no_s5_*.csv`.

### 1.3 Two-model ensembles (equal model count)

Group `skip_r2_bin2`. Server: cartesian, recipe r2. Construction: p = (p_k + p_{k+1}) / 2 for k = 1, 2, 3 (pairs 1+2, 2+3, 3+1), so the three ensembles share models and are not independent. Sources: `results/phaseCbin2*`.

**Table 1.3a – Two-model ensembles (mean ± sd over the 3 pairs)**

| Ensemble | Val Dice | Val lesion F1 | Val FP / pt | Val small @6 / 7 / 8 FP | Test Dice | Test lesion F1 | Test FP / pt | Test HD95 | Test small @6 / 7 / 8 FP |
|---|---|---|---|---|---|---|---|---|---|
| Baseline × 2 | 0.756 ± 0.004 | 0.744 ± 0.005 | 4.93 ± 0.28 | 0.346 / 0.363 / 0.381 | 0.699 ± 0.001 | 0.710 ± 0.001 | 5.23 ± 0.08 | 21.6 ± 0.4 | 0.337 / 0.353 / 0.369 |
| Plain × 2 | 0.761 ± 0.005 | 0.761 ± 0.004 | 5.83 ± 0.43 | 0.409 / 0.426 / 0.442 | 0.698 ± 0.000 | 0.709 ± 0.008 | 6.38 ± 0.33 | 22.1 ± 1.2 | 0.357 / 0.372 / 0.389 |
| Haar × 2 | **0.765 ± 0.002** | **0.774 ± 0.004** | **4.65 ± 0.64** | **0.414 / 0.428 / 0.449** | 0.693 ± 0.007 | 0.715 ± 0.001 | 5.27 ± 0.59 | 21.8 ± 0.8 | **0.380 / 0.398 / 0.415** |
| db2 × 2 | 0.759 ± 0.002 | 0.762 ± 0.005 | 4.74 ± 0.28 | 0.388 / 0.414 / 0.443 | **0.704 ± 0.002** | **0.728 ± 0.010** | **4.64 ± 0.63** | 21.5 ± 1.4 | 0.372 / 0.391 / 0.407 |
| sym4 × 2 | 0.754 ± 0.004 | 0.743 ± 0.007 | 5.87 ± 0.14 | 0.377 / 0.390 / 0.403 | 0.691 ± 0.008 | 0.713 ± 0.008 | 5.65 ± 0.23 | 21.0 ± 0.6 | 0.375 / 0.391 / 0.408 |

All pairs reach 6, 7 and 8 FP.

**Table 1.3b – Comparisons at equal model count (two vs two)**

| Comparison | Split | Small @6 FP | Small @7 FP | Small @8 FP | Dice | Lesion F1 | FP / patient |
|---|---|---|---|---|---|---|---|
| Plain × 2 vs baseline × 2 | val | **+0.063 [+0.006, +0.095] 0.99** | **+0.063 [+0.018, +0.093] 1.00** | **+0.061 [+0.009, +0.089] 0.99** | +0.005 (0.23) | +0.017 (0.15) | +0.91 (0.052) |
| | test | +0.020 [−0.025, +0.046] 0.83 | +0.019 [−0.019, +0.048] 0.86 | +0.021 [−0.017, +0.055] 0.87 | −0.001 (0.80) | −0.001 (0.87) | **+1.15 (0.003)** |
| Haar × 2 vs baseline × 2 | val | **+0.068 [+0.028, +0.101] 1.00** | **+0.065 [+0.029, +0.096] 1.00** | **+0.068 [+0.020, +0.095] 1.00** | **+0.009 (0.009)** | **+0.030 (0.005)** | −0.28 (0.43) |
| | test | **+0.042 [+0.006, +0.076] 0.99** | **+0.045 [+0.013, +0.080] 0.99** | **+0.047 [+0.012, +0.079] 0.99** | −0.006 (0.28) | +0.005 (0.70) | +0.05 (0.70) |
| db2 × 2 vs baseline × 2 | val | **+0.043 [+0.004, +0.085] 0.98** | **+0.050 [+0.010, +0.090] 0.99** | **+0.062 [+0.006, +0.091] 0.99** | +0.003 (0.21) | +0.018 (0.060) | −0.19 (0.53) |
| | test | **+0.035 [+0.009, +0.082] 0.99** | **+0.038 [+0.009, +0.082] 0.99** | **+0.039 [+0.003, +0.084] 0.98** | +0.005 (0.20) | **+0.018 (0.043)** | −0.59 (0.13) |
| sym4 × 2 vs baseline × 2 | val | +0.031 [−0.022, +0.064] 0.88 | +0.027 [−0.021, +0.060] 0.86 | +0.022 [−0.032, +0.057] 0.73 | −0.002 (0.87) | −0.001 (0.70) | +0.94 (0.44) |
| | test | +0.037 [−0.003, +0.083] 0.97 | **+0.038 [+0.006, +0.084] 0.99** | **+0.039 [+0.005, +0.081] 0.99** | −0.008 (0.085) | +0.002 (0.59) | +0.42 (0.42) |
| Haar × 2 vs plain × 2 | val | +0.006 [−0.022, +0.062] 0.68 | +0.002 [−0.026, +0.045] 0.60 | +0.007 [−0.029, +0.039] 0.60 | +0.004 (0.73) | +0.013 (0.13) | **−1.19 (0.011)** |
| | test | +0.023 [−0.002, +0.062] 0.96 | **+0.026 [+0.001, +0.060] 0.98** | +0.026 [−0.004, +0.057] 0.96 | −0.005 (0.61) | +0.006 (0.78) | **−1.11 (0.015)** |
| db2 × 2 vs plain × 2 | val | −0.020 [−0.056, +0.035] 0.26 | −0.013 [−0.051, +0.032] 0.30 | +0.001 [−0.047, +0.037] 0.40 | −0.002 (1.0) | +0.001 (0.93) | **−1.09 (0.011)** |
| | test | +0.015 [−0.009, +0.080] 0.90 | +0.019 [−0.012, +0.070] 0.89 | +0.018 [−0.020, +0.063] 0.83 | +0.006 (0.39) | +0.019 (0.18) | **−1.74 (0.003)** |
| sym4 × 2 vs plain × 2 | val | −0.032 [−0.076, +0.023] 0.16 | −0.036 [−0.081, +0.014] 0.08 | −0.038 [−0.089, +0.009] 0.05 | −0.007 (0.52) | −0.018 (0.074) | +0.04 (0.89) |
| | test | +0.017 [−0.010, +0.071] 0.92 | +0.019 [−0.006, +0.067] 0.93 | +0.018 [−0.010, +0.060] 0.91 | −0.007 (0.079) | +0.004 (0.85) | −0.73 (0.14) |

**Table 1.3c – What ensembling itself does (two models vs one, same configuration)**

| Configuration | Split | Small @6 / 7 / 8 FP diff (P > 0) | Dice diff (p) | FP / patient diff (p) |
|---|---|---|---|---|
| Baseline | val | +0.011 / −0.010 / −0.018 (0.68 / 0.36 / 0.29) | +0.004 (0.090) | −1.59 (<0.001) |
| | test | +0.017 / +0.011 / +0.004 (0.97 / 0.93 / 0.81) | +0.006 (0.019) | −2.02 (<0.001) |
| Plain | test | +0.017 / +0.015 / +0.006 | +0.011 (<0.001) | −2.47 (<0.001) |
| Haar | test | +0.024 / +0.016 / +0.011 | +0.004 (0.033) | −2.09 (<0.001) |
| db2 | test | +0.022 / +0.011 / +0.012 (0.99 / 0.99 / 0.96) | +0.007 (0.012) | −2.27 (<0.001) |
| sym4 | test | +0.032 / +0.004 / +0.016 | +0.010 (<0.001) | −2.15 (<0.001) |

**db2 × 2 vs baseline single model:**
- small recall:
  - val: +0.054 / +0.040 / +0.044, all CIs > 0;
  - test: +0.052 / +0.048 / +0.043, all CIs > 0;
- test Dice +0.011 (p = 0.033); test lesion F1 +0.040 (p = 0.007); test FP −2.61 (p < 0.001).

### 1.4 Three-model ensembles (seeds 1 + 2 + 3)

Group `skip_r2_ens3`. Server: cartesian, recipe r2. p = (p_1 + p_2 + p_3) / 3, thresholded at 0.5. Source: `results/ens3_{val,test}`, made by `analysis/ensemble_three.py` + `threshold_sweep.py` on 29 Nov 2026.

There is one ensemble per configuration, so there is no seed sd. Uncertainty comes from the patient bootstrap / Wilcoxon only.

**Table 1.4a – Three-model ensembles**

| Ensemble (3 seeds) | Val Dice | Val lesion F1 | Val FP / pt | Val small @6 / 7 / 8 FP | Test Dice | Test lesion F1 | Test FP / pt | Test HD95 | Test small @0.5 | Test small @6 / 7 / 8 FP |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline × 3 | 0.761 | 0.747 | 5.22 | 0.363 / 0.391 / 0.401 | 0.702 | 0.705 | 6.00 | 21.3 | 0.339 | 0.339 / 0.375 / 0.387 |
| Plain × 3 | 0.763 | 0.752 | 6.78 | 0.380 / 0.432 / 0.458 | 0.698 | 0.705 | 7.36 | 21.7 | 0.375 | 0.347 / 0.365 / 0.390 |
| Haar × 3 | **0.769** | **0.768** | 5.50 | 0.405 / 0.444 / 0.464 | 0.700 | 0.710 | 6.09 | 20.9 | 0.371 | 0.369 / **0.407 / 0.424** |
| db2 × 3 | 0.762 | 0.762 | 5.39 | 0.418 / 0.433 / 0.452 | **0.704** | **0.730** | **5.32** | 23.6 | 0.375 | **0.375** / 0.396 / 0.411 |
| sym4 × 3 | 0.757 | 0.737 | 6.94 | 0.346 / 0.403 / 0.431 | 0.690 | 0.703 | 6.68 | 20.7 | 0.382 | 0.356 / 0.391 / 0.422 |

**Table 1.4b – Three-model comparisons**

| Comparison | Split | Small @6 FP | Small @7 FP | Small @8 FP | Dice (p) | Lesion F1 (p) | FP / pt (p) |
|---|---|---|---|---|---|---|---|
| Plain × 3 vs baseline × 3 | val | +0.017 (P 0.83) | +0.041 (P 0.86) | +0.058 (P 0.92) | +0.002 (0.50) | +0.005 (0.72) | **+1.56 (0.013)** |
| | test | +0.008 (P 0.61) | −0.010 (P 0.50) | +0.004 (P 0.54) | −0.003 (0.92) | −0.000 (0.74) | **+1.36 (0.003)** |
| Haar × 3 vs baseline × 3 | val | +0.042 (P 0.96) | +0.053 (P 0.97) | **+0.063 [+0.006, +0.108]** | **+0.008 (0.039)** | +0.021 (0.12) | +0.28 (0.57) |
| | test | +0.030 (P 0.94) | **+0.032 [+0.001, +0.071]** | **+0.037 [+0.008, +0.077]** | −0.002 (0.31) | +0.005 (0.39) | +0.09 (0.69) |
| db2 × 3 vs baseline × 3 | val | +0.055 (P 0.87) | +0.043 (P 0.95) | **+0.051 [+0.006, +0.089]** | +0.000 (0.80) | +0.015 (0.27) | +0.17 (0.75) |
| | test | +0.036 (P 0.96) | +0.021 (P 0.94) | +0.024 (P 0.94) | +0.003 (0.50) | **+0.025 (0.025)** | −0.68 (0.19) |
| sym4 × 3 vs baseline × 3 | val | −0.017 (P 0.49) | +0.012 (P 0.62) | +0.030 (P 0.77) | −0.004 (0.87) | −0.010 (0.83) | +1.72 (0.064) |
| | test | +0.017 (P 0.78) | +0.016 (P 0.90) | **+0.035 [+0.002, +0.083]** | **−0.011 (0.030)** | −0.002 (0.79) | +0.68 (0.12) |
| Haar × 3 vs plain × 3 | val | +0.025 (P 0.79) | +0.012 (P 0.70) | +0.006 (P 0.68) | +0.006 (0.73) | +0.016 (0.21) | **−1.28 (0.027)** |
| | test | +0.022 (P 0.95) | +0.042 (P 0.97) | +0.033 (P 0.97) | +0.002 (0.90) | +0.005 (0.64) | **−1.27 (0.025)** |
| db2 × 3 vs plain × 3 | val | +0.038 (P 0.59) | +0.002 (P 0.54) | −0.007 (P 0.47) | −0.002 (0.37) | +0.010 (0.54) | **−1.39 (0.048)** |
| | test | +0.028 (P 0.93) | +0.032 (P 0.91) | +0.021 (P 0.88) | +0.006 (0.48) | +0.025 (0.33) | **−2.05 (0.007)** |
| sym4 × 3 vs plain × 3 | val | −0.034 (P 0.17) | −0.029 (P 0.17) | −0.027 (P 0.15) | −0.006 (0.27) | −0.016 (0.28) | +0.17 (0.95) |
| | test | +0.009 (P 0.77) | +0.026 (P 0.95) | +0.031 (P 0.95) | **−0.008 (0.036)** | −0.002 (0.80) | −0.68 (0.38) |

**Three models vs the single-model mean, same configuration, test:**
- Dice gains +0.007 to +0.011 (all p < 0.001); FP falls by 1.1 to 1.6 per patient (all p ≤ 0.02).
- Matched-FP small recall changes by 0.00 to +0.03. Only the baseline at 6–7 FP has CI > 0.

**Reading:**
- The three-model ensembles repeat the two-model result:
  - plain adds FP (+1.4 to +1.6 per patient) without a test recall gain;
  - Haar and db2 remove that excess (−1.3 to −2.1 vs plain);
  - db2 × 3 has the best test Dice (0.704), F1 (0.730) and FP (5.3).
- With three models the wavelet-vs-baseline matched-FP gain is smaller and less certain:
  - Haar: CI > 0 at 7 and 8 FP on test, at 8 FP on val;
  - db2: CI > 0 only at 8 FP on val, test P 0.94–0.96.
- The single best test Dice is the same for two (0.704) and three (0.704) db2 models, so adding a third model gains nothing on Dice.

### 1.5 Replication on the KTU server (with multi-size labels)

Group `ktu_msl`. Server: KTU. Recipe r2 + multi-size labels (section 3.1). Seeds 1–3. Reference: baseline + multi-size labels, trained on KTU. Source: `results/ktu_msl_{val,test}`.

**Table 1.5a – Single models (mean ± sd)**

| Model (+ multi-size labels) | Val Dice | Val lesion F1 | Val FP / pt | Val small @6 / 7 / 8 FP (reach) | Test Dice | Test lesion F1 | Test FP / pt | Test HD95 | Test small @6 / 7 / 8 FP (reach) |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0.741 ± 0.001 | 0.732 ± 0.007 | 9.81 ± 2.68 | 0.424 / 0.454 / 0.482 (2/3/3) | 0.672 ± 0.016 | 0.660 ± 0.018 | 11.92 ± 3.01 | 24.3 ± 2.5 | 0.393 / 0.387 / 0.415 (**1/2/2**) |
| Haar skip | **0.749 ± 0.006** | 0.757 ± 0.012 | 7.72 ± 0.73 | 0.449 / 0.480 / 0.506 | 0.675 ± 0.008 | 0.693 ± 0.012 | 8.36 ± 1.03 | 23.0 ± 1.3 | 0.376 / 0.414 / 0.436 (2/3/3) |
| db2 skip | 0.744 ± 0.007 | **0.758 ± 0.005** | 7.94 ± 1.06 | **0.468 / 0.511 / 0.534** | **0.682 ± 0.005** | **0.698 ± 0.013** | 8.53 ± 1.25 | **21.6 ± 0.9** | **0.403 / 0.452 / 0.486** |
| sym4 skip | 0.741 ± 0.010 | 0.751 ± 0.010 | 7.76 ± 1.53 | 0.442 / 0.474 / 0.509 | 0.675 ± 0.008 | 0.684 ± 0.008 | 8.94 ± 0.32 | 22.8 ± 2.2 | 0.357 / 0.388 / 0.437 |

**Table 1.5b – KTU comparisons**

| Comparison | Split | Small @6 FP | Small @7 FP | Small @8 FP | Dice | Lesion F1 | FP / patient |
|---|---|---|---|---|---|---|---|
| db2 vs baseline (+MSL) | val | +0.044 [−0.009, +0.111] 0.95 | +0.057 [−0.003, +0.105] 0.97 | +0.052 [−0.006, +0.098] 0.96 | +0.003 (0.25) | **+0.027 (0.030)** | **−1.87 (0.005)** |
| | test | +0.011 [−0.035, +0.085] 0.83 | +0.066 [−0.013, +0.101] 0.94 | **+0.070 [+0.014, +0.108] 0.99** | +0.010 (0.12) | **+0.038 (<0.001)** | **−3.39 (<0.001)** |
| Haar vs baseline (+MSL) | val | +0.025 [−0.019, +0.088] 0.87 | +0.026 [−0.021, +0.079] 0.88 | +0.024 [−0.021, +0.077] 0.85 | +0.008 (0.25) | **+0.025 (<0.001)** | **−2.09 (0.001)** |
| | test | −0.017 [−0.061, +0.055] 0.49 | +0.027 [−0.041, +0.067] 0.71 | +0.021 [−0.026, +0.072] 0.85 | +0.003 (0.44) | **+0.033 (<0.001)** | **−3.56 (<0.001)** |
| sym4 vs baseline (+MSL) | val | +0.018 [−0.034, +0.073] 0.77 | +0.021 [−0.027, +0.074] 0.80 | +0.027 [−0.030, +0.072] 0.80 | −0.000 (0.80) | +0.019 (0.074) | **−2.06 (0.001)** |
| | test | −0.036 [−0.074, +0.036] 0.30 | +0.001 [−0.067, +0.055] 0.54 | +0.022 [−0.049, +0.066] 0.78 | +0.003 (0.87) | +0.024 (0.063) | **−2.98 (<0.001)** |
| db2 vs Haar (+MSL) | test | +0.027 [−0.017, +0.059] 0.92 | +0.038 [−0.001, +0.060] 0.97 | **+0.050 [+0.007, +0.060] 0.99** | **+0.007 (0.009)** | +0.005 (0.26) | +0.17 (0.46) |
| db2 vs sym4 (+MSL) | test | **+0.047 [+0.009, +0.087] 0.99** | **+0.064 [+0.017, +0.089] 1.00** | **+0.049 [+0.015, +0.085] 1.00** | **+0.007 (0.039)** | **+0.014 (0.028)** | −0.41 (0.41) |

**KTU per seed, test (Dice / FP per patient / small @7 FP):**
- **baseline:**
  - s1: 0.678 / **15.32** / not reached;
  - s2: 0.684 / 9.59 / 0.421;
  - s3: 0.654 / 10.86 / 0.352.
- **db2:**
  - s1: 0.681 / 9.18 / 0.462;
  - s2: 0.688 / 7.09 / 0.459;
  - s3: 0.678 / 9.32 / 0.436.
- Every db2 seed is above every baseline seed at 7 FP.
- Baseline s1 over-predicts, which inflates the FP-at-0.5 gains (−3.4 to −3.6) in Table 1.5b. The matched-FP comparisons are not affected, because s1 is simply missing from them.

**Cross-server check (same configuration, cartesian vs KTU, test Dice):**
- baseline + MSL: 0.671 ± 0.011 vs 0.672 ± 0.016;
- db2 + MSL: 0.682 ± 0.009 vs 0.682 ± 0.005.

db2 + MSL vs baseline + MSL, small recall @6 / 7 / 8 FP:

| Server | Val | Test |
|---|---|---|
| cartesian | −0.022 / +0.010 / +0.007 | +0.056 / +0.048 / +0.025 |
| KTU | +0.044 / +0.057 / +0.052 | +0.011 / +0.066 / +0.070 |

### 1.6 Contribution of the extra connection vs the wavelet filter

Small-lesion recall at 7 FP; FP per patient at threshold 0.5. The wavelet share is the wavelet model vs the plain skip; the connection share is plain vs baseline.

**Table 1.6 – Decomposing the gain**

| Setting | Split | Connection (plain − baseline) | Wavelet (db2 − plain) | Wavelet (Haar − plain) | Total (db2 − baseline) | Total (Haar − baseline) |
|---|---|---|---|---|---|---|
| r2, single models (cartesian) | val, small @7 | +0.026 (P 0.93) | +0.015 (P 0.51) | +0.027 (P 0.82) | +0.041 (P 0.92) | **+0.053 (CI > 0)** |
| | test, small @7 | +0.014 (P 0.86) | +0.023 (P 0.72) | +0.025 (P 0.88) | +0.037 (P 0.96) | +0.039 (P 0.97) |
| | val, FP / pt | **+1.26 (p 0.013)** | **−1.48 (p 0.002)** | **−1.43 (p 0.011)** | −0.22 (n.s.) | −0.17 (n.s.) |
| | test, FP / pt | **+1.61 (p 0.0015)** | **−1.94 (p 0.008)** | **−1.48 (p 0.020)** | −0.33 (n.s.) | +0.12 (n.s.) |
| | test, Dice | −0.005 (n.s.) | **+0.010 (p 0.043)** | +0.002 (n.s.) | +0.005 (n.s.) | −0.003 (n.s.) |
| r2, two vs two models (cartesian) | val, small @7 | **+0.063 (CI > 0)** | −0.013 (P 0.30) | +0.002 (P 0.60) | **+0.050 (CI > 0)** | **+0.065 (CI > 0)** |
| | test, small @7 | +0.019 (P 0.86) | +0.019 (P 0.89) | **+0.026 (CI > 0)** | **+0.038 (CI > 0)** | **+0.045 (CI > 0)** |
| | val, FP / pt | +0.91 (p 0.052) | **−1.09 (p 0.011)** | **−1.19 (p 0.011)** | −0.19 (n.s.) | −0.28 (n.s.) |
| | test, FP / pt | **+1.15 (p 0.003)** | **−1.74 (p 0.003)** | **−1.11 (p 0.015)** | −0.59 (n.s.) | +0.05 (n.s.) |
| r1, single models (earlier server) | val, small @7 | +0.015 (P 0.79) | +0.054 (P 0.93) | −0.016 (P 0.22) | **+0.068 (CI > 0)** | −0.001 |
| | test, small @7 | −0.004 (P 0.69) | +0.043 (P 0.95) | −0.022 (P 0.11) | **+0.039 (CI > 0)** | −0.026 |
| | test, FP / pt | **+1.62 (p < 0.001)** | **+1.27 (p 0.046)** | +0.95 (n.s.) | **+2.89 (p < 0.001)** | **+2.58 (p < 0.001)** |

**What this shows:**
- **Under recipe r2:**
  - Most of the small-lesion gain at matched FP comes from the extra stage-1 connection. The plain skip alone gives +0.06 on val with two models (CI > 0) and +0.02 on test (n.s.).
  - The connection adds false-positive lesions: +0.9 to +1.6 per patient, significant in three of the four tests (two-model val: p = 0.052).
  - The db2 and Haar filters remove those extra false positives (−1.1 to −1.9 per patient, significant in all eight val/test × one/two-model tests) without losing Dice. db2 single models even gain +0.010 test Dice over plain (p = 0.043).
  - On test, the wavelet adds a further +0.015 to +0.026 small-lesion recall at matched FP. This is significant only for Haar with two models, and validation does not show it.
  - sym4 removes FP on test only (−1.05, p = 0.042) and adds no matched-FP recall.
- **Under recipe r1, the picture differs:**
  - The plain connection gave no matched-FP gain, and db2 gave +0.04 to +0.06 over plain.
  - But all r1 skip variants produced *more* FP than the baseline at 0.5.
  - The r1 db2-vs-plain lead was replicated in direction on seeds 4–6, at about half the size (Table 1.2b).

### 1.7 Suggested figures (section 1)

1. **FROC curves.** Small-lesion recall vs FP lesions per patient, val and test panels.
   - Curves: baseline, plain, Haar, db2, sym4 (r2).
   - Mean over seeds, with seed range shaded.
   - Data: `sweep_summary.csv` in each source directory.
2. **Forest plot.** Matched-FP small-recall differences with 95% bootstrap CIs (Tables 1.1c and 1.3b).
   - Rows: comparisons. Columns: val / test. Colour: FP level.
3. **Decomposition chart (Table 1.6).** Stacked or grouped bars of "connection" vs "wavelet" contributions, for small recall and FP / patient.
4. **Paired dot plot.** FP per patient for plain vs db2 / Haar (22 test patients), lines joining paired patients.
5. **Per-seed strip plot.** Test small recall at 7 FP for baseline vs db2, on cartesian and KTU side by side, to show seed and server consistency.
6. **Qualitative overlays.** A few test slices with small lesions found by db2 / Haar and missed by the baseline, plus FP blobs of the plain skip that the wavelet variant removes.

---

## 2. Additional wavelet-based methods

### 2.1 Wavelet-based decoder upsampling (Exp 5 + Exp 6)

**Method:**
- Each of the 5 decoder upsamplings (transposed convolution) is replaced by an inverse wavelet transform.
- The decoder supplies the coarse band (1×1×1 conv → LLL). The 7 detail bands come from a per-channel analysis filter bank applied to the encoder features at the target resolution.
- Variants:
  - fixed filters (Haar 2-tap, db2 4-tap, sym4 8-tap; periodic boundaries for db2 / sym4);
  - trainable filters initialised from the wavelet (`_learn`);
  - a trainable random 2-tap filter bank as the control (`rand_learn`).
- All variants have about 2.7M fewer parameters than the baseline. `sym4_learn` has +3.5M parameters for its 8³ filters.

Group `decoder`. Server: earlier server. Recipe r2. Seeds 1–3. Reference: baseline r2 from the earlier server. Source: `results/exp6_{val,test}`.

**Table 2.1a – Single models (mean ± sd over 3 seeds)**

| Decoder | Val Dice | Val small @8 FP (reach) | Test Dice | Test lesion F1 | Test FP / pt | Test HD95 | Test ASSD | Test small @0.5 | Test small @7 / 8 FP (reach) |
|---|---|---|---|---|---|---|---|---|---|
| Baseline (transposed conv) | 0.758 ± 0.005 | 0.390 | 0.689 ± 0.004 | 0.680 ± 0.001 | 7.97 ± 0.57 | 24.8 ± 0.7 | 3.56 ± 0.10 | 0.342 ± 0.025 | 0.318 / 0.342 (3/3) |
| Haar fixed | 0.760 ± 0.003 | 0.432 | 0.689 ± 0.007 | 0.676 ± 0.012 | 8.41 ± 2.06 | 24.8 ± 2.4 | 3.58 ± 0.53 | 0.355 ± 0.016 | 0.338 / 0.383 (**2/2**) |
| Haar trainable | 0.759 ± 0.001 | 0.425 | 0.687 ± 0.006 | 0.670 ± 0.006 | 8.86 ± 1.57 | 24.8 ± 1.4 | 3.58 ± 0.14 | 0.371 ± 0.042 | 0.328 / 0.348 (2/3) |
| db2 fixed | 0.762 ± 0.003 | 0.391 (2) | 0.687 ± 0.006 | 0.671 ± 0.017 | 7.95 ± 1.98 | 23.9 ± 0.3 | 3.41 ± 0.21 | 0.327 ± 0.031 | 0.324 / 0.340 (3/3) |
| db2 trainable | 0.765 ± 0.006 | 0.418 | **0.673 ± 0.013** | 0.665 ± 0.007 | 8.67 ± 0.49 | 26.2 ± 2.5 | 4.27 ± 0.92 | 0.345 ± 0.035 | 0.303 / 0.323 (3/3) |
| sym4 fixed | 0.757 ± 0.006 | 0.410 (2) | 0.681 ± 0.016 | 0.683 ± 0.012 | 7.67 ± 1.16 | 25.9 ± 2.2 | 4.22 ± 0.93 | 0.348 ± 0.050 | 0.329 / 0.355 (3/3) |
| sym4 trainable | 0.763 ± 0.004 | 0.388 (2) | **0.679 ± 0.011** | 0.668 ± 0.005 | 8.41 ± 1.50 | 25.4 ± 1.7 | 4.08 ± 0.71 | 0.344 ± 0.030 | 0.310 / 0.338 (2/3) |
| Random trainable (control) | 0.762 ± 0.003 | 0.383 | 0.683 ± 0.000 | 0.676 ± 0.010 | 8.42 ± 1.07 | 25.3 ± 0.4 | 4.10 ± 0.32 | 0.357 ± 0.021 | 0.330 / 0.349 (3/3) |

**Table 2.1b – Comparisons, seeds 1–3, and the replication**

| Comparison | Seeds | Split | Small @6 FP | Small @7 FP | Small @8 FP | Dice (p) | Lesion F1 (p) |
|---|---|---|---|---|---|---|---|
| Haar fixed vs baseline | 1–3 | val | +0.016 (P 0.87) | +0.028 (P 0.88) | +0.043 [−0.010, +0.097] 0.93 | +0.001 (0.90) | +0.002 (0.73) |
| | | test | +0.017 (P 0.77) | +0.021 (P 0.80) | +0.042 [−0.022, +0.055] 0.81 | −0.000 (0.95) | −0.004 (0.68) |
| Haar fixed vs random control | 1–3 | val | +0.018 (P 0.89) | +0.021 (P 0.89) | +0.049 [−0.012, +0.092] 0.94 | −0.002 (0.47) | +0.002 (0.87) |
| | | test | +0.000 (P 0.61) | +0.009 (P 0.67) | +0.035 [−0.028, +0.049] 0.70 | +0.006 (0.85) | +0.000 (0.92) |
| Haar trainable vs Haar fixed | 1–3 | test | −0.004 | −0.010 | −0.035 | −0.002 (0.61) | −0.005 (0.61) |
| db2 trainable vs baseline | 1–3 | test | −0.003 | −0.014 | −0.019 | **−0.016 (0.019)** | **−0.015 (0.036)** |
| sym4 trainable vs baseline | 1–3 | test | −0.004 | −0.008 | −0.004 | **−0.011 (0.028)** | −0.012 (0.092) |
| db2 fixed vs baseline | 1–3 | test | +0.000 | +0.006 | −0.002 | −0.002 (0.52) | −0.009 (0.32) |
| sym4 fixed vs baseline | 1–3 | test | +0.003 | +0.011 | +0.013 | −0.008 (0.13) | +0.003 (0.88) |
| **Haar fixed vs baseline** | **4–6** | val | **+0.030 [+0.005, +0.089]** | **+0.050 [+0.005, +0.089]** | **+0.052 [+0.006, +0.098]** | **+0.008 (0.021)** | **+0.020 (0.016)** |
| | | test | +0.010 (P 0.71) | +0.017 (P 0.73) | +0.002 (P 0.66) | −0.004 (0.31) | +0.005 (0.75) |
| **Random vs baseline** | **4–6** | test | +0.033 (P 0.97) | **+0.054 [+0.007, +0.073]** | **+0.038 [+0.011, +0.071]** | −0.000 (0.78) | +0.015 (0.22) |
| **Haar fixed vs random** | **4–6** | test | −0.023 [−0.054, +0.006] 0.05 | **−0.037 [−0.055, −0.005] 0.01** | **−0.035 [−0.064, −0.005] 0.01** | −0.004 (0.31) | −0.010 (0.054) |
| Haar fixed vs baseline | 1–6 | val | +0.020 (P 0.97) | +0.039 (P 0.97) | **+0.047 [+0.005, +0.095]** | **+0.005 (0.014)** | +0.011 (0.090) |
| | | test | +0.016 (P 0.78) | +0.018 (P 0.85) | +0.019 (P 0.81) | −0.002 (0.32) | +0.000 (0.90) |
| Random vs baseline | 1–6 | test | **+0.030 [+0.002, +0.061]** | **+0.033 [+0.001, +0.053]** | +0.022 (P 0.96) | −0.003 (0.59) | +0.005 (0.44) |
| Haar fixed vs random | 1–6 | test | −0.014 (P 0.10) | −0.015 (P 0.14) | −0.003 (P 0.21) | +0.001 (0.61) | −0.005 (0.21) |

**Test small recall @8 FP by seed set** (groups `decoder`, `decoder_rep`, `decoder_6`):

| Seeds | Baseline | Haar fixed | Random |
|---|---|---|---|
| 1–3 | 0.342 | 0.383 | 0.349 |
| 4–6 | 0.351 | 0.353 | 0.388 |
| 1–6 | 0.346 | 0.365 | 0.369 |

Test Dice, seeds 1–6: baseline 0.692 ± 0.005, Haar 0.690 ± 0.006, random 0.689 ± 0.007.

**Table 2.1c – 3-seed ensembles, test** (from `results/exp6_ensemble/summary.md`; earlier server)

Lesion F1 in this table is *pooled over patients*, so it is not comparable with the per-patient F1 elsewhere.

| Decoder | Ensemble Dice | Pooled lesion F1 | FP / pt | Small recall @0.5 | Δ Dice vs baseline ensemble (after val-chosen component removal; p) |
|---|---|---|---|---|---|
| Baseline | 0.7000 | 0.734 | 6.41 | 0.325 | – |
| Haar fixed | 0.7011 | 0.729 | 7.55 | 0.350 | +0.0015 (0.98) |
| Haar trainable | 0.6963 | 0.736 | 7.14 | 0.371 | −0.0036 (0.70) |
| db2 fixed | 0.6963 | 0.727 | 6.86 | 0.325 | −0.0037 (0.42) |
| db2 trainable | 0.6798 | 0.712 | 7.68 | 0.329 | **−0.0203 (0.008)** |
| sym4 fixed | 0.6905 | 0.726 | 6.68 | 0.343 | −0.0096 (0.16) |
| sym4 trainable | 0.6899 | 0.717 | 7.14 | 0.336 | **−0.0099 (0.036)** |
| Random (control) | 0.6905 | 0.731 | 7.23 | 0.357 | −0.0105 (0.19) |

**Why the decoder was not developed further:**
- Dice is never above the baseline. The trainable db2 and sym4 decoders are significantly worse (−0.016 and −0.011 test Dice).
- The one promising signal (fixed Haar, seeds 1–3: +0.04 small recall at 8 FP on both splits, above the random control) did not replicate:
  - on seeds 4–6 the random-filter control beat Haar on test (−0.035 to −0.037, CI < 0);
  - over 6 seeds Haar and random are equal.
- So the extra encoder-to-decoder information path, not the wavelet structure, explains any small-lesion effect.
- Trainable filters never beat fixed filters.
- One fixed-Haar seed (s2) never reaches 6–8 FP on test, so the seed 1–3 lead at 8 FP rests on two seeds.

**Missing:**
- Random controls with filter length matched to db2 / sym4 (`waveup_rand4_learn_r2`, `waveup_rand8_learn_r2`).
  - rand4: trained on **cartesian** (best val Dice during training 0.763 / 0.764 / 0.764) but never evaluated.
  - rand8: paused at epochs 4 / 3 / 1 (about 12.5 h per run). See `PENDING_RUNS.md`.
- Because they are cartesian runs, they could only be compared with the cartesian baseline r2, not with the Exp 6 decoders.

**Suggested figures:**
- Per-seed plot of test small recall @8 FP for the three arms over seeds 1–6, splitting seeds 1–3 vs 4–6 to show regression to the mean.
- Bar chart of test Dice for fixed vs trainable for each family.

### 2.2 Wavelet-based high-frequency (HF) loss (Exp 3, Exp 4, Exp 8)

**Loss:**

  L_HF = Σ_levels Σ_7 detail bands |HF(p) − HF(y)| / (Σ|HF(p)| + Σ|HF(y)| + 1)

- p = sigmoid probability, y = binary mask.
- 3 levels; each next level is computed on the LLL band of the previous one.
- Haar uses the exact 2×2×2 transform; db2 / sym4 use the separable periodic transform.
- The weight was fixed at 1.0 *a priori* and never tuned.

**Table 2.2a – Loss configurations**

| Run name | Recipe | Server | Loss |
|---|---|---|---|
| `baseline` | r1 | earlier | Dice |
| `baseline_dicebce` | r1 | earlier | Dice + BCE (MONAI `DiceCELoss`, λ_Dice = λ_CE = 1) |
| `baseline_dicebce_hf1` | r1 | earlier | Dice + BCE + 1.0 × L_HF (Haar) |
| `baseline_r2` | r2 | earlier | Dice |
| `baseline_r2_hf1` | r2 | earlier | Dice + 1.0 × L_HF (Haar). **No BCE.** |
| `baseline_r2_hf1db2` | r2 | earlier | Dice + 1.0 × L_HF (db2) |
| `baseline_r2_hf1sym4` | r2 | earlier | Dice + 1.0 × L_HF (sym4) |

**Table 2.2b – Single models (mean ± sd over 3 seeds)**

Groups `loss_r1` and `loss_r2`. Sources: `results/exp3_*`, `results/exp8_*`.

| Model | Val Dice | Val HD95 | Val ASSD | Val small @8 FP | Test Dice | Test lesion F1 | Test lesion precision | Test FP / pt | Test HD95 | Test ASSD | Test small @0.5 | Test small @6 / 7 / 8 FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 Dice | 0.748 ± 0.013 | 20.1 | 2.71 | 0.377 | 0.680 ± 0.010 | 0.685 | 0.721 | 6.61 ± 0.94 | 21.9 ± 0.8 | 3.30 | 0.319 | 0.301 / 0.340 / 0.356 |
| r1 Dice + BCE | 0.751 ± 0.005 | 17.8 | 2.41 | 0.358 | 0.683 ± 0.011 | 0.679 | 0.698 | 8.21 ± 2.29 | 23.0 ± 2.0 | 3.27 | 0.330 | 0.279 / 0.299 / 0.327 |
| r1 Dice + BCE + HF (Haar) | 0.757 ± 0.008 | 17.1 | 2.44 | 0.375 | 0.678 ± 0.009 | 0.682 | 0.719 | 6.61 ± 2.04 | 23.3 ± 1.2 | 3.54 | 0.317 | 0.293 / 0.330 / 0.356 |
| r2 Dice | 0.758 ± 0.005 | 19.8 | 2.48 | 0.390 | 0.689 ± 0.004 | 0.680 | 0.701 | 7.97 ± 0.57 | 24.8 ± 0.7 | 3.56 | 0.342 | 0.286 / 0.318 / 0.342 |
| r2 Dice + HF (Haar) | **0.765 ± 0.006** | **17.7** | **2.29** | **0.424** | 0.691 ± 0.008 | 0.680 | 0.696 | 8.18 ± 1.93 | 24.5 ± 0.9 | 3.43 | 0.344 | 0.299 / 0.312 / 0.342 |
| r2 Dice + HF (db2) | 0.761 ± 0.010 | 19.7 | 2.51 | 0.408 | 0.683 ± 0.004 | 0.690 | **0.739** | 6.23 ± 1.46 | 25.0 ± 0.9 | 3.62 | 0.324 | 0.316 / 0.349 / 0.367 |
| r2 Dice + HF (sym4) | 0.760 ± 0.003 | 18.9 | 2.49 | 0.402 | **0.691 ± 0.011** | 0.687 | 0.738 | **5.97 ± 1.00** | **23.6 ± 1.7** | **3.15** | 0.308 | 0.306 / 0.338 / 0.369 |

**Table 2.2c – Comparisons**

| Comparison | Split | Small @6 / 7 / 8 FP diff (P > 0) | Dice (p) | FP / pt (p) | HD95 mm (p) |
|---|---|---|---|---|---|
| r1 Dice+BCE vs Dice | val | −0.005 / −0.022 / −0.019 (0.40 / 0.29 / 0.20) | +0.002 (0.33) | +0.54 (0.39) | −2.30 (0.14) |
| | test | −0.023 / −0.041 / −0.029 (0.04 / 0.04 / 0.07) | +0.003 (0.90) | **+1.61 (0.001)** | +1.06 (0.46) |
| r1 Dice+BCE+HF vs Dice | val | +0.003 / +0.004 / −0.002 | +0.009 (0.081) | −0.67 (0.34) | −3.02 (0.13) |
| | test | −0.008 / −0.010 / +0.000 | −0.001 (0.90) | +0.00 (0.92) | +1.38 (0.085) |
| r1 Dice+BCE+HF vs Dice+BCE | test | +0.015 / +0.031 / +0.029 (0.93 / 0.93 / 0.86) | −0.005 (0.55) | **−1.61 (0.005)** | +0.32 (0.59) |
| r2 HF Haar vs Dice | val | +0.030 / **+0.043** / **+0.034** (0.95 / 0.99 / 0.99) | +0.007 (0.25) | −0.39 (0.33) | −2.07 (0.20) |
| | test | +0.013 / −0.005 / +0.000 (0.56 / 0.51 / 0.47) | +0.002 (0.61) | +0.21 (0.33) | −0.37 (0.50) |
| r2 HF db2 vs Dice | val | **+0.025** / +0.030 / +0.018 (0.98 / 0.96 / 0.89) | +0.002 (0.42) | **−1.43 (0.001)** | −0.12 (0.76) |
| | test | +0.031 / +0.032 / +0.026 (0.90 / 0.94 / 0.92) | −0.007 (0.34) | **−1.74 (<0.001)** | +0.16 (0.46) |
| r2 HF sym4 vs Dice | val | −0.003 / +0.015 / +0.012 | +0.002 (0.37) | **−1.33 (0.007)** | −0.94 (0.70) |
| | test | +0.021 / +0.020 / +0.027 (0.83 / 0.89 / 0.89) | +0.002 (0.46) | **−2.00 (0.001)** | −1.21 (0.98) |
| r2 HF db2 vs HF Haar | val | −0.005 / −0.013 / −0.016 | −0.005 (0.18) | **−1.04 (0.018)** | +1.96 (0.067) |
| | test | +0.018 / +0.037 / +0.026 | **−0.008 (0.039)** | **−1.95 (<0.001)** | +0.53 (0.20) |
| r2 HF sym4 vs HF Haar | val | −0.033 / **−0.029** / **−0.022** (0.08 / 0.04 / 0.03) | −0.005 (0.80) | −0.94 (0.053) | +1.13 (0.37) |
| | test | +0.008 / +0.025 / +0.027 | +0.001 (0.85) | **−2.21 (<0.001)** | −0.85 (0.85) |

Bold small-recall entries in the "r2 HF Haar vs Dice" and "r2 HF db2 vs Dice" rows have CI > 0.

**Table 2.2d – 3-seed ensembles, test** (earlier server; `results/r2_ensemble`, `results/exp8_ensemble`, `results/ensemble`; pooled lesion metrics)

| Model | Ensemble Dice | Δ vs Dice-loss ensemble of the same recipe (after val-chosen component removal; p) |
|---|---|---|
| r1 Dice | 0.6841 | – |
| r1 Dice + BCE | 0.6930 | +0.0089 (0.42) |
| r1 Dice + BCE + HF | 0.6923 | +0.0082 (1.00) |
| r2 Dice | 0.7000 | – (vs r1 Dice ensemble: **+0.0159, p = 0.025**) |
| r2 Dice + HF Haar | 0.7023 | +0.0020 (0.92) |
| r2 Dice + HF db2 | 0.6985 | −0.0018 (0.80) |
| r2 Dice + HF sym4 | 0.7016 | +0.0015 (0.57) |

**What it shows:**
- **No loss variant changes Dice.** Every difference is below 0.009 and n.s.
- **Boundary metrics:**
  - The Haar HF loss lowers val HD95 / ASSD (−2.1 mm / −0.19 mm, n.s.), but not on test.
  - No HF variant changes test HD95 significantly.
- **Small lesions:**
  - The Haar HF loss improves small recall at matched FP on val (CI > 0 at 7–8 FP), but not on test (−0.005 to +0.013).
  - db2 and sym4 HF losses make the model more conservative: fewer FP at 0.5 (−1.3 to −2.0, significant) and lower small recall at 0.5. At matched FP they are slightly positive on test but n.s.
- **Dice + BCE (r1)** gives more FP and slightly lower small recall on test.
- **The large gain of this period came from recipe r2 and ensembling, not from the loss.** Recipe r2 vs r1 (single models): test Dice +0.0097 (p = 0.092); 3-seed ensemble +0.016 (p = 0.025).

**Missing:** `exp8r1` (Dice + BCE + HF with db2 / sym4 under r1) was planned as optional and not run.

**Suggested figures:**
- Grouped bars of test Dice / HD95 / ASSD per loss.
- FROC panel with the four r2 losses.
- Val vs test scatter of the matched-FP small-recall difference, showing the val-only effect.

### 2.3 Wavelet-based MRI slice-thickness augmentation (Phase A1 + Phase B)

**Motivation (Phase A1)**

Measure: sym4 level-1 detail energy along the slice axis (axis 2), divided by the mean of the two in-plane axes, as the median per scan group. Source: `results/phaseA/A1_sharpness_by_thickness_sym4.csv`. Scans: train + val (93 scans, of which 88 have a known thickness).

| Slice thickness | Scans | Axis-2 detail ratio, level 1 | Level 2 |
|---|---|---|---|
| 2 mm | 10 | 0.291 | 0.407 |
| 2.3 mm (Achieva dStream) | 20 | 0.241 | 0.340 |
| **3 mm (Ingenia, dominant in training)** | 49 | **0.095** | 0.206 |
| 4 mm | 3 | 0.047 | 0.092 |
| 5 mm | 5 | 0.125 | 0.219 |
| "2.0" (one GE Optima scan; its thick axis is axis 0) | 1 | 0.882 (axis 0: 0.403) | – |
| unknown | 5 | 0.221 | 0.346 |

**Slice thickness per split** (`MSLesSeg_Dataset/info_dataset/patient_scanners_info/patient_scanners_info_FLAIR.csv`):

| Split | 2 mm | 2.3 mm | 3 mm | 4 mm | 5 mm | unknown |
|---|---|---|---|---|---|---|
| Train (75) | 4 | 13 | **47** | 2 | 4 | 5 |
| Val (18) | 7 | 7 | 2 | 1 | 1 | 0 |
| Test (22) | 7 | 5 | 3 | 4 | 3 | 0 |

- Test has 55% thin (≤ 2.3 mm) and 32% thick (≥ 4 mm) scans. Training is 63% 3 mm.
- Thin test scans are therefore *sharper* along the slice axis than most training data, and thick test scans are blurrier.

**Implementation** (`wavelet_aug.py`, `train.py --wav_aug sym4`):
- **Training:** `RandWaveletSliceDegradationd`.
  - Applied per crop with p = 0.5, after the flips and before the intensity augmentation.
  - Axis: the slice axis 2 with p = 0.9; each in-plane axis with p = 0.05.
  - Transform: 1-D sym4 DWT along that axis, 2 levels, symmetric extension.
  - Gains: level-1 detail × g1, g1 ~ U(0, 1); level-2 detail × g2, g2 ~ U(g1, 1). Then inverse DWT.
  - Background kept at 0; image only, never the label.
  - Otherwise recipe r2, binary labels.
- **Test-time harmonisation:** `harmonise`.
  - Per scan, the axis-2 detail ratios at levels 1–2 are measured inside the brain mask eroded by 6 voxels.
  - Gains g_l = min(1, √(target_l / ratio_l)), iterated 3 times. Attenuation only, never amplification.
  - Target = training-set median ratio (75 train scans, `results/phaseB/harmonise_reference_*.json`): sym4 0.112 / 0.376; db2 0.178 / 0.374; Haar 0.381 / 0.551.

**Results**

Group `wavaug`. Server: cartesian. Seeds 1–3. Reference: baseline r2 on cartesian. Sources: `results/phaseB_*`, `results/phaseB/B1_vs_B0.csv`.

**Table 2.3a – Training augmentation vs baseline**

| Model | Val Dice | Val lesion F1 | Val FP / pt | Test Dice | Test lesion F1 | Test lesion recall | Test FP / pt | Test HD95 | Test small @6 / 7 / 8 FP |
|---|---|---|---|---|---|---|---|---|---|
| Baseline r2 | 0.753 ± 0.006 | 0.726 ± 0.013 | 6.52 ± 0.06 | **0.693 ± 0.004** | 0.688 ± 0.001 | 0.727 ± 0.010 | 7.24 ± 0.49 | 23.1 ± 1.4 | 0.320 / 0.342 / 0.364 |
| + sym4 slice augmentation | 0.755 ± 0.004 | 0.733 ± 0.003 | 6.52 ± 0.18 | 0.689 ± 0.005 | 0.683 ± 0.008 | 0.716 ± 0.017 | 7.12 ± 0.56 | 23.9 ± 1.0 | 0.314 / 0.336 / 0.357 |

| Augmentation − baseline | Val | Test |
|---|---|---|
| Dice | +0.002 [−0.004, +0.011], p = 0.83 | **−0.0037 [−0.0061, −0.0016], p = 0.014** (7 / 22 patients better) |
| Lesion F1 | +0.006, p = 0.52 | −0.005, p = 0.31 |
| Lesion recall | +0.005, p = 0.55 | −0.011, p = 0.064 |
| FP / patient | 0.00, p = 0.57 | −0.12, p = 0.97 |
| HD95 | +0.21 mm, p = 0.11 | **+0.76 mm, p = 0.011** |
| Small @6 / 7 / 8 FP | −0.018 / −0.004 / +0.003 (P 0.24 / 0.40 / 0.52) | −0.006 / −0.007 / −0.007 (P 0.43 / 0.26 / 0.24) |

**Table 2.3b – Test Dice by slice thickness** (seed-mean per patient)

| Test scans | n | Baseline Dice | Augmentation − baseline | Patients improved |
|---|---|---|---|---|
| 2–2.3 mm | 12 | 0.724 | −0.0031 (p = 0.052) | 3 / 12 |
| 3 mm | 3 | 0.707 | −0.0028 | 2 / 3 |
| 4–5 mm | 7 | **0.634** | −0.0052 (p = 0.16) | 2 / 7 |

The thick-slice scans are the hardest (baseline Dice 0.634). The augmentation was meant for them, and it does not help them.

**Table 2.3c – Test-time harmonisation**

Validation only, single model `baseline_r2_s1`, cartesian. Sources: `results/phaseB/harm_val_*`.

| Harmonisation | Val Dice | Lesion F1 | Lesion recall | FP / pt | Small recall @0.5 | HD95 |
|---|---|---|---|---|---|---|
| None | 0.7463 | 0.7397 | 0.7546 | 6.44 | 0.373 | 20.05 |
| sym4 | 0.7463 | 0.7371 | 0.7440 | 6.17 | 0.348 | 20.10 |
| db2 | 0.7450 | 0.7365 | 0.7498 | 6.44 | 0.367 | 20.98 |
| Haar | 0.7464 | 0.7407 | 0.7484 | 6.22 | 0.367 | 20.02 |

**What it shows:**
- Slice thickness is clearly visible in the wavelet bands: a 3× difference in slice-axis detail between 2 mm and 3 mm scans.
- Simulating thicker slices in training does not improve validation and slightly *lowers* test Dice (−0.004, p = 0.014) and boundary accuracy (HD95 +0.8 mm).
- Harmonisation at test time changes Dice by at most 0.0013 on validation, so it was not taken further.
- Likely reasons:
  - The augmentation only removes detail, while most test scans are *thinner* (sharper) than training.
  - The lesion-level errors are dominated by other factors (boundary errors and lesion load), not scanner sharpness.

**Missing:**
- Haar / db2 augmentation (`phaseB1all`) and a non-wavelet blur control. Both were planned only if sym4 gained on val, so they were not run.
- Harmonisation on test or on other seeds.

**Suggested figures:**
- Box plot of the axis-2 detail ratio per slice thickness, with the training median line.
- Bar chart of test Dice by thickness group, baseline vs augmentation.
- One example scan before / after the augmentation (sagittal view).

---

## 3. Lesion size- and boundary-aware segmentation

### 3.1 Multi-size labels (MSL; Shang et al. 2025)

**Implementation** (`lesion_labels.py`, `train.py --labels msl`):
- Each lesion (26-connected GT component; 1 mm isotropic, so voxels = mm³) is labelled by its volume:
  - 1 = small, < 40 mm³;
  - 2 = medium, 40 to < 103 mm³;
  - 3 = large, ≥ 103 mm³;
  - 0 = background.
  - These are Shang et al. Eq. 7 for MSLesSeg.
- Labels are computed on the whole resampled volume, before cropping.
- Network: 4-channel softmax.
- Loss: MONAI `DiceLoss(softmax=True, to_onehot_y=True, include_background=True)`.
- Lesion probability = 1 − P(background), thresholded at 0.5.
- Recipe r2, otherwise unchanged.

**First attempt failed:**
- It used `include_background=False`. The network labelled about a third of the volume "medium", because crops often lack some size classes.
- Result: val Dice 0.010 (baseline) and 0.008 (db2); 137 and 1,223 FP lesions per case.
- These rows remain in `results/phaseC_*` and `*_FAILEDMSL`. Exclude them.
- The rerun with `include_background=True` is reported below.

Group `msl` (cartesian, seeds 1–3; references baseline r2 and db2 skip r2 on cartesian). KTU results with all families: Table 1.5a.

**Table 3.1a – Multi-size labels, single models (cartesian)**

| Model | Val Dice | Val lesion F1 | Val FP / pt | Val small @0.5 | Val small @6 / 7 / 8 FP | Test Dice | Test lesion F1 | Test lesion recall | Test lesion precision | Test FP / pt | Test HD95 | Test small @0.5 | Test small @6 / 7 / 8 FP (reach) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (binary) | 0.753 ± 0.006 | 0.726 ± 0.013 | 6.52 ± 0.06 | 0.354 | 0.335 / 0.373 / 0.399 | **0.693 ± 0.004** | 0.688 ± 0.001 | 0.727 | 0.714 | 7.24 ± 0.49 | 23.1 | 0.350 | 0.320 / 0.342 / 0.364 |
| Baseline + MSL | 0.740 ± 0.002 | 0.752 ± 0.008 | 7.72 ± 0.83 | 0.500 | 0.449 / 0.474 / 0.506 | 0.671 ± 0.011 | 0.670 ± 0.008 | 0.748 | 0.665 | 10.17 ± 0.96 | 25.0 | 0.474 | 0.357 / 0.380 / 0.423 (2/3/3) |
| db2 skip (binary) | 0.754 ± 0.002 | 0.749 ± 0.007 | 6.30 ± 1.22 | 0.384 | 0.365 / 0.414 / 0.421 | **0.698 ± 0.004** | 0.701 ± 0.013 | 0.734 | 0.722 | 6.91 ± 1.42 | 22.1 | 0.379 | 0.350 / 0.380 / 0.396 |
| db2 skip + MSL | 0.739 ± 0.009 | 0.755 ± 0.007 | 7.76 ± 0.90 | 0.515 | 0.427 / 0.485 / 0.513 | 0.682 ± 0.009 | 0.688 ± 0.012 | 0.762 | 0.682 | 8.92 ± 1.56 | 22.4 | 0.476 | **0.414 / 0.428 / 0.448** (2/2/3) |

**Medium / large recall at 0.5, test:**
- baseline 0.721 / 0.936; baseline + MSL 0.765 / 0.941;
- db2 0.718 / 0.935; db2 + MSL 0.761 / 0.943.

**Table 3.1b – Multi-size label comparisons (cartesian)**

| Comparison | Split | Small @6 FP | Small @7 FP | Small @8 FP | Dice (p) | Lesion F1 (p) | FP / pt (p) |
|---|---|---|---|---|---|---|---|
| Baseline + MSL vs baseline | val | **+0.114 [+0.040, +0.160]** | **+0.101 [+0.042, +0.161]** | **+0.108 [+0.039, +0.165]** | −0.012 (0.11) | **+0.026 (0.030)** | +1.20 (0.088) |
| | test | **+0.037 [+0.003, +0.084]** | +0.037 [+0.000, +0.090] 0.98 | +0.059 [−0.003, +0.096] 0.97 | **−0.022 (0.007)** | −0.019 (0.26) | **+2.92 (<0.001)** |
| db2 + MSL vs baseline + MSL | val | −0.022 (P 0.38) | +0.010 (P 0.53) | +0.007 (P 0.64) | −0.001 (0.64) | +0.003 (0.44) | +0.04 (0.83) |
| | test | **+0.056 [+0.004, +0.099]** | +0.048 [−0.002, +0.093] 0.97 | +0.025 [−0.007, +0.089] 0.94 | +0.010 (0.12) | +0.018 (0.16) | −1.24 (0.13) |
| db2 + MSL vs db2 | val | +0.062 (P 0.93) | +0.070 (P 0.97) | **+0.092 [+0.020, +0.136]** | −0.014 (0.11) | +0.006 (0.42) | **+1.46 (0.020)** |
| | test | +0.063 (P 0.97) | **+0.048 [+0.005, +0.092]** | **+0.053 [+0.007, +0.097]** | **−0.016 (<0.001)** | −0.013 (0.44) | **+2.02 (0.002)** |
| db2 + MSL vs baseline | val | **+0.092** | **+0.111** | **+0.115** (all CI > 0) | **−0.013 (0.024)** | **+0.029 (0.018)** | **+1.24 (0.031)** |
| | test | **+0.094 [+0.051, +0.123]** | **+0.085 [+0.053, +0.120]** | **+0.084 [+0.053, +0.122]** | −0.011 (0.11) | −0.000 (0.85) | **+1.68 (0.001)** |

**Table 3.1c – Validation-tuned thresholds** (`results/phaseCmsl/val_threshold.csv`, cartesian, test)

Thresholds are chosen per run on validation and applied to test. p = Wilcoxon vs baseline r2 at its own threshold.

| Model | Test Dice @0.5 | Test Dice @val-best-Dice threshold (p) | Lesion F1 / FP / small recall @val-best-F1 threshold |
|---|---|---|---|
| Baseline r2 | 0.693 | 0.693 | 0.700 / 5.02 / 0.287 |
| db2 skip | 0.698 | 0.697 (0.23) | 0.710 / 5.80 / 0.345 |
| Baseline + MSL | 0.671 | **0.667 (0.007)** | 0.680 / 8.06 / 0.419 |
| db2 + MSL | 0.682 | 0.682 (0.11) | 0.698 / 7.09 / 0.419 |

Threshold tuning does not recover the Dice loss of multi-size labels.

**What it shows:**
- Multi-size labels give the largest small-lesion gain of any single change:
  - +0.10 to +0.11 on val (CI > 0) and +0.04 to +0.06 on test, against the binary baseline;
  - the gain is consistent across seeds and servers (KTU baseline + MSL: test small @8 FP 0.415).
- The cost is −0.022 test Dice (p = 0.007) and about +3 FP lesions per patient at 0.5 (p < 0.001). Test HD95 is +1.8 mm, n.s.
- With the db2 skip, the Dice cost is smaller (test 0.682 vs 0.671) and FP are fewer (8.9 vs 10.2). The db2 + MSL vs baseline + MSL gain is:
  - test-only on cartesian;
  - on both splits on KTU, CI > 0 at 8 FP on test (Table 1.5b).
- So the trade-off is real: more small lesions found, more false positives, and lower Dice.

**Suggested figures:**
- Trade-off scatter: test Dice (x) vs small recall @7 FP (y), point size = FP / patient.
  - Points: baseline, db2, baseline + MSL, db2 + MSL, the combinations of section 3.3, and the ensembles.
- Stacked bar of recall per size bin (small / medium / large), binary vs MSL.

### 3.2 Distance-based labels (DBL; Shang et al. 2025)

**Implementation** (`lesion_labels.py`, `train.py --labels dbl`):
- Inside each GT lesion, the Euclidean distance to the nearest background voxel is computed (`scipy.ndimage.distance_transform_edt`, 1 mm voxels).
- Voxels at distance ≤ 1 mm are class 1 (boundary); the rest are class 2 (interior). This is the 2-class version, the best in Shang et al. (Eq. 8).
- 3-channel softmax; `DiceLoss(softmax, one-hot, include_background=False)`. DBL trained correctly with this setting, so it was kept.
- Lesion probability = 1 − P(background).
- In the training set, boundary voxels are 51.4% of lesion voxels (Phase A2).

Group `dbl`. Server: cartesian, recipe r2, seeds 1–3. Sources: `results/phaseC_*` (DBL rows only).

**Table 3.2a – Distance-based labels**

| Model | Val Dice | Val FP / pt | Val small @6 / 7 / 8 FP | Test Dice | Test lesion F1 | Test FP / pt | Test HD95 | Test ASSD | Test small @0.5 | Test small @6 / 7 / 8 FP |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (binary) | 0.753 ± 0.006 | 6.52 | 0.335 / 0.373 / 0.399 | 0.693 ± 0.004 | 0.688 | 7.24 | 23.1 ± 1.4 | 3.29 | 0.350 | 0.320 / 0.342 / 0.364 |
| Baseline + DBL | 0.749 ± 0.006 | 6.83 | 0.313 / 0.350 / 0.378 | 0.686 ± 0.013 | 0.676 | 8.73 ± 0.81 | 22.9 ± 0.7 | 3.46 | 0.346 | 0.288 / 0.309 / 0.333 |
| db2 skip (binary) | 0.754 ± 0.002 | 6.30 | 0.365 / 0.414 / 0.421 | 0.698 ± 0.004 | 0.701 | 6.91 | 22.1 ± 2.9 | 3.03 | 0.379 | 0.350 / 0.380 / 0.396 |
| db2 skip + DBL | 0.742 ± 0.009 | 6.85 | 0.321 / 0.347 / 0.379 | 0.685 ± 0.018 | 0.693 | 6.70 ± 0.86 | 21.8 ± 0.5 | 3.00 | 0.345 | 0.331 / 0.350 / 0.373 |

**Table 3.2b – DBL comparisons**

| Comparison | Split | Small @6 / 7 / 8 FP diff [CI] | Dice (p) | FP / pt (p) | HD95 (p) |
|---|---|---|---|---|---|
| Baseline + DBL vs baseline | val | −0.022 / −0.023 / −0.020 (P 0.15 / 0.14 / 0.20) | −0.003 (0.42) | +0.31 (0.78) | −1.81 (0.37) |
| | test | −0.032 [−0.065, +0.005] / −0.034 [−0.072, +0.005] / −0.031 [−0.076, +0.007] (P 0.04 / 0.05 / 0.05) | −0.007 (0.29) | +1.48 (0.056) | −0.27 (0.21) |
| db2 + DBL vs db2 | val | **−0.044 [−0.111, −0.016] / −0.067 [−0.099, −0.014] / −0.043 [−0.091, −0.010]** | **−0.011 (0.021)** | +0.56 (0.24) | −0.20 (0.44) |
| | test | −0.019 [−0.074, +0.004] / −0.030 [−0.057, +0.000] / **−0.023 [−0.061, −0.000]** | **−0.012 (0.001)** | −0.21 (0.50) | −0.31 (0.22) |
| db2 + DBL vs baseline + DBL | test | +0.043 / +0.042 / +0.039 (P 0.97 / 0.97 / 0.93) | −0.001 (0.90) | **−2.03 (<0.001)** | −1.07 (0.70) |

**Why DBL was not developed further:**
- It lowers small-lesion recall at matched FP. This is significant for db2 on both splits.
- It lowers Dice for db2 (−0.011 val, −0.012 test, both significant).
- It does not improve the boundary metric it targets (HD95 changes ≤ 1.8 mm, n.s.).
- Its only remaining role was as the second model in Shang's MSL + DBL ensemble (section 3.3), and the binary model does that job better.

### 3.3 Ensemble segmentation

**Combination rules** (`ensemble_msl_dbl.py`, `analysis/ensemble_bin_pair.py`, `analysis/ensemble_three.py`, `ensemble_eval.py`)

| Name | Models combined | Rule |
|---|---|---|
| MSL + DBL (Shang Eq. 3) | MSL model and DBL model, same seed, same architecture | p = 0.8 · p_MSL + 0.2 · p_DBL on voxels whose MSL argmax is "small"; p = p_DBL elsewhere. λ = 0.8 as in the paper. Small voxels are chosen per voxel here; the paper decides per lesion. |
| MSL + binary | MSL model and binary model, same seed, same architecture | as above, with p_DBL replaced by the binary model's p |
| Two-model control (bin2) | binary seed k and k + 1, same configuration | p = (p_k + p_{k+1}) / 2 everywhere |
| Matched-voxel control (bin2m) | binary seeds k and k + 1, plus the seed-k MSL model's "small" mask | p = 0.8 · p_{k+1} + 0.2 · p_k on the MSL-small voxels; p_k elsewhere. It touches the same voxels as MSL + binary, so it isolates the MSL probabilities. |
| Three-model (ens3) | seeds 1, 2, 3 of one configuration (binary, MSL or DBL) | p = (p_1 + p_2 + p_3) / 3 (section 1.4, Table 3.3c) |
| Earlier-server 3-seed ensemble | seeds 1–3 | mean probability; optional removal of components smaller than k voxels, k chosen on val (`ensemble_eval.py`); pooled lesion metrics |

All combinations are thresholded at 0.5 and evaluated like single models. Each of the 3 runs per combination uses seed k (and k + 1).

Group `combos`. Server: cartesian, recipe r2. Source directories: `results/phaseCmsl_*_ens` (MSL + DBL), `phaseCmslbin_*`, `phaseCbin2_*`.

**Table 3.3a – Two-model combinations (mean ± sd over 3 runs)**

| Combination | Models | Val Dice | Val lesion F1 | Val FP / pt | Val small @6 / 7 / 8 FP | Test Dice | Test lesion F1 | Test FP / pt | Test small @0.5 | Test small @6 / 7 / 8 FP |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (single) | 1 | 0.753 ± 0.006 | 0.726 | 6.52 | 0.335 / 0.373 / 0.399 | 0.693 ± 0.004 | 0.688 | 7.24 | 0.350 | 0.320 / 0.342 / 0.364 |
| Baseline × 2 (bin2) | 2 | 0.756 ± 0.004 | 0.744 | 4.93 | 0.346 / 0.363 / 0.381 | 0.699 ± 0.001 | 0.710 | 5.23 | 0.325 | 0.337 / 0.353 / 0.369 |
| Baseline bin2m | 2 (+ MSL mask) | 0.753 ± 0.007 | 0.728 | 6.56 | 0.332 / 0.384 / 0.424 | 0.693 ± 0.003 | 0.693 | 7.20 | 0.362 | 0.316 / 0.348 / 0.377 |
| Baseline MSL + DBL | 2 | 0.750 ± 0.006 | 0.747 | 8.43 | 0.353 / 0.441 / 0.498 | 0.687 ± 0.013 | 0.678 | 10.62 | 0.471 | 0.298 / 0.329 / 0.380 |
| Baseline MSL + binary | 2 | 0.754 ± 0.007 | 0.742 | 7.91 | 0.362 / 0.456 / 0.511 | 0.694 ± 0.003 | 0.694 | 8.94 | 0.482 | 0.330 / 0.392 / 0.455 |
| db2 × 2 (bin2) | 2 | **0.759 ± 0.002** | **0.762** | **4.74** | 0.388 / 0.414 / 0.443 | **0.704 ± 0.002** | **0.728** | **4.64** | 0.348 | 0.372 / 0.391 / 0.407 |
| db2 bin2m | 2 (+ MSL mask) | 0.754 ± 0.001 | 0.754 | 6.35 | 0.389 / 0.445 / 0.444 | 0.697 ± 0.004 | 0.703 | 6.94 | 0.386 | 0.352 / 0.371 / 0.398 |
| db2 MSL + DBL | 2 | 0.744 ± 0.009 | 0.738 | 8.61 | 0.358 / 0.431 / 0.485 | 0.686 ± 0.017 | 0.696 | 8.82 | 0.468 | 0.345 / 0.399 / 0.445 |
| **db2 MSL + binary** | 2 | 0.754 ± 0.002 | 0.755 | 8.00 | **0.396 / 0.465 / 0.520** | 0.698 ± 0.004 | 0.697 | 8.82 | **0.485** | **0.384 / 0.420 / 0.457** |

**Table 3.3b – Combination comparisons**

| Comparison | Split | Small @6 FP | Small @7 FP | Small @8 FP | Dice (p) | FP / pt (p) |
|---|---|---|---|---|---|---|
| Baseline MSL + DBL vs baseline + MSL | val | −0.096 (P 0.05) | −0.033 (P 0.12) | −0.008 (P 0.20) | +0.010 (0.099) | +0.70 (0.24) |
| | test | **−0.059 [−0.087, −0.013]** | −0.050 (P 0.04) | −0.043 (P 0.07) | **+0.016 (0.005)** | +0.45 (0.42) |
| db2 MSL + DBL vs db2 + MSL | val | **−0.068 [−0.129, −0.011]** | **−0.054 [−0.103, −0.009]** | **−0.028 [−0.079, −0.002]** | +0.004 (0.93) | **+0.85 (0.023)** |
| | test | −0.069 (P 0.04) | −0.029 (P 0.13) | −0.003 (P 0.23) | +0.004 (0.57) | −0.11 (0.88) |
| Baseline MSL + binary vs baseline | val | +0.027 (P 0.92) | **+0.082 [+0.011, +0.149]** | **+0.112 [+0.036, +0.165]** | +0.001 (0.001) | **+1.39 (<0.001)** |
| | test | +0.010 (P 0.91) | **+0.049 [+0.003, +0.107]** | **+0.091 [+0.010, +0.118]** | +0.001 (0.11) | **+1.70 (<0.001)** |
| **db2 MSL + binary vs baseline** | val | **+0.061 [+0.016, +0.149]** | **+0.091 [+0.033, +0.172]** | **+0.122 [+0.044, +0.184]** | +0.001 (0.42) | **+1.48 (0.003)** |
| | test | **+0.063 [+0.039, +0.111]** | **+0.077 [+0.044, +0.121]** | **+0.093 [+0.048, +0.128]** | +0.005 (0.074) | **+1.58 (0.004)** |
| db2 MSL + binary vs baseline MSL + binary | val | +0.035 (P 0.87) | +0.009 (P 0.68) | +0.010 (P 0.54) | +0.000 (0.55) | +0.09 (0.93) |
| | test | +0.053 (P 0.95) | +0.028 (P 0.84) | +0.001 (P 0.70) | +0.004 (0.12) | −0.12 (0.93) |
| db2 MSL + binary vs db2 (single) | test | **+0.033 [+0.010, +0.065]** | **+0.040 [+0.016, +0.089]** | **+0.061 [+0.021, +0.096]** | +0.000 (0.85) | **+1.91 (<0.001)** |
| *Equal model count:* baseline MSL + binary vs baseline × 2 | val | +0.016 (P 0.74) | +0.092 (P 0.96) | **+0.130 [+0.031, +0.176]** | −0.002 (0.42) | **+2.98 (<0.001)** |
| | test | −0.007 (P 0.46) | +0.039 (P 0.82) | +0.087 [−0.002, +0.118] 0.97 | −0.005 (0.12) | **+3.71 (<0.001)** |
| *Equal model count:* db2 MSL + binary vs db2 × 2 | val | +0.008 (P 0.85) | +0.051 (P 0.96) | **+0.077 [+0.010, +0.125]** | −0.005 (0.090) | **+3.26 (<0.001)** |
| | test | +0.011 (P 0.69) | +0.029 (P 0.91) | **+0.050 [+0.001, +0.082]** | **−0.006 (0.046)** | **+4.18 (<0.001)** |
| *Same voxels:* db2 MSL + binary vs db2 bin2m | val | +0.007 (P 0.89) | +0.019 (P 0.96) | **+0.076 [+0.005, +0.124]** | +0.001 (0.12) | **+1.65 (<0.001)** |
| | test | **+0.032 [+0.006, +0.065]** | **+0.049 [+0.012, +0.082]** | **+0.058 [+0.017, +0.084]** | +0.000 (0.90) | **+1.88 (<0.001)** |
| *Same voxels:* baseline MSL + binary vs baseline bin2m | test | +0.014 (P 0.94) | **+0.044 [+0.004, +0.091]** | **+0.078 [+0.012, +0.100]** | +0.001 (0.36) | **+1.74 (<0.001)** |
| db2 MSL + binary vs db2 MSL + DBL | val | **+0.038 [+0.001, +0.111]** | +0.034 (P 0.95) | +0.036 (P 0.96) | **+0.011 (0.018)** | −0.61 (0.19) |
| | test | +0.039 (P 0.88) | +0.021 (P 0.82) | +0.012 (P 0.84) | **+0.012 (0.002)** | −0.00 (0.84) |

(The Dice p = 0.001 for "baseline MSL + binary vs baseline" on val belongs to a +0.001 change: the two models share seeds, so a tiny difference is very consistent across patients.)

**Table 3.3c – Three-model ensembles of the label variants** (group `skip_r2_ens3`; seeds 1 + 2 + 3 of the same configuration; reference: baseline × 3, test Dice 0.702)

| Ensemble (3 models) | Val Dice | Val small @6 / 7 / 8 FP | Test Dice (vs baseline × 3, p) | Test lesion F1 | Test FP / pt (p) | Test small @6 / 7 / 8 FP | Test small diff vs baseline × 3 @6 / 7 / 8 [CI low] |
|---|---|---|---|---|---|---|---|
| Baseline + MSL × 3 | 0.747 | **0.508 / 0.525 / 0.539** | 0.683 (**−0.018, 0.006**) | 0.688 | 8.64 (**+2.64, < 0.001**) | 0.418 / 0.431 / 0.454 | **+0.079 / +0.056 / +0.067** [+0.018 / +0.018 / +0.011] |
| db2 + MSL × 3 | 0.748 | 0.466 / 0.502 / 0.533 | 0.694 (−0.008, 0.17) | 0.708 | 7.50 (**+1.50, 0.004**) | **0.431 / 0.456 / 0.486** | **+0.092 / +0.081 / +0.099** [+0.046 / +0.051 / +0.049] |
| Baseline + DBL × 3 | 0.760 | 0.340 / 0.363 / 0.374 | 0.700 (−0.001, 0.55) | 0.705 | 6.64 (+0.64, 0.27) | 0.314 / 0.329 / 0.348 | −0.025 / −0.046 / **−0.039** [CI < 0 at 8] |
| db2 + DBL × 3 | 0.751 | 0.362 / 0.381 / 0.389 | 0.695 (−0.006, 0.15) | 0.709 | 5.50 (−0.50, 0.25) | 0.355 / 0.373 / 0.393 | +0.016 / −0.002 / +0.006 (n.s.) |
| Baseline + sym4 slice aug. × 3 | 0.761 | 0.340 / 0.360 / 0.369 | 0.697 (**−0.005, 0.006**) | 0.701 | 5.91 (−0.09, 0.94) | 0.322 / 0.351 / 0.366 | −0.017 / −0.024 / **−0.021** [CI < 0 at 8] |

- **db2 + MSL × 3 vs baseline + MSL × 3, test:**
  - small recall +0.013 / +0.025 / +0.032 (P 0.78 / 0.91 / 0.96);
  - Dice +0.010 (p = 0.074); FP −1.14 (p = 0.040); HD95 −4.3 mm (p = 0.023).
- The three-model db2 + MSL ensemble has the highest test small-lesion recall at matched FP of all configurations, at Dice 0.694.
  - This is above db2 MSL + binary (0.384 / 0.420 / 0.457, Dice 0.698), but it uses three models instead of two.
  - The two were not compared directly with the bootstrap.
- With three models, DBL and the slice-thickness augmentation are again below the baseline at matched FP. This confirms the single-model conclusions.

**What the ensembles show:**
- **Shang's MSL + DBL ensemble does not beat MSL alone.** At matched FP it is *lower* for both architectures (test −0.04 to −0.07 for the baseline). It only recovers part of the Dice (+0.016 for the baseline).
- **MSL + binary is the better combination.**
  - It keeps the binary model's Dice (test 0.694 / 0.698 vs MSL alone 0.671 / 0.682).
  - It keeps most of the MSL small-lesion gain.
  - **db2 skip + MSL / binary** is the only configuration whose matched-FP small-lesion gain over the single baseline has CIs above 0 at all three FP levels on both splits (+0.06 to +0.12), with no Dice loss.
- **At equal model count** (vs two binary db2 models), MSL + binary adds small recall only at the high-FP end (8 FP: +0.077 val, +0.050 test, CI > 0). The price is 3–4 more FP per patient at threshold 0.5 and −0.006 test Dice.
- **Against the same-voxel control (bin2m),** the MSL probabilities add +0.03 to +0.06 on test at all FP levels (CI > 0). This is the part attributable to the MSL training itself.
- **Plain two-model ensembling** removes about 2 FP lesions per patient and adds +0.004 to +0.011 Dice. It does not raise matched-FP small-lesion recall (Table 1.3c).
- **Best configurations:**
  - best Dice and lesion F1: **db2 × 2** (test Dice 0.704, F1 0.728, 4.6 FP / patient);
  - best small-lesion recall at matched FP with Dice preserved: **db2 MSL + binary** (test small @6 / 7 / 8 FP 0.384 / 0.420 / 0.457, Dice 0.698);
  - best on validation: **Haar × 2** (val Dice 0.765, F1 0.774); Haar × 3 reaches val Dice 0.769;
  - highest small-lesion recall with three models: **db2 + MSL × 3** (test 0.431 / 0.456 / 0.486 at 6 / 7 / 8 FP, Dice 0.694).

**Suggested figures:**
- Pareto plot: test Dice vs small recall @7 FP for all single models and ensembles, with FP / patient as colour.
- Grouped bars "MSL + binary vs bin2 vs bin2m" at 6 / 7 / 8 FP with CIs, to show what the MSL probabilities add.

---

## 4. Missing, incomplete or inconsistent results

| # | Item | Effect on the report |
|---|---|---|
| 1 | The earlier server (Exp 0–8, Sep–Oct 2026) is not identified in the repo; its checkpoints and training logs are not on cartesian. | Name the machine yourself. Best-epoch numbers for those runs cannot be checked here. |
| 2 | Baseline r2 differs between servers (earlier: val 0.758 / test 0.689; cartesian: 0.753 / 0.693). | Decoder and HF-loss results (earlier server) must not be put in one table with detail-skip r2 results (cartesian) without this note. |
| 3 | db2-vs-plain r1 replication: seeds 4–6 were trained on cartesian, seeds 1–3 on the earlier server; no r1 baseline for seeds 4–6. | The replication compares db2 with plain only. The pooled 6-seed result mixes servers, equally in both arms. |
| 4 | Some runs never reach 6–8 FP on test (marked by "reach" < 3). Examples: r1 db2 test @6 FP = 1 seed; KTU baseline + MSL test @6 FP = 1 seed; fixed Haar decoder s2. | Those matched-FP means rest on fewer seeds; say so in captions. |
| 5 | Earlier-server ensemble tables (`*_ensemble/summary.md`) use lesion recall / precision / F1 pooled over patients, plus optional component removal. | Their F1 (e.g. 0.734) is not comparable with per-patient F1 (e.g. 0.68). Only their Dice is comparable. |
| 6 | Evaluation size bins (40 / 115 mm³) differ from the MSL training classes (40 / 103 mm³). | Report both; "small" (< 40 mm³) is identical. |
| 7 | KTU has no binary models. | The two-model control, MSL + binary and bin2m exist only on cartesian. KTU replicates the MSL experiments only. |
| 8 | KTU `baseline_r2_msl_s1` over-predicts (15.3 FP / patient on test) and never reaches 6–8 FP. | KTU FP-at-0.5 gains (−3.0 to −3.6) are inflated; matched-FP values exclude that seed. |
| 9 | Two-model control pairs reuse models (1+2, 2+3, 3+1). | The 3 runs are not independent; their sd understates uncertainty. |
| 10 | bin2m uses the MSL model's "small" mask. | It is a matched-voxel control, not a pure two-binary-model control. |
| 11 | Random-filter decoder controls with 4-tap / 8-tap filters: rand4 trained on cartesian but not evaluated; rand8 paused at epochs 4 / 3 / 1. | No length-matched control exists for the db2 / sym4 decoders. |
| 12 | Harmonisation was evaluated on validation only, one model (baseline s1). Haar / db2 augmentation and a blur control were not run. | Report harmonisation as a validation-only check. |
| 13 | Dice + BCE + HF with db2 / sym4 (r1, `exp8r1`) not run. | The family comparison of the HF loss exists only for recipe r2 (Dice + HF, no BCE). |
| 14 | Multi-size labels with Haar / sym4 exist only on KTU. DBL and MSL + DBL exist only for baseline and db2 (cartesian). | The all-families rule is satisfied for MSL (KTU) and the detail skip, but not for DBL or the ensembles. |
| 15 | The first MSL runs (failed loss setting) remain in `results/phaseC_*` (msl rows) and `results/*_FAILEDMSL`. | Exclude them; use `results/phaseCmsl_*`. |
| 16 | Bootstrap CIs in older `SUMMARY.md` files can differ in the third decimal from this file (different random draws). | Point estimates are identical; cite this file. |
| 17 | r1 runs use early stopping. One control (`detail_skip_plain_s5`) stopped at epoch 39 and over-predicts. | r1 single runs are fragile; check per-seed values (Table 1.2b note). |
| 18 | Phase A summary says 88 scans; the CSV lists 93 (5 without thickness metadata). | Use "93 scans, 88 with known thickness". |
| 19 | The "Exp 2" numbers in `PLAN.md` are the same runs as the baseline / plain / Haar rows of Exp 7 (`exp7_*`). | Do not count them twice. |
| 20 | The RP2 results (soft-Dice era) were computed with a Dice that did not threshold probabilities. | Corrected re-evaluation of the RP2 checkpoints: `results/eval_test` (baseline 0.640; db2 L2 0.613; Haar L3 0.658; sym4 L1 0.659). |
| 21 | Validation data selected the checkpoints for every run. | Validation numbers are optimistic; treat test as the confirmation split. |
| 22 | The three-model ensembles (section 1.4) were computed for this report on 29 Nov 2026 from the saved probability maps. Committed with this report (`results/ens3_{val,test}`). | – |

---

## 5. Summary of all investigated methods

Unless stated otherwise: test split, 3 seeds, recipe r2, mean of single models. "Small @7" = small-lesion recall at 7 FP lesions per patient.

| Method | Server | Reference | Test Dice (method vs ref) | Small-lesion recall at matched FP | FP / patient at 0.5 | Outcome |
|---|---|---|---|---|---|---|
| Wavelet patch embedding (RP2 idea; Haar L2 / L3, db2 L2, sym4 L1; r1) | earlier | baseline r1 0.680 | 0.674 / 0.679 / 0.676 / **0.660 (p < 0.001)** | n.s.; sym4 L1 lower (val / test @8 P 0.05 / 0.03) | +1.0 to +3.4 | no gain; sym4 L1 worse |
| Recipe r2 (lesion-balanced crops, cosine LR, augmentation) | earlier | recipe r1 | 0.689 vs 0.680 (p = 0.092); 3-seed ensemble 0.700 vs 0.684 (p = 0.025) | n.s. | +1.4 | adopted as the training recipe |
| **Detail skip, plain (no wavelet)** | cartesian | baseline r2 0.693 | 0.688 (n.s.) | val +0.026, test +0.014 (n.s.); two-model val +0.063 (CI > 0) | **+1.6 (p = 0.0015)** | the connection gives most of the recall gain but adds FP |
| **Detail skip, Haar** | cartesian | baseline r2 | 0.690 (n.s.); val **0.761 (p = 0.027)** | val **+0.053 (CI > 0)**, test +0.039 (P 0.97); two-model val +0.065, test +0.045 (CI > 0) | +0.1; vs plain **−1.5 (p = 0.020)** | best on validation |
| **Detail skip, db2** | cartesian | baseline r2 | **0.698** (+0.005, n.s.; vs plain +0.010, p = 0.043) | val +0.041 (P 0.92), test +0.037 (P 0.96); two-model +0.050 / +0.038 (CI > 0) | −0.3; vs plain **−1.9 (p = 0.008)** | **selected**: best Dice and F1, fewest FP; replicated (r1 seeds 4–6; KTU with MSL) |
| Detail skip, sym4 | cartesian | baseline r2 | **0.681 (p = 0.017)** | val −0.004, test +0.045 (P 0.96); two-model test +0.038 (CI > 0), val n.s. | +0.6 | no FP benefit; lowest Dice |
| Detail skip, two-model db2 ensemble | cartesian | two baseline models 0.699 | **0.704** (n.s.); F1 0.728 vs 0.710 (p = 0.043) | val +0.050, test +0.038 (CI > 0) | −0.6 (n.s.) | best Dice of the project |
| Detail skip, r1 db2 (earlier) + replication | earlier / cartesian | plain r1 | 0.689 vs 0.689 | 6 seeds: val +0.050, test +0.024 at 8 FP (CI > 0) | r1: more FP than baseline | the first wavelet effect to survive replication |
| Wavelet decoder (Haar / db2 / sym4, fixed / trainable) | earlier | baseline r2 0.689 | 0.673–0.689; trainable db2 **−0.016 (p = 0.019)**, trainable sym4 **−0.011 (p = 0.028)** | Haar lead (s1–3) failed on s4–6; random control ≥ Haar over 6 seeds | −0.3 to +0.9 (n.s.) | rejected |
| Wavelet HF loss (Haar / db2 / sym4; weight 1.0) | earlier | Dice loss r2 | 0.691 / 0.683 / 0.691 (n.s.) | Haar: val only (CI > 0), test ≈ 0; db2 / sym4 n.s. | db2 / sym4 **−1.7 / −2.0 (p ≤ 0.001)** | no Dice or boundary gain; not adopted |
| Dice + BCE (r1) | earlier | Dice r1 | 0.683 (n.s.) | test −0.04 at 7 FP (P 0.04) | **+1.6 (p = 0.001)** | not adopted |
| sym4 slice-thickness augmentation | cartesian | baseline r2 | **0.689 (−0.004, p = 0.014)** | n.s. (−0.007) | −0.1 | rejected |
| Test-time wavelet harmonisation (val only) | cartesian | no harmonisation (val 0.7463) | val 0.7450–0.7464 | – | ±0.3 | no effect |
| Multi-size labels (MSL) | cartesian | baseline r2 | **0.671 (−0.022, p = 0.007)** | **val +0.10–0.11, test +0.04–0.06** | **+2.9 (p < 0.001)** | largest recall gain; costs Dice and FP |
| db2 skip + MSL | cartesian / KTU | baseline + MSL | 0.682 vs 0.671 (n.s.) / 0.682 vs 0.672 (n.s.) | test +0.048 @7 (P 0.97) / test +0.070 @8 (CI > 0) | −1.2 (n.s.) / −3.4 (inflated, see #8) | wavelet helps on top of MSL; reproduced on KTU |
| Haar / sym4 skip + MSL | KTU | baseline + MSL | 0.675 / 0.675 (n.s.) | n.s.; below db2 on test | −3.6 / −3.0 | db2 is the best family with MSL |
| Distance-based labels (DBL) | cartesian | baseline r2 / db2 | 0.686 / 0.685 (db2: **−0.012, p = 0.001**) | lower (db2: CI < 0 on val) | +1.5 / −0.2 | rejected |
| MSL + DBL ensemble (Shang Eq. 3) | cartesian | MSL alone | +0.016 (baseline, p = 0.005) / +0.004 | lower than MSL alone (test @6 CI < 0) | +0.5 / −0.1 | rejected |
| **db2 skip + MSL / binary combination** | cartesian | baseline r2 | 0.698 vs 0.693 (p = 0.074) | **val +0.06 / +0.09 / +0.12, test +0.06 / +0.08 / +0.09 (all CI > 0)** | +1.6 (p = 0.004) | best small-lesion detection with Dice kept; over two binary db2 models only at 8 FP |
| Three-model ensembles (binary) | cartesian | three baseline models 0.702 | db2 **0.704**, Haar 0.700, plain 0.698, sym4 **0.690 (p = 0.030)** | Haar test +0.032 / +0.037 at 7 / 8 FP (CI > 0); db2 +0.021 / +0.024 (P 0.94) | plain +1.4 (p = 0.003); db2 vs plain **−2.1 (p = 0.007)** | same pattern as two models; a third model adds nothing over two |
| Three-model db2 + MSL ensemble | cartesian | three baseline models | 0.694 (n.s.) | **test +0.092 / +0.081 / +0.099 at 6 / 7 / 8 FP (all CI > 0)** | +1.5 (p = 0.004) | highest matched-FP small-lesion recall; uses three models |

---

## 6. Index of `results/` directories

Every directory under `results/`, the runs it holds, and where it is used above. `_val` / `_test` pairs hold `per_patient.csv`, `per_lesion.csv`, `summary.csv` and usually `sweep/` (threshold sweep for matched-FP recall). Directories without a suffix hold aggregate tables. Probability maps (`probs/`) and checkpoints are not in git.

| Directory | Contents | Section |
|---|---|---|
| `eval_val`, `eval_test` | RP2 checkpoints re-evaluated with thresholded Dice (baseline, wavelet patch embedding Haar / db2 / sym4, levels 1–3) | §4 #20, §5 row 1 |
| `seeds_val`, `seeds_test` | Wavelet patch embedding, 3 seeds, recipe r1 (baseline, Haar L2 / L3, db2 L2, sym4 L1) | §5 row 1 |
| `smoke` | One-run pipeline smoke test (`wavelet_ml_db2_l2`); not a result | – |
| `ensemble` | Earlier-server 3-seed ensembles, recipe r1 (patch embedding, detail skip, Dice + BCE, HF loss) | §1.2, §4 #5 |
| `exp2_val`, `exp2_test` | Detail skip r1, seeds 1–3: baseline / plain / Haar (same runs as the matching rows of `exp7_*`) | §1.2, §4 #19 |
| `exp3_val`, `exp3_test` | Loss experiments r1: Dice, Dice + BCE, Dice + BCE + HF | §2.2 |
| `r2_val`, `r2_test`, `r2_ensemble` | Recipe r2 vs r1 baseline, and r2 + HF loss (Haar); 3 seeds and ensembles | §0.4, §2.2, §5 row 2 |
| `exp5_val`, `exp5_test`, `exp5_ensemble` | Wavelet decoder (Haar fixed / trainable, random-filter control), seeds 1–3 | §2.1 |
| `exp5c_val`, `exp5c_test` | Wavelet decoder Haar replication with seeds 4–6 (with baseline r2 s1–6) | §2.1 |
| `exp6_val`, `exp6_test`, `exp6_ensemble` | Wavelet decoder for all families (Haar / db2 / sym4, fixed / trainable) | §2.1 |
| `exp6ctrl_curves` | Training curves of random-filter decoder controls rand4 / rand8 (not evaluated) | §4 #11 |
| `exp7_val`, `exp7_test` | Detail skip r1, seeds 1–3: baseline / plain / Haar / db2 / sym4 | §1.2 |
| `exp7rep`, `exp7rep_val`, `exp7rep_test` | Detail skip r1 replication, db2 vs plain, seeds 4–6 (cartesian) | §1.2, §4 #3 |
| `exp7r2`, `exp7r2_val`, `exp7r2_test` | Detail skip r2: db2 and plain, 3 seeds | §1.1, §1.6 |
| `exp7r2all`, `exp7r2all_val`, `exp7r2all_test` | Detail skip r2: Haar and sym4, 3 seeds | §1.1 |
| `exp8_val`, `exp8_test`, `exp8_ensemble` | HF loss r2 for Haar / db2 / sym4 | §2.2 |
| `phaseA` | Slice-thickness analysis of the scans (wavelet energy per axis) | §2.3, §4 #18 |
| `phaseB`, `phaseB_val`, `phaseB_test`, `phaseB_*_b0`, `phaseB_*_all` | sym4 slice-thickness augmentation vs baseline r2; `_b0` = baseline seeds 2–3; `_all` = threshold sweep over all baseline + augmentation seeds | §2.3 |
| `phaseC`, `phaseC_val`, `phaseC_test` | DBL runs (baseline, db2); the MSL rows here are the failed loss setting | §3.2, §4 #15 |
| `phaseC_*_ens_FAILEDMSL` | MSL + DBL ensembles built from the failed MSL runs; exclude | §4 #15 |
| `phaseCmsl`, `phaseCmsl_val`, `phaseCmsl_test` | MSL (corrected), baseline and db2, 3 seeds | §3.1 |
| `phaseCmsl_val_ens`, `phaseCmsl_test_ens` | MSL + DBL ensemble (Shang Eq. 3) | §3.3 |
| `phaseCmslbin`, `phaseCmslbin_val`, `phaseCmslbin_test` | MSL + binary model combination (baseline, db2) | §3.3 |
| `phaseCbin2`, `phaseCbin2_val`, `phaseCbin2_test` | Two-model controls: two binary models (`bin2`) and matched-voxel control (`bin2m`), baseline and db2 | §1.3, §3.3, §4 #9–10 |
| `phaseCbin2all`, `phaseCbin2all_val`, `phaseCbin2all_test` | Two binary models for Haar and sym4 | §1.3 |
| `phaseCbin2plain`, `phaseCbin2plain_val`, `phaseCbin2plain_test` | Two binary models for plain skip (control); aggregate over all four skip types | §1.3, §1.6 |
| `ens3_val`, `ens3_test` | Three-model ensembles (seeds 1 + 2 + 3) for baseline, plain / Haar / db2 / sym4 skip, MSL, DBL, sym4 augmentation | §1.4 |
| `ktu_msl`, `ktu_msl_val`, `ktu_msl_test` | KTU server: MSL with baseline / Haar / db2 / sym4, 3 seeds | §1.5, §4 #7–8 |
| `rp3` | `TABLES.md`, `singles.csv`, `compare.csv`: all tables of this file, from `analysis/rp3_tables.py` | all |

**Scripts added for this report:** `analysis/rp3_tables.py` (all tables and tests), `analysis/ensemble_three.py` (three-model ensembles), `analysis/ensemble_bin_pair.py` (two-model controls; now takes `--configs`, `--bin_dir`, `--msl_dir`).
