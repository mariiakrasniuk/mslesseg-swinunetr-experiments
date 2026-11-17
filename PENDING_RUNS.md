# Pending / deferred runs

## exp6ctrl, rand8 part — PAUSED 2026-11-10 09:18 (to free GPUs for the new wavelet approach)

Random-filter decoder control with 8-tap filters (matched to sym4), recipe r2. It is the control for `waveup_sym4_r2` / `waveup_sym4_learn_r2` (Exp. 6).

| Run | Done | Status |
|---|---|---|
| `waveup_rand4_learn_r2_s1..s3` | 100/100 epochs | finished 2026-11-10 (best val Dice 0.763 / 0.764 / 0.764), not yet evaluated |
| `waveup_rand8_learn_r2_s1` | 4/100 | paused, resumable |
| `waveup_rand8_learn_r2_s2` | 3/100 | paused, resumable |
| `waveup_rand8_learn_r2_s3` | 1/100 | paused, resumable |

- Cost: about 450 s/epoch, so **about 12.5 h per run** (3x slower than rand4; it learns a full 8x8x8 filter per channel). On one GPU, all three take about 37 h.
- Resume: `checkpoints/resume_waveup_rand8_learn_r2_s{1,2,3}.pth` (on cartesian, not in git). train.py continues from the last finished epoch; stale lock files are removed automatically.
- Command (one GPU, seeds run one after another):

  ```bash
  PATH="$PWD/.venv/bin:$PATH" CUDA_VISIBLE_DEVICES=0 QUEUE=exp6ctrl SEEDS="1 2 3" \
    setsid nohup bash run_queue.sh >> logs/queue_exp6ctrl_rand8.log 2>&1 < /dev/null &
  ```

  The finished rand4 runs are skipped automatically.
- Curves so far: `results/exp6ctrl_curves/` (CSV per run + raw logs). Re-export after resuming:
  `.venv/bin/python logs/export_curves.py . 'train_waveup_rand*_learn_r2_s*.log' results/exp6ctrl_curves`
- Still to do after training: evaluate rand4 + rand8 like Exp. 6 (test/val, matched FP, ensembles) and add them to the Exp. 6 table.

## Phase B (launched 2026-11-10, GPU 1, detached)

- B0: `baseline_r2_s1` (queue `phaseB0`), ~95 s/epoch, about 2.6 h. Log: `logs/train_baseline_r2_s1.log`.
- `logs/phaseB_chain.sh` (log `logs/phaseB_chain.log`) waits for B0, then:
  1. test-time harmonisation on val, `evaluate_lesions.py --harmonise none|sym4|db2|haar`
     -> `results/phaseB/harm_val_<wav>/` (with probability maps for threshold_sweep.py);
  2. B1: `QUEUE=phaseB1 SEEDS="1 2 3"` = baseline r2 + `--wav_aug sym4` (runs `baseline_r2_wavaugsym4_s{1,2,3}`).
- If B1 gains on val: `QUEUE=phaseB1all` (Haar, db2), then a blur control.
- Code: `wavelet_aug.py` (augmentation + harmonisation), reference ratios via
  `analysis/phaseB_harmonise_reference.py` -> `results/phaseB/harmonise_reference_<wav>.json`.
- Do not edit `run_queue.sh` / `logs/phaseB_chain.sh` in place while they run (bash reads
  scripts incrementally): write a new file and `mv` it over.

### Phase B status 2026-11-11 04:50
- Done: B0 baseline_r2_s1 (val 0.746; the old off-server baseline_r2_s1 got 0.756), harmonisation
  (no effect: val Dice 0.746 for none/sym4/db2/haar), B1 sym4 aug s1-3 (val 0.751/0.754/0.759).
- Running: B0 seeds 2 (GPU 2) and 3 (GPU 1, after the B1 val+test eval -> results/phaseB_{val,test}),
  so the baseline vs B1 comparison uses runs from this server only.

### 2026-11-11 09:10
- B1 vs B0 (both trained here, 3 seeds, results/phaseB/B1_vs_B0.csv): val Dice +0.002 (p=0.83),
  test Dice -0.004 (p=0.014, worse), small recall at matched FP no consistent change.
  sym4 augmentation does NOT work -> Haar/db2 augmentation (phaseB1all) not run. Harmonisation: no effect.
- Running on GPU 1: QUEUE=exp7rep SEEDS="4 5 6" (detail_skip_db2 vs detail_skip_plain, recipe r1),
  log logs/queue_exp7rep.log, ~124 s/epoch with early stopping.

### 2026-11-12 06:40
- exp7rep done + evaluated (results/exp7rep/SUMMARY.md): db2 small-recall lead replicates in
  direction (seeds 1-6 @8 FP: val +0.050, test +0.024, P 0.98), no Dice gain. GPU 1 idle.

### 2026-11-12 06:41 — running
- GPU 1: QUEUE=exp7r2 SEEDS="1 2 3" (detail_skip_db2 / detail_skip_plain with recipe r2), ~101 s/epoch,
  ~17 h total, ETA ~23:45. Then logs/exp7r2_eval_after.sh auto-evaluates val+test + sweep ->
  results/exp7r2_{val,test}/. Compare against baseline r2 trained here (results/phaseB_{val,test}{,_b0}).

### 2026-11-13 — GPU 1 queue (strictly sequential, GPUs 0/2 untouched)
1. logs/exp7r2all_chain.sh: Haar + sym4 detail skip r2, seeds 1-3, then eval -> results/exp7r2all_{val,test}. ETA ~23:00 Nov 13.
2. logs/phaseC_chain.sh (waits for 1): MSL / DBL labels [Shang et al. 2025] on baseline r2 and
   db2 detail skip r2, seeds 1-3 (12 runs, ~34 h), then eval -> results/phaseC_{val,test},
   MSL+DBL ensemble ([2] Eq. 3, lambda 0.8) -> results/phaseC_{val,test}_ens, sweeps. ETA ~11:00 Nov 15.
   Code: lesion_labels.py, ensemble_msl_dbl.py, train.py --labels msl|dbl, evaluate_lesions.py handles softmax heads.

### 2026-11-17 — MSL rerun done (results/phaseCmsl/SUMMARY.md)
- MSL labels: biggest small-lesion gain so far, but test Dice -0.022 and ~3 more FP/case at threshold 0.5.
- CAUTION: results/phaseC_{val,test} still contain the rows of the FAILED first MSL runs
  (include_background=False). Use only their `_dbl_` rows; the valid MSL results are in results/phaseCmsl_*.
- Next (other server): QUEUE=phaseCmslall SEEDS="1 2 3" = Haar / sym4 detail skip + MSL (6 runs, ~17 h on one GPU),
  then evaluate -> results/phaseCmslall_{val,test} and push the CSVs (probs are git-ignored).
- Next (here, CPU): validation-tuned threshold for the MSL models (probs in results/phaseCmsl_*/probs).

## 2026-11-17 two-model control (results/phaseCbin2/SUMMARY.md)
Plain 2-seed binary ensembles: ensembling alone does not raise small recall at matched FP. db2 skip vs baseline at
equal model count (2 vs 2): +0.04..+0.06 small recall, CIs > 0 on val AND test. MSL/bin adds over db2 bin2 only at 8 FP.
Not committed: analysis/ensemble_bin_pair.py, results/phaseCbin2*.
