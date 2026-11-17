#!/usr/bin/env bash
# Sequential multi-seed training queue (Phase 0 re-runs).
#
# Resumable: after an interruption just start the same command again.
# train.py skips finished runs (history file exists) and continues an
# interrupted run from its last completed epoch (resume_<run>.pth).
#
# Usage (GPU server):
#   CUDA_VISIBLE_DEVICES=2 nohup bash run_queue.sh >> logs/queue.log 2>&1 &
#   SEEDS="1" bash run_queue.sh          # only seed 1
#   QUEUE=exp2 ... bash run_queue.sh     # Experiment 2 configs
#
# Seeds are the outer loop: after the first pass every config has one run.

set -u
cd "$(dirname "$0")"
mkdir -p logs

SEEDS="${SEEDS:-1 2 3}"
QUEUE="${QUEUE:-phase0}"            # one or several queue names, e.g. QUEUE="exp6 exp7 exp8"
ALL_CONFIGS=()
for q in $QUEUE; do
case "$q" in
    phase0) CONFIGS=(
        "--variant baseline"
        "--variant wavelet_ml --wavelet sym4 --levels 1"
        "--variant wavelet_ml --wavelet haar --levels 2"
        "--variant wavelet_ml --wavelet haar --levels 3"
        "--variant wavelet_ml --wavelet db2 --levels 2"
    ) ;;
    exp2) CONFIGS=(                       # stage-1 detail skip (baseline = phase0 runs)
        "--variant detail_skip_plain"
        "--variant detail_skip_haar"
    ) ;;
    exp3) CONFIGS=(                       # training objective (baseline arch.)
        "--variant baseline --loss dicebce"
        "--variant baseline --loss dicebce --hf_weight 1"
    ) ;;
    r2) CONFIGS=(                         # improved recipe (cosine LR, lesion-balanced crops, aug)
        "--variant baseline --recipe r2"
        "--variant baseline --recipe r2 --hf_weight 1"
    ) ;;
    exp5) CONFIGS=(                       # wavelet-synthesis decoder, recipe r2 (baseline = baseline_r2)
        "--variant waveup_haar --recipe r2"
        "--variant waveup_haar_learn --recipe r2"
        "--variant waveup_rand_learn --recipe r2"
    ) ;;
    exp5c) CONFIGS=(                      # confirmation of the Haar-decoder lead (use SEEDS="4 5 6")
        "--variant baseline --recipe r2"
        "--variant waveup_haar --recipe r2"
        "--variant waveup_rand_learn --recipe r2"
    ) ;;
    exp6) CONFIGS=(                       # wavelet decoder with db2 / sym4 (Haar + 2-tap control = exp5)
        "--variant waveup_db2 --recipe r2"
        "--variant waveup_db2_learn --recipe r2"
        "--variant waveup_sym4 --recipe r2"
        "--variant waveup_sym4_learn --recipe r2"
    ) ;;
    exp6ctrl) CONFIGS=(                   # optional: random controls with matched filter length
        "--variant waveup_rand4_learn --recipe r2"
        "--variant waveup_rand8_learn --recipe r2"
    ) ;;
    exp7) CONFIGS=(                       # Exp. 2 with db2 / sym4 (recipe r1, like Exp. 2)
        "--variant detail_skip_db2"
        "--variant detail_skip_sym4"
    ) ;;
    exp8) CONFIGS=(                       # wavelet HF loss with db2 / sym4, recipe r2 (Stage 3 table)
        "--variant baseline --recipe r2 --hf_weight 1 --hf_wavelet db2"
        "--variant baseline --recipe r2 --hf_weight 1 --hf_wavelet sym4"
    ) ;;
    phaseB0) CONFIGS=(                    # Phase B baseline r2 retrain (checkpoint needed on this server)
        "--variant baseline --recipe r2"
    ) ;;
    phaseB1) CONFIGS=(                    # Phase B: wavelet slice-thickness augmentation, sym4
        "--variant baseline --recipe r2 --wav_aug sym4"
    ) ;;
    phaseB1all) CONFIGS=(                 # the same with the other families (only if sym4 works)
        "--variant baseline --recipe r2 --wav_aug haar"
        "--variant baseline --recipe r2 --wav_aug db2"
    ) ;;
    exp7rep) CONFIGS=(                    # replication of the db2 detail-skip small-recall lead (Phase A3), seeds 4-6
        "--variant detail_skip_db2"
        "--variant detail_skip_plain"
    ) ;;
    exp7r2) CONFIGS=(                     # db2 detail skip vs plain skip under recipe r2 (baseline = phaseB0 runs)
        "--variant detail_skip_db2 --recipe r2"
        "--variant detail_skip_plain --recipe r2"
    ) ;;
    exp7r2all) CONFIGS=(                  # all-families rule: Haar / sym4 detail skip under recipe r2
        "--variant detail_skip_haar --recipe r2"
        "--variant detail_skip_sym4 --recipe r2"
    ) ;;
    phaseC) CONFIGS=(                     # Shang et al. 2025 labels (MSL / DBL) on baseline r2 and db2 detail skip r2
        "--variant baseline --recipe r2 --labels msl"
        "--variant baseline --recipe r2 --labels dbl"
        "--variant detail_skip_db2 --recipe r2 --labels msl"
        "--variant detail_skip_db2 --recipe r2 --labels dbl"
    ) ;;
    phaseCmsl) CONFIGS=(                  # MSL rerun with background in the Dice (first MSL runs failed)
        "--variant baseline --recipe r2 --labels msl"
        "--variant detail_skip_db2 --recipe r2 --labels msl"
    ) ;;
    phaseCmslall) CONFIGS=(               # all-families rule: Haar / sym4 detail skip + MSL labels (db2 = phaseCmsl)
        "--variant detail_skip_haar --recipe r2 --labels msl"
        "--variant detail_skip_sym4 --recipe r2 --labels msl"
    ) ;;
    exp8r1) CONFIGS=(                     # wavelet HF loss with db2 / sym4, recipe r1 (Exp. 3 / Stage 2 table)
        "--variant baseline --loss dicebce --hf_weight 1 --hf_wavelet db2"
        "--variant baseline --loss dicebce --hf_weight 1 --hf_wavelet sym4"
    ) ;;
    *) echo "unknown QUEUE=$q"; exit 1 ;;
esac
ALL_CONFIGS+=("${CONFIGS[@]}")
done
CONFIGS=("${ALL_CONFIGS[@]}")

for seed in $SEEDS; do
    for cfg in "${CONFIGS[@]}"; do
        tag="$(echo "$cfg" | sed -e 's/--variant //' -e 's/ --wavelet /_/' -e 's/ --levels /_l/'                                  -e 's/ --recipe /_/' -e 's/ --loss /_/' -e 's/ --hf_weight /_hf/' -e 's/ --hf_wavelet //' -e 's/ --wav_aug /_wavaug/' -e 's/ --labels /_/')_s${seed}"
        echo "[$(date '+%F %T')] START $tag"
        if python train.py $cfg --seed "$seed" >> "logs/train_${tag}.log" 2>&1; then
            echo "[$(date '+%F %T')] DONE  $tag  ($(grep -h 'best val Dice\|skipping' "logs/train_${tag}.log" | tail -1))"
        else
            echo "[$(date '+%F %T')] FAILED $tag — see logs/train_${tag}.log"
        fi
    done
done
echo "[$(date '+%F %T')] QUEUE FINISHED"
