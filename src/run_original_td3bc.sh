#!/bin/bash
# Run the authors' original TD3+BC code on the walker2d 50/50 random/expert mixture (see run_original_td3bc.py).
# Compares against our port, which diverges there in all 5 seeds (Q about 1e7, final score about 1).
#
#   bash src/run_original_td3bc.sh                 # seeds 0-4 (the paper's 5), about 1 h each, results in src/results/original_td3bc
#   SEEDS="0 1 2" FRAC=0.5 bash src/run_original_td3bc.sh
#
# Seeds with a done_<env>_<seed> marker are skipped. A seed without one (e.g. interrupted) restarts from step 0 and
# overwrites its partial .npy and q_log.
#   PUSH=1 bash src/run_original_td3bc.sh          # git commit + push after every finished run
#   SAVE_DIR=results/trial bash src/run_original_td3bc.sh --max_timesteps 2000 --eval_freq 1000   # trial
set -euo pipefail

source "${RL_HOME:-$HOME/.rl-env}/activate.sh"
cd "$(dirname "$0")"
SAVE_DIR="${SAVE_DIR:-results/original_td3bc}"
ENV_NAME="${ENV_NAME:-walker2d-expert-v0}"
FRAC="${FRAC:-0.5}"

for seed in ${SEEDS:-0 1 2 3 4}; do
    if [ -f "$SAVE_DIR/expert_frac=$FRAC/results/done_${ENV_NAME}_${seed}" ]; then
        echo "== skip seed $seed (already completed)"
        continue
    fi
    echo "== $(date '+%F %T')  original TD3+BC  $ENV_NAME  expert_frac=$FRAC  seed=$seed"
    python run_original_td3bc.py --expert_frac "$FRAC" --save_dir "$SAVE_DIR" --env "$ENV_NAME" --seed "$seed" "$@"
    touch "$SAVE_DIR/expert_frac=$FRAC/results/done_${ENV_NAME}_${seed}"
    if [ "${PUSH:-0}" = 1 ]; then
        git add -f "$SAVE_DIR" && git commit -q -m "Results: original TD3+BC $ENV_NAME expert_frac=$FRAC seed=$seed" &&
            git pull -q --rebase && git push -q &&
            echo "== pushed seed $seed" || echo "== WARNING: could not push seed $seed, results are only local"
    fi
done
echo "== $(date '+%F %T')  done, results in $SAVE_DIR"
