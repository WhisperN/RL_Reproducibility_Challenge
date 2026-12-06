#!/bin/bash
# Reproduce Table 7 of Fujimoto & Gu (2021): TD3+BC and Fisher-BRC on a 50/50 random/expert mixture of the D4RL -v0
# datasets, 5 seeds, 1M updates, evaluated every 5000 updates over 10 episodes (score = mean of the final 10 evaluations).
# Hyperparameters are the defaults of both training scripts, which are the paper's.
#
#   bash src/run_paper_table7.sh                          # everything: 2 algorithms x 3 tasks x 5 seeds
#   TASKS=walker2d bash src/run_paper_table7.sh           # only walker2d
#   ALGOS=td3_bc SEEDS="3 4" bash src/run_paper_table7.sh # only some runs
#   FRACS=1.0 TASKS=walker2d ALGOS=td3_bc bash src/run_paper_table7.sh
#                                                         # sanity check: expert data only (paper Table 2:
#                                                         # walker2d-expert-v0, TD3+BC 105.7 +- 2.7)
#   PUSH=1 bash src/run_paper_table7.sh                 # git commit + push after every finished run
#   SAVE_DIR=results/trial bash src/run_paper_table7.sh --num_updates 10000   # trial; flags go to every run
#
# Runs already completed in SAVE_DIR are skipped, so seeds 0-2 of hopper/walker2d from run_*_experiments.sh are reused.
# Fisher-BRC runs also do its 1M BC pretraining steps (its default), about 3x the time of a TD3+BC run.
#
# Difference from the paper that this script cannot remove: the paper used MuJoCo 1.50 / mujoco-py 1.50.1.1 /
# gym 0.17, this environment MuJoCo 2.1. The -v0 datasets were collected with the old version.
#
# Analysis afterwards (from src/):  python analyze_results.py "$SAVE_DIR" --out "$SAVE_DIR/analysis"
set -euo pipefail

source "${RL_HOME:-$HOME/.rl-env}/activate.sh"
cd "$(dirname "$0")"
SAVE_DIR="${SAVE_DIR:-results/full}"

for task in ${TASKS:-walker2d hopper halfcheetah}; do
    for frac in ${FRACS:-0.5}; do
        for seed in ${SEEDS:-0 1 2 3 4}; do
            for algo in ${ALGOS:-td3_bc fbrc}; do
                name="${algo}_${task}-expert-v0_seed=${seed}_expert_frac=${frac}"
                if [ "$algo" = td3_bc ]; then
                    runner=run_logged_td3.py; metrics=run_metrics_td3.json; extra=()
                else
                    runner=run_logged.py; metrics=run_metrics.json; extra=(--alsologtostderr)
                fi
                if grep -q '"status": "completed"' "$SAVE_DIR/results/$name/$metrics" 2>/dev/null; then
                    echo "== skip $name (already completed)"
                    continue
                fi
                rm -rf "$SAVE_DIR/results/$name" "$SAVE_DIR/tb/$name"
                echo "== $(date '+%F %T')  $name"
                python "$runner" \
                    --task_name "${task}-expert-v0" \
                    --expert_frac "$frac" \
                    --seed "$seed" \
                    --eval_interval 5000 \
                    --num_eval_episodes 10 \
                    --num_updates 1000000 \
                    --save_dir "$SAVE_DIR" \
                    ${extra[@]+"${extra[@]}"} \
                    "$@"
                # PUSH=1: commit and push each finished run, so it survives the session disappearing.
                if [ "${PUSH:-0}" = 1 ]; then
                    git add -f "$SAVE_DIR/results/$name" "$SAVE_DIR/tb/$name" &&
                        git commit -q -m "Results: $name" &&
                        git pull -q --rebase && git push -q &&
                        echo "== pushed $name" || echo "== WARNING: could not push $name, results are only local"
                fi
            done
        done
    done
done
echo "== $(date '+%F %T')  done, results in $SAVE_DIR"
