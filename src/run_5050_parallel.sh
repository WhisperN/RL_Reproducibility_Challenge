#!/bin/bash
# Parallel version of run_5050_seeds_3_4.sh: brings every 50/50 random/expert run to the paper's 5 seeds
# (Fujimoto & Gu 2021, Table 7) by adding seeds 3 and 4, with one process per run instead of one after another.
#
# Runs (completed ones are skipped, nothing existing is overwritten):
#   fbrc    walker2d  seeds 3, 4   ~4 h   <- most important: its 3 seeds range from 21 to 105
#   fbrc    hopper    seeds 3, 4   ~4 h
#   td3_bc  hopper    seeds 3, 4   ~1 h
#   (td3_bc walker2d seeds 3, 4 already exist)
# All in parallel: ~4-5 h wall clock on a machine with enough cores.
#
# Start it so it survives closing the terminal (from the repo root):
#   PUSH=1 nohup bash src/run_5050_parallel.sh > run_5050_parallel.out 2>&1 &
#   TASKS=walker2d PUSH=1 nohup bash src/run_5050_parallel.sh > run_5050_parallel.out 2>&1 &   # only walker2d
#   DRY_RUN=1 bash src/run_5050_parallel.sh                                                     # only list the runs
#
# Progress:   tail -f src/results/full/logs_5050_parallel/*.log
# PUSH=1:     git commit + push after each finished run; pushes are serialized with a lock, so parallel runs
#             do not collide in git.
# THREADS=n:  CPU threads per run (default: number of cores / number of runs), so the runs do not compete for cores.
#
# Then, from src/:  python analyze_results.py results/full --out results/full/analysis
set -euo pipefail
cd "$(dirname "$0")"

SAVE_DIR="${SAVE_DIR:-results/full}"
LOG_DIR="$SAVE_DIR/logs_5050_parallel"
LOCK="${TMPDIR:-/tmp}/rl_5050_git.lock"
FRAC=0.5

# Collect the runs that are not completed yet.
jobs=()
for task in ${TASKS:-walker2d hopper}; do
    for algo in ${ALGOS:-fbrc td3_bc}; do
        for seed in ${SEEDS:-3 4}; do
            name="${algo}_${task}-expert-v0_seed=${seed}_expert_frac=${FRAC}"
            metrics=$([ "$algo" = td3_bc ] && echo run_metrics_td3.json || echo run_metrics.json)
            if grep -q '"status": "completed"' "$SAVE_DIR/results/$name/$metrics" 2>/dev/null; then
                echo "== skip $name (already completed)"
            else
                jobs+=("$task $algo $seed")
            fi
        done
    done
done

if [ ${#jobs[@]} -eq 0 ]; then
    echo "== nothing to do"; exit 0
fi

NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
THREADS="${THREADS:-$(( NCPU / ${#jobs[@]} > 0 ? NCPU / ${#jobs[@]} : 1 ))}"
echo "== ${#jobs[@]} runs in parallel, $THREADS threads each ($NCPU cores):"
printf '   %s\n' "${jobs[@]}"
[ "${DRY_RUN:-0}" = 1 ] && exit 0

export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
       TF_NUM_INTRAOP_THREADS="$THREADS" TF_NUM_INTEROP_THREADS=2
mkdir -p "$LOG_DIR"

run_one() {
    local task=$1 algo=$2 seed=$3
    local name="${algo}_${task}-expert-v0_seed=${seed}_expert_frac=${FRAC}"
    if TASKS=$task ALGOS=$algo SEEDS=$seed FRACS=$FRAC SAVE_DIR=$SAVE_DIR PUSH=0 bash run_paper_table7.sh; then
        echo "== $(date '+%F %T')  finished $name"
        if [ "${PUSH:-0}" = 1 ]; then
            (
                flock 9
                git add -f "$SAVE_DIR/results/$name" "$SAVE_DIR/tb/$name" &&
                    git commit -q -m "Results: $name" &&
                    git pull -q --rebase --autostash && git push -q &&
                    echo "== pushed $name" || echo "== WARNING: could not push $name, results are only local"
            ) 9>"$LOCK"
        fi
    else
        echo "== $(date '+%F %T')  FAILED $name"
    fi
}

for job in "${jobs[@]}"; do
    read -r task algo seed <<< "$job"
    log="$LOG_DIR/${algo}_${task}_seed=${seed}.log"
    run_one "$task" "$algo" "$seed" > "$log" 2>&1 &
    echo "== $(date '+%F %T')  started $algo $task seed $seed (log: $log)"
done

wait
echo "== $(date '+%F %T')  all runs done"
grep -h -E '^== .*(finished|FAILED|pushed|WARNING)' "$LOG_DIR"/*.log || true
