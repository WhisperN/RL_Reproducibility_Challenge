#!/bin/bash
# Follow-up for TD3+BC on walker2d, whose 50/50 score (1.3 +- 1.1, 3 seeds) deviated from the paper's Table 7
# (28.8 +- 23.4, 5 seeds) while all other results matched. Existing seeds are kept, not replaced.
#
#   1. Control: TD3+BC on expert data only, seeds 0-2 (paper Table 2, walker2d-expert-v0: 105.7 +- 2.7).
#      Separates "the mixture breaks TD3+BC" from "our setup breaks TD3+BC on walker2d".
#   2. Seeds 3 and 4 of the 50/50 mixture, bringing TD3+BC to the paper's 5 seeds (0-2 are skipped as completed).
#
#   bash src/run_td3_walker_followup.sh         # about 5 runs x 1 h, results in src/results/full
#   PUSH=1 bash src/run_td3_walker_followup.sh  # also git commit + push each finished run (Renku sessions can vanish)
#
# Then, from src/:  python analyze_results.py results/full --out results/full/analysis
set -euo pipefail
cd "$(dirname "$0")"

FRACS=1.0 TASKS=walker2d ALGOS=td3_bc SEEDS="0 1 2" bash run_paper_table7.sh "$@"
FRACS=0.5 TASKS=walker2d ALGOS=td3_bc SEEDS="0 1 2 3 4" bash run_paper_table7.sh "$@"
