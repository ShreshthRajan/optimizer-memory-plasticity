#!/bin/bash
# Dec 6 evening: restart-rule study on the width-1024 MLP, one learning rate per machine ($1), 5 seeds
cd "$(dirname "$0")"; . ~/venv/bin/activate
for s in 0 1 2 3 4; do for c in adam_b0.9_redo_vfloor_revived adam_b0.9_redo_frev0.03 adam_b0.9_redo_frev0.3 adam_b0.9_redo_frev_t100 adam_b0.9_redo_bc adam_b0.9_redo_bc_m adam_b0.9_redo_bc_v; do echo "$c $1 $s"; done; done |
 xargs -P 16 -L 1 sh -c 'python exp9_plasticity_benchmark.py --task randlabel --n_tasks 100 --T 500 --cond $0 --lr $1 --seed $2 --width 1024 --threads 2'
echo DONE
