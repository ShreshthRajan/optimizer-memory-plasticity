#!/bin/bash
# Dec 6: scale test, 4x wider MLP (784-1024-1024-10), random-label MNIST, 100 tasks, 5 seeds
cd "$(dirname "$0")"; . ~/venv/bin/activate
for lr in 1e-3 3e-4; do for s in 0 1 2 3 4; do for c in adam_b0.9 adam_b0.9_redo adam_b0.9_redo_vfloor; do echo "$c $lr $s"; done; done; done |
 xargs -P 16 -L 1 sh -c 'python exp9_plasticity_benchmark.py --task randlabel --n_tasks 100 --T 500 --cond $0 --lr $1 --seed $2 --width 1024 --threads 2'
echo DONE
