#!/bin/bash
# Dec 6 evening: restart-rule study on the width-256 MLP (exp9) and the CNN (exp15), 5 seeds, 2 learning rates
cd "$(dirname "$0")"; . ~/venv/bin/activate
{
for lr in 1e-3 3e-4; do for s in 0 1 2 3 4; do
  for c in adam_b0.9_redo_frev0.03 adam_b0.9_redo_frev0.3 adam_b0.9_redo_frev_t100 adam_b0.9_redo_bc_m adam_b0.9_redo_bc_v; do echo "exp9 $c $lr $s 256"; done
  for a in redo_frev redo_frev0.03 redo_frev0.3 redo_frev_t100 redo_bc redo_bc_m redo_bc_v; do echo "exp15 $a $lr $s 0"; done
done; done
} | xargs -P 32 -L 1 sh -c 'if [ $0 = exp9 ]; then python exp9_plasticity_benchmark.py --task randlabel --n_tasks 100 --T 500 --cond $1 --lr $2 --seed $3; else python exp15_cnn_redo.py --arm $1 --lr $2 --seed $3 --n_tasks 50; fi'
echo DONE
