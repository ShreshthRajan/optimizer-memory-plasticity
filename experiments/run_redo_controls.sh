#!/bin/bash
# ReDo repair controls and continual backprop, random-label MNIST, 100 tasks x 500 steps, 5 seeds (Nov 30).
cd "$(dirname "$0")"; [ -f ~/venv/bin/activate ] && . ~/venv/bin/activate
{
for lr in 1e-3 3e-4; do
  for s in 3 4; do for c in adam_b0.9_redo adam_b0.9_redo_vfloor; do echo "$c $lr $s"; done; done
  for s in 0 1 2 3 4; do for c in adam_b0.9_redo_keepv adam_b0.9_redo_vinit adam_b0.9_redo_bc adam_b0.9_redo_bc_vfloor \
      adam_b0.9_cbp adam_b0.9_cbp_vfloor adam_b0.9_cbp_global adam_b0.9_cbp_global_vfloor; do echo "$c $lr $s"; done; done
done
} | xargs -P 32 -L 1 sh -c 'python exp9_plasticity_benchmark.py --task randlabel --n_tasks 100 --T 500 --cond $0 --lr $1 --seed $2'
echo RUN_DONE
