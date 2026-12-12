#!/bin/bash
# Run every remaining random-label exp9 job (main grid, shrink-and-perturb arms, low-lr extension),
# skipping any whose result file already exists. Safe to rerun after an interruption.
cd "$(dirname "$0")"
OUT=../results/exp9/randlabel
{
for c in adam_b0.9 adam_b0.5 adam_b0.99 adam_b0 adam_b0.9_reset_m adam_b0.9_reset_v adam_b0.9_reset_both adam_b0.9_reset_both_wu; do
  for lr in 1e-4 3e-4 1e-3 3e-3; do for s in 0 1 2; do echo "$c $lr $s"; done; done; done
for lr in 1e-3 3e-3 1e-2 3e-2; do for s in 0 1 2; do echo "sgdm $lr $s"; done; done
for c in adam_b0.9_snp adam_b0.9_snp_reset_both; do for lr in 1e-4 3e-4 1e-3; do for s in 0 1 2; do echo "$c $lr $s"; done; done; done
for c in adam_b0.9 adam_b0.5 adam_b0.99 adam_b0.9_reset_both adam_b0.9_reset_v adam_b0.9_snp; do for s in 0 1 2; do echo "$c 3e-5 $s"; done; done
} | while read c lr s; do
  f=$(python3 -c "print('$OUT/${c}_lr%g_s$s.json' % float('$lr'))")
  [ -f "$f" ] || echo "$c $lr $s"
done | xargs -P 7 -L 1 sh -c 'python3 exp9_plasticity_benchmark.py --task randlabel --n_tasks 100 --T 500 --cond $0 --lr $1 --seed $2'
echo RESUME_DONE
