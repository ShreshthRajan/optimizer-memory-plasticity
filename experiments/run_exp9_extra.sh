#!/bin/bash
# Stage-1 fix (v floor) alone and combined with the stage-2 fix (ReDo). Waits for the resume grid.
cd "$(dirname "$0")"
while pgrep -f run_exp9_resume.sh >/dev/null; do sleep 15; done
for c in adam_b0.9_vfloor adam_b0.9_redo_vfloor; do for lr in 3e-4 1e-3; do for s in 0 1 2; do echo "$c $lr $s"; done; done; done \
 | xargs -P 7 -L 1 sh -c 'python3 exp9_plasticity_benchmark.py --task randlabel --n_tasks 100 --T 500 --cond $0 --lr $1 --seed $2'
echo EXTRA_DONE
