#!/bin/bash
# Dec 7 evening: life cycle of revived units under fresh-Adam-style restarts (own bias-correction count for m and v, m only, v only)
cd "$(dirname "$0")"; . ~/venv/bin/activate
for lr in 1e-3 3e-4; do for s in 0 1 2; do for a in redo_bc redo_bc_m redo_bc_v; do echo "$a $lr $s 256 1"; echo "$a $lr $s 1024 2"; done; done; done |
 xargs -P 24 -L 1 sh -c 'python exp16_neuron_lifecycle.py --arm $0 --lr $1 --seed $2 --width $3 --threads $4'
cd ../results && python ../experiments/analyze_exp16.py > /tmp/summary.txt 2>&1; tar cf /tmp/bc.tar exp16/*bc*; mkdir -p /tmp/parts && cd /tmp/parts && rm -f p* && split -b 700000 -d -a 3 /tmp/bc.tar p; md5sum /tmp/bc.tar > /tmp/bc.md5
echo DONE
