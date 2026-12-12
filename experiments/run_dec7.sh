#!/bin/bash
# Dec 7 (after the talk): neuron life cycle (exp16) at two widths, and the swap over 10 tasks (exp17)
cd "$(dirname "$0")"; . ~/venv/bin/activate
{
for s in 0 1 2 3 4; do echo "17 $s"; done
for lr in 1e-3 3e-4; do for s in 0 1 2; do for a in adam redo redo_frev; do echo "16 $a $lr $s 256 1"; echo "16 $a $lr $s 1024 2"; done; done; done
} | xargs -P 28 -L 1 sh -c 'if [ $0 = 17 ]; then python exp17_swap_many_tasks.py --seeds $1 --tag _s$1; else python exp16_neuron_lifecycle.py --arm $1 --lr $2 --seed $3 --width $4 --threads $5; fi'
echo DONE
