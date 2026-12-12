# Code for "Optimizer Memory as Metaplasticity" (Physics 240 final paper)

Everything in the paper is produced by the scripts in `experiments/` from the result files in `results/`.
`paper/` holds the LaTeX source, figures and compiled PDF (`paper/main.pdf`). `demo_video.mp4` is a
narrated walkthrough of the main results, ending with a live run made with
`python exp9_plasticity_benchmark.py --task randlabel --n_tasks 40 --lr 3e-4 --cond <arm> --live` for the arms
`adam_b0.9`, `adam_b0.9_redo` and `adam_b0.9_redo_frev0.3` (logs and the render script in `experiments/demo/`). `EXPERIMENTS.md` logs every experiment's task, network, intervention,
seeds and result.

## Setup

Python 3.10+ with PyTorch 2.x, NumPy, SciPy and Matplotlib:

```bash
python -m venv venv && . venv/bin/activate
pip install torch numpy scipy matplotlib scikit-learn
```

MNIST is downloaded from OpenML on first use and cached in `data/` (not in the repository). CIFAR-100 (only for
ResNet-18, `exp14`) is downloaded to `~/data` by torchvision. MLP and CNN runs take minutes on a laptop CPU; the
ResNet-18 runs need a GPU (we used the course's A10G and L4 GPUs).

## Which script makes which result

| Paper | Script | What it does | Example command (from `experiments/`) |
|---|---|---|---|
| Fig. 1a, swap (one test task) | `exp10_state_transplant.py` | Trains an MLP for K tasks, then trains the four pairs of aged or fresh weights with aged or fresh Adam state on one new task, every update rescaled to the same size | `python exp10_state_transplant.py --ages 1,2,3,5,8 --seeds 5` |
| Fig. 1a bands, swap over 50 tasks | `exp17_swap_many_tasks.py` | The same swap, scored on 10 new tasks per seed | `python exp17_swap_many_tasks.py --seeds 0,1,2,3,4 --n_eval 10` |
| Sec. 4.2 partial swaps | `exp12_state_decomposition.py` | Fresh weights with the aged m only, v only, v shuffled, v replaced by its mean | `python exp12_state_decomposition.py` |
| Sec. 4.2, where near-zero v sits | `exp12b_near_zero_v_origin.py` | Classifies near-zero v entries (blank pixels, dead units, other) | `python exp12b_near_zero_v_origin.py` |
| Fig. 1b, group-wise floor | `exp12c_targeted_floor.py` | Floors one group of near-zero v entries at a time | `python exp12c_targeted_floor.py` |
| Sec. 4.1, CNN swap | `exp13_transplant_cnn.py` | The swap on the small CNN | `python exp13_transplant_cnn.py --ages 1,3,10,30` |
| Fig. 2a, 100-task runs; Table 1 (MLP) | `exp9_plasticity_benchmark.py` | The random-label (or permuted) MNIST stream with every intervention in `CONDS` (resets, decay rates, epsilon, SGD, floor, shrink-and-perturb, ReDo and its restart variants) | `python exp9_plasticity_benchmark.py --task randlabel --n_tasks 100 --cond adam_b0.9_redo --lr 1e-3 --seed 0` |
| Fig. 2a summary | `analyze_exp9.py` | Best learning rate per intervention, first- and last-ten-task accuracy | `python analyze_exp9.py` |
| Fig. 2b, live-unit law | `analyze_state_law.py` | Predicts held-out accuracy from live-unit fraction and learning rate | `python analyze_state_law.py` |
| Sec. 4.5, ReDo controls | `analyze_redo_controls.py` | ReDo variants: last-ten-task accuracy and Welch t-tests | `python analyze_redo_controls.py` |
| Table 1 (CNN), Fig. 4b | `exp15_cnn_redo.py` | ReDo and its restart variants on the CNN | `python exp15_cnn_redo.py --arm redo_frev0.3 --lr 1e-3 --seed 0` |
| Fig. 3, neuron life cycle | `exp16_neuron_lifecycle.py`, `analyze_exp16.py` | Logs revived units' step sizes, pre-activations, firing rates and re-death | `python exp16_neuron_lifecycle.py --arm redo --width 256 --lr 1e-3 --seed 0` |
| Fig. 4c, ResNet-18 | `exp14_resnet_cifar100.py` | ResNet-18 on random-label CIFAR-100 with batch, group or no normalization | `python exp14_resnet_cifar100.py --arm redo_vfloor --norm gn --lr 3e-3 --seed 0` |
| All paper figures | `make_paper_figures.py` | Draws Figs. 1 to 4 from saved results into `paper/figures/` | `python make_paper_figures.py` |

Launchers: `run_rule_A.sh` (restart-rule study, Table 1), `run_wide.sh` (MLP-1024), `run_redo_controls.sh` (floor
placement controls), `run_dec6.sh`, `run_dec7.sh`, `run_dec7b.sh`, `run_exp9_extra.sh`, `run_exp9_resume.sh`
(other sweeps). Each runs many seeds and learning rates in parallel with `xargs -P`.

Earlier exploratory experiments (`exp1` to `exp8`, `make_report_figures.py`, `make_slide_figures.py`) produced the
midterm, interim report and talk; the final paper does not use them.

## Build the paper

```bash
cd paper && tectonic main.tex
```
