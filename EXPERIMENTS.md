# Experiments and results

One entry per experiment: the task, the model, the intervention, what is held fixed, the metric, and the
result. Every number comes from the JSON named in the entry. Scripts are in `experiments/`, outputs in
`results/`. Optimizers are hand-written (bias-corrected Adam) so the moments can be read and edited.

## Shared definitions

- **Adam state.** First moment m (EMA of gradients, rate β1), second moment v (EMA of squared gradients,
  rate β2 = 0.999), and the step counters used for bias correction. Memory horizon τ1 = 1/(1 − β1) steps.
- **Task switch.** The data-generating rule changes at a fixed step (the task boundary). The network never
  sees a boundary signal.
- **Reset interventions** (applied at a boundary): *reset m* sets m = 0 and its step counter to 0; *reset v*
  sets v = 0 and its counter to 0; *reset both* is a fresh optimizer on the same weights; *short β1* keeps
  (m, v) but uses β1 = 0.8 (or 0.5) from the boundary on.
- **Frozen-weight branch.** At a boundary, the exact weights and optimizer state are copied into several
  branches. Branches differ only in the optimizer-state intervention, so at the branch point every branch
  has the same weights, loss, gradient, Hessian, and Jacobian.
- **Per-step update matching.** In branch experiments every update vector is rescaled to the same RMS on
  every step, so branches take equal-size steps and differ only in update direction.
- **Two plasticity metrics.** *Adaptation speed*: accuracy (or loss drop) a few steps after a switch.
  *Long-run plasticity*: accuracy at the end of each task, tracked over many tasks (Dohare et al. 2024;
  Lyle et al. 2023). Exp1 to exp7 use the first; exp9 uses both.

## Summary

| ID | Question | System | Status | Headline |
|---|---|---|---|---|
| exp1 | Does τ1 or χ = τ1/T organize adaptation speed? | MLP, rotating teacher | done | Speed tracks τ1, not χ |
| exp1b | Does optimizer state alone change next-task learning? | MLP, rotating teacher | done | Yes, at equal weights and step size |
| exp2 | Same questions in a solvable model; Adam vs SGD vs Muon | linear associative memory | done | τ1 again; Muon slowest |
| exp3 | Replicate exp1/exp1b on a standard benchmark | MLP, Permuted-MNIST | done | Replicates |
| exp4 | Does an online β1 rule beat fixed β1? | MLP, Permuted-MNIST, mixed task lengths | done | No; short fixed β1 as good |
| exp5 | Does gradient noise change the best τ1? | MLP, noisy rotating teacher | done | Yes; best τ1 rises with noise |
| exp6 | Does a boundary reset restore speed (CIFAR)? | CNN, label-permuted CIFAR-10 | done | Reset no; short β1 yes |
| exp7 | Same on MNIST with a CNN | CNN, label-permuted MNIST | done | Reset no; short β1 yes |
| exp8 | Carry vs reset Adam state across SFT to RL | Qwen2.5-0.5B, GSM8K | paused | Pipeline works; no result |
| exp9 | Long-run plasticity with tuned LR; optimizer vs weight interventions | MLP, random-label and Permuted-MNIST, 100 tasks | done | optimizer side ≤ 6 pts (incl. β2, ε); weight side 50+; ReDo + v floor halves ReDo's error |
| exp9-ctrl | Why does the floor help ReDo? ReDo restart variants, continual backprop | MLP, random-label MNIST, 100 tasks, 5 seeds, one machine | done | zeroed v is a flaw; floor is the only fix that helps at both lrs; CBP fails at its default rate |
| exp9-floor | Where does the floor act in ReDo + floor? | MLP, random-label MNIST, 100 tasks, 5 seeds, one machine | done | entirely on the revived weights; their steps 4-6x the rest without it |
| exp15 | ReDo + floor on a CNN | CNN, random-label MNIST, 50 tasks, 5 seeds | done | floor raises ReDo 0.84 → 0.88 (lr 1e-3, p 0.29) and 0.40 → 0.59 (3e-4, p 2e-5) |
| exp9-wide | ReDo + floor in a 4x wider MLP | MLP 784-1024-1024-10, random-label MNIST, 100 tasks, 5 seeds | done (Adam at 3e-4: 4 seeds) | Adam collapses; ReDo alone ~1.00; floor ties at 1e-3, hurts at 3e-4 (0.975 → 0.945) |
| exp9/15-rule | One restart rule across 3 networks x 2 lrs | MLP-256, CNN, MLP-1024; 5 seeds | done | floor 0.3 on revived weights: +3 to +25 pts in 4 settings, tie at ceiling, -0.8 in 1 |
| exp14 | ReDo / ReDo + floor at scale | ResNet-18 (± batch norm), random-label CIFAR-100, course A10G GPU | done | with BN no plasticity loss; without BN unstable at every lr; repair untested |
| exp10 | Is lost plasticity stored in the weights or the optimizer state? | MLP, random-label MNIST | done | state for K ≤ 2, weights from K ≈ 3 |
| exp11 | Does Adam's per-parameter gain kill quiet units? | MLP, random-label MNIST | done | no: dying units' gain ≈ live; β2 0.9, ε 1e-4, v floor all collapse |
| exp12 | What in the aged state carries the early deficit? | MLP, random-label MNIST | done | v's near-zero entries |
| exp12b | Where are v's near-zero entries? | MLP, random-label MNIST | done | half on always-zero pixels; rest on dead units and quiet weights |
| exp12c | Which near-zero entries carry the deficit? | MLP, random-label MNIST | done | only those that get gradients: dead-unit and quiet-live entries |
| exp13 | exp10 on a CNN | CNN, random-label MNIST | done | both stages replicate |

## exp1: memory horizon versus task length (`exp1_optmem_cl.py`, `results/exp1_results.json`, fig1)
- **Task.** Regression. Inputs x in R^20, standard normal. Teacher: one tanh hidden layer of width 64. At each
  boundary the teacher's input space is rotated by π/2 in a fixed random 2-D plane, so every task is a new
  function of the same inputs. T steps per task, 40 tasks, batch 64.
- **Model.** Student MLP 20-64-64-1, tanh. Adam, lr 3e-3.
- **Intervention.** Sweep β1 ∈ {0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995} × T ∈ {20, 50, 100, 200}.
- **Metric.** Fractional loss drop 10 steps after each switch, averaged over tasks 9 to 40, 4 seeds.
- **Result.** Speed falls with τ1 at every T. corr(speed, log τ1) = −0.96 vs −0.88 for log χ; spread across T
  is 0.24 (CV) at fixed τ1 and 0.68 to 0.79 at fixed χ.

## exp1b: frozen-weight optimizer-state branch (`exp1b_causal_hardened.py`, `results/exp1b_results.json`, fig_hardened_causal)
- **Task.** As exp1, T = 100, β1 = 0.98 during a 12-task warmup.
- **Intervention.** At the 13th boundary, branch into: keep, reset m, reset v, reset both, short β1 (0.8),
  and transplant (m, v) from a network trained on an unrelated teacher. Per-step update matching to the
  natural first-step RMS of *keep*.
- **Held fixed.** Weights, data order, step size.
- **Metric.** New-task MSE on 512 fixed points after 40 steps (lower is better), 8 seeds, mean ± SEM; top
  Hessian eigenvalue by power iteration every 8 steps.
- **Result.** Short β1 0.0218 ± 0.0015 vs keep 0.0278 ± 0.0027. Reset m 0.0268, reset both 0.0276 (both
  equal to keep within SEM). Reset v 0.0359 (worse). Hessian top eigenvalue identical (16.44) in all
  branches at the branch point, diverging after about 8 steps. Not supported at 8 seeds: momentum–gradient
  anti-alignment (−0.05 ± 0.32) and a penalty for transplanted state (0.0285 vs 0.0278).

## exp2: associative memory (`exp2_assoc_mem.py`, `results/exp2_results.json`, figs 3–4)
- **Task.** Linear associative memory W ∈ R^{64×64}; 200 keys with fixed random embeddings, 50 classes, Zipf
  key frequencies (α = 1). Keys split into 10 blocks; a new block joins the training distribution every T steps.
- **Intervention.** β1 sweep; optimizer = SGD, Adam, Muon (Newton–Schulz orthogonalized momentum), update RMS
  matched across optimizers.
- **Metric.** Recall of the newest block after a fixed number of steps; recall of the first block at the end.
- **Result.** Recall of new blocks falls with τ1 at every T (T = 20: 0.61 at β1 = 0.5, 0.085 at 0.99); χ does
  not collapse it. At T = 80: SGD 0.184, Adam 0.193, Muon 0.111 new-block recall.

## exp3: Permuted-MNIST (`exp3_permuted_mnist.py`, `results/exp3_results.json`, figs 5–6)
- **Task.** MNIST (real, 10k train subset). Each task applies a fresh random pixel permutation. T ∈ {50, 100,
  200, 400}, 10 tasks.
- **Model.** MLP 784-256-256-10, ReLU, Adam lr 1e-3, batch 64.
- **Interventions.** (a) β1 sweep {0.5 … 0.99} × T; (b) frozen-weight branch after 8 tasks at T = 200 with
  per-step update matching: keep, reset m, short β1 (0.8), fresh.
- **Metric.** (a) Test-accuracy gain 15 steps after a switch, 5 seeds; (b) test accuracy 5 steps after the branch.
- **Result.** (a) corr(speed, log τ1) = −0.95 vs −0.82 for log χ; CV across T 0.05 at fixed τ1 vs 0.50 at
  fixed χ. (b) Short β1 0.521, reset m 0.488, fresh 0.420, keep 0.387; branches converge by about 30 steps.

## exp4: online β1 rule (`exp4_adamem.py`, `results/exp4_results.json`, fig7)
- **Task.** Permuted-MNIST with task lengths alternating 200 and 40 steps (10 tasks), MLP as exp3, lr 1e-3.
- **Arms.** Fixed β1 ∈ {0.5, 0.9, 0.99}; periodic m reset every 60 steps; oracle m reset at true boundaries;
  an online rule setting β1 from the momentum–gradient cosine.
- **Result.** β1 = 0.5: new-task accuracy after 10 steps 0.80, forgetting 0.12, final mean accuracy 0.80;
  β1 = 0.9: 0.62, 0.22, 0.69. The online rule settles near β1 = 0.59 and matches β1 = 0.5. **Confound**: at one
  shared lr, β1 = 0.5 took about 2× the update RMS of β1 = 0.9; exp9 tunes lr per arm to remove this.

## exp5: gradient noise (`exp5_noise_regime.py`, `results/exp5_results.json`, fig8)
- **Task.** exp1's teacher with Gaussian label noise σ ∈ {0, 0.3, 1.0}, batch 8; metric is clean test MSE.
- **Result.** Best β1 is 0.8 at σ = 0 and 0.99 at σ = 1.0 (0.060 vs 0.075 at β1 = 0.5). On a mixed-length
  stream at σ = 1.0, an oracle that resets at boundaries and keeps long memory otherwise reaches 0.071 vs 0.078
  for the best fixed β1; two boundary-free rules reach 0.080.

## exp6 / exp7: boundary reset versus short horizon, CNN (`exp6_continual_cifar.py`, `exp7_lyle_cnn.py`, figs 9)
- **Task.** Label-permuted CIFAR-10 (exp6, 10k images) or MNIST (exp7): images fixed, the 10 labels permuted
  afresh at every boundary. T = 100, 8 tasks, batch 128, lr 1e-3.
- **Model.** CNN: two conv layers (32, 64 channels for CIFAR; 16, 32 for MNIST) with max-pooling, then a
  hidden layer of 128 (CIFAR) or 64 (MNIST).
- **Arms.** Adam β1 = 0.9; β1 = 0.9 with m reset at every boundary; β1 = 0.5.
- **Metric.** Test-accuracy gain 8 steps after each switch, averaged over tasks 2 to 8, 3 seeds.
- **Result.** CIFAR: 0.070, 0.032, 0.176. MNIST: 0.036 ± 0.015, 0.014 ± 0.006, 0.343 ± 0.028. Same lr
  confound as exp4.

## exp8: SFT to RL (`exp8_sft_rl_optmem.py`)
SFT of Qwen2.5-0.5B-Instruct on GSM8K, then hand-written GRPO with the Adam state carried, reset, or reset
with lr re-warm. Smoke runs passed; the pilot ran on FASRC gpu_test, which the TF says is not for experiments.
Paused; optional for the final report.

## exp9: long-run plasticity with tuned learning rates (`exp9_plasticity_benchmark.py`, `run_exp9*.sh`, `analyze_exp9.py`)
- **Why.** Exp3, 4, 6, 7 measured speed in the first 8 to 15 steps at one lr. A short window favours a short
  τ1 by construction, and at one lr a short β1 takes larger steps. Exp9 measures long-run plasticity with lr
  tuned per arm.
- **Task.** Random-label memorization: 2000 fixed MNIST training images; each task draws new uniform random
  labels (10 classes). 100 tasks × 500 steps, batch 128.
- **Model.** MLP 784-256-256-10, ReLU.
- **Arms.** Adam β1 ∈ {0, 0.5, 0.9, 0.99}; β1 = 0.9 with reset m / reset v / reset both / reset both + 100-step
  lr warmup at every boundary; SGD with momentum 0.9; shrink-and-perturb (w ← 0.8w + 0.1·w_fresh at each
  boundary) alone and with reset both. lr grid {1e-4, 3e-4, 1e-3, 3e-3} (SGD {1e-3 … 3e-2}); 3 seeds.
- **Metrics.** End-of-task training accuracy on the 2000 images (long-run plasticity); accuracy 25 steps into
  each task (speed); dormant ReLU fraction, weight norm, feature effective rank, update RMS, each at task end.
- **Result, random labels** (`results/exp9_randlabel_summary.json`, fig10, fig11; lr chosen per arm by mean
  end-of-task accuracy over all 100 tasks; 3 seeds). Plain Adam collapses at every β1 and lr: at lr ≥ 3e-4 to
  chance (0.10 to 0.11) by the last tasks, with 27 to 99% of units dead at the end (see below). Mean accuracy over all tasks at the best lr:
  β1 = 0: 0.305; 0.5: 0.310; 0.9: 0.304; 0.99: 0.258. Optimizer-state arms: reset m 0.299, reset both 0.331,
  reset both + warmup 0.350 (best lr 1e-4 for all; at lr 1e-4 reset both + warmup cuts the first-to-last drop from
  0.23 to 0.04, at a low accuracy level of 0.27 to 0.32); reset v diverges (0.11, non-finite updates: a stale m
  divided by a fresh, tiny v); SGD 0.247. Weight-side arms: shrink-and-perturb 0.844 (improves from 0.75 to 0.87
  across tasks), shrink-and-perturb + reset both 0.859; ReDo 0.894 to 0.910 at lr 1e-3 (0.77 to 0.95 across
  tasks; `exp9_redo_cloudB_summary.txt`). ReDo at lr 3e-4 still declines (0.74 to 0.51) with only 6% dead units.
  **ReDo + v floor** (same Mac, same seeds): lr 1e-3 last-10 accuracy 0.976 ± 0.001 vs ReDo 0.946 ± 0.002, mean over
  tasks 0.924 vs 0.897, dead units at the end 13% vs 21%; lr 3e-4 last-10 0.588 ± 0.041 vs 0.519 ± 0.006. The v floor
  alone does not help (collapse to 0.11). On Permuted-MNIST ReDo already holds at 0.93 to 0.94 and the floor changes
  nothing (within 0.5 points; `exp9_permuted_redo_vfloor_local.txt`).
- **Result, Permuted-MNIST** (`exp9_permuted_cloudA_summary.txt`, test accuracy, 3 seeds). Mild loss: Adam
  β1 0.9 lr 1e-3 0.938 to 0.914 (first 10 to last 10 tasks). Optimizer arms do not prevent it (reset m 0.909, reset
  both 0.911, reset both + warmup 0.906, β1 0 or 0.5 0.917 to 0.920, SGD 0.915). Weight arms do: shrink-and-perturb
  0.943, ReDo 0.943 to 0.944, no decline.
- **β2 and ε, tuned lr** (`results/exp9_b2eps_cloudA_summary.txt`, raw JSON in `results/exp9/`, 3 seeds, lr 1e-4 to 3e-3).
  Random labels, mean over all tasks at the best lr (1e-4 for all): β2 0.99 0.322, β2 0.9 0.310, ε 1e-4 0.317 (plain
  Adam 0.304); every one ends at chance at lr ≥ 3e-4. Permuted-MNIST last-10 test accuracy 0.911 to 0.920 (Adam 0.914).
- **ReDo controls and continual backprop** (`analyze_redo_controls.py`, `results/exp9_redo_controls_summary.json`, raw
  JSON in `results/exp9/randlabel_cloudC/`; all on cloud machine C, 5 seeds; ReDo and ReDo + floor seeds 0 to 2 re-run
  there so every arm shares one machine). Last-10 accuracy, lr 1e-3 / 3e-4:
  ReDo (moments zeroed, shared step count) 0.955 ± 0.008 / 0.532 ± 0.021; ReDo + floor 0.978 ± 0.006 (Welch p 0.003) /
  0.613 ± 0.038 (p 0.009); ReDo keep old v 0.966 ± 0.003 (p 0.07) / 0.663 ± 0.011; ReDo v = tensor mean 0.844 ± 0.106 /
  0.698 ± 0.026; ReDo own bias correction 0.869 ± 0.040 / 0.702 ± 0.052; + floor 0.873 / 0.697. Continual backprop
  (ρ 1e-4, maturity 100, decay 0.99, AdamGnT-style per-element step count) 0.470 / 0.605, + floor 0.464 / 0.596;
  with a shared step count 0.340 / 0.648, + floor 0.467 / 0.545. Dead at the end: ReDo 0.19, + floor 0.15, CBP 0.40.
  Reading: zeroing the revived weights' v under a shared step count is a flaw (every alternative beats it at 3e-4), but
  only the floor helps at both lrs, and the restart variants do not single out one mechanism. CBP at its published
  rate does not keep up with this stream.
- **State variable** (`analyze_state_law.py`, `state_law_randlabel.json`, re-run Nov 30 with all arms). Fit end-of-task
  accuracy on (live-unit fraction, lr) using only plain-Adam arms (β1 0, 0.5, 0.9, 0.99); predict held-out arms.
  Held-out R² (mean absolute error): reset m 0.954 (0.015), reset both 0.956 (0.017), reset both + warmup 0.929
  (0.019), v floor 0.983 (0.010). Weight-side arms are not predicted: shrink-and-perturb 0.570, shrink-and-perturb +
  reset both −0.44, ReDo −0.56, ReDo + v floor 0.14. SGD fails with nominal lr (−17.7) and is predicted with realized
  update size in place of lr (0.879; the resets drop to 0.84 to 0.89 under that model).
- **Dead fraction at the end of 100 tasks, plain Adam** (exp9 JSON): 0.27 to 0.42 at lr 1e-4, 0.47 to 0.80 at 3e-4,
  0.48 to 0.98 at 1e-3, 0.66 to 0.99 at 3e-3 (range over β1).
- **v floor alone** was run only at lr 3e-4 and 1e-3 (mean 0.187, 0.148), matching plain Adam at those lrs (0.186, 0.144).

## exp9-floor: where the floor acts (`run_dec6.sh`, raw JSON in `results/exp9/randlabel_cloudD/`, Dec 6)
- **Setup.** As the ReDo controls (random-label MNIST, MLP, 100 tasks, 5 seeds, one cloud machine). New arms apply the
  floor only to the entries ReDo revived at the latest task boundary (`redo_vfloor_revived`) or only to every other
  entry (`redo_vfloor_others`). Every ReDo arm logs, over the first 50 steps of each task, the mean |update| on revived
  entries and on the rest.
- **Result.** Last-10 accuracy, lr 1e-3 / 3e-4: ReDo 0.955 / 0.532 (identical to the exp9-ctrl runs, same seeds);
  floor everywhere 0.978 / 0.613; floor on revived weights only 0.979 (p 0.002) / 0.614 (p 0.04); floor on all other
  weights only 0.945 / 0.492 (no gain; slightly worse). Under plain ReDo, revived weights take steps 4.2 to 5.8 times
  the size of the rest's (median over tasks); with the floor, 0.75 to 1.05 times.
- **Prediction.** A revived weight restarts m = v = 0 while the network's step count keeps running, so its bias
  corrections are ~1 and, for a steady gradient, its step relative to a settled weight is (1 − β1ⁿ)/√(1 − β2ⁿ) after n
  steps: peak 6.6× at n = 12, mean 5.6× over the first 50 steps (`make_slide_figures.py`, s8). Measured median over
  tasks: 4.2× (lr 1e-3) and 5.8× (lr 3e-4).
- **Reading.** The floor's gain comes entirely from the revived weights, consistent with oversized early steps on
  revived weights being the flaw. Open: why per-element bias correction (normal-size steps from the first step, with
  bias-corrected m) hurts at lr 1e-3.

## exp9-wide: 4x wider MLP (`run_wide.sh`, `--width 1024`, raw JSON in `results/exp9/randlabel_wide1024/`, Dec 6)
- **Setup.** As exp9 random labels with hidden width 1024 (16x the weights), 100 tasks, 5 seeds, lr 1e-3 and 3e-4.
- **Result.** Last-10 accuracy, lr 1e-3 / 3e-4: Adam 0.111 / 0.111 (dead 93% / 48%); ReDo 1.000 / 0.975 ± 0.003 (dead
  29% / 16%); ReDo + floor 1.000 / 0.945 ± 0.008 (Welch p 7e-4, lower). Mean over all tasks at 1e-3: ReDo 0.995, + floor
  0.979 (the floor slows learning on early tasks).
- **Reading.** The floor raises ReDo's accuracy only where ReDo alone falls short (small MLP, CNN). In the wider
  network ReDo alone saturates and the floor costs accuracy. The repair is regime-dependent, not general.

## exp15: ReDo + floor on a CNN (`exp15_cnn_redo.py`, `results/exp15/`, Dec 6)
- **Setup.** Random-label MNIST, CNN of exp13 (conv16, conv32, fc64), 50 tasks × 500 steps, 5 seeds, lr 1e-3 and 3e-4.
  ReDo acts on dead channels and units (zero on all 512 probe images and positions).
- **Result.** Last-10 accuracy: Adam 0.110 / 0.109 (chance; 57 to 59% dead); ReDo 0.841 ± 0.051 / 0.399 ± 0.032;
  ReDo + floor 0.875 ± 0.031 (Welch p 0.29) / 0.592 ± 0.030 (p 2e-5). Dead at the end: ReDo 0.20 / 0.32, + floor 0.14 /
  0.17.

## exp9-rule / exp15-rule: one restart rule? (`run_rule_A.sh`, raw JSON in `results/exp9/randlabel_ruleA/` and `results/exp15/`, Dec 6 evening)
- **Arms** (all ReDo; differ only in how revived weights restart): floor on revived weights only at 0.03, 0.1, 0.3 of the
  layer mean (`frev*`); floor 0.1 on revived weights for the first 100 steps of each task only (`frev_t100`); per-weight
  bias correction for both moments (`bc`, as AdamGnT), for m only (`bc_m`), for v only (`bc_v`). 5 seeds.
- **Last-10 accuracy** (ReDo baseline in brackets; p = Welch vs ReDo):
  - MLP-256, lr 1e-3 [0.955]: frev0.03 0.971, frev0.1 0.979, frev0.3 0.982 (p 0.001), t100 0.968, bc 0.869, bc_m 0.813, bc_v 0.793.
  - MLP-256, lr 3e-4 [0.532]: frev0.03 0.524, frev0.1 0.614, frev0.3 0.680 (p 1e-5), t100 0.696, bc 0.702, bc_m 0.487, bc_v 0.722.
  - CNN, lr 1e-3 [0.841]: frev0.03 0.811, frev0.1 0.834, frev0.3 0.925 (p 0.03), t100 0.792, bc 0.993, bc_m 0.279, bc_v 0.995.
  - CNN, lr 3e-4 [0.399]: frev0.03 0.609, frev0.1 0.667, frev0.3 0.650, t100 0.675, bc 0.425, bc_m 0.155, bc_v 0.457.
  - MLP-1024, lr 3e-4 [0.975]: frev0.03 0.968, frev0.1 0.969, frev0.3 0.967, t100 0.968, bc 0.958, bc_m 0.926, bc_v
    0.966; floor on all weights 0.945. Every variant is slightly below ReDo here (p 0.03 to 0.05 for the floors).
  - MLP-1024, lr 1e-3 [1.000]: every arm 1.000 over the last 10 tasks (ceiling); mean over all tasks: ReDo 0.995,
    frev0.3 0.997, frev0.1 0.994, floor on all weights 0.979.
- **Summary for the floor at 0.3 on revived weights:** +2.7 (MLP-256, 1e-3), +14.8 (MLP-256, 3e-4), +8.4 (CNN, 1e-3),
  +25.1 (CNN, 3e-4) points over ReDo; tie at ceiling (MLP-1024, 1e-3); -0.8 points (MLP-1024, 3e-4).
- **Reading.** Floor on revived weights at 0.3 of the layer mean is the only rule above ReDo in all four MLP/CNN
  settings. Correcting m's bias without correcting v's (bc_m) is the worst rule everywhere: a full-size momentum divided
  by an uncorrected, near-zero v gives the largest steps, consistent with Proposition 1. Restarts with v's bias corrected
  (bc, bc_v) are network-dependent: best on the CNN at 1e-3 (0.99), worst on the MLP at 1e-3 (0.79 to 0.87). Where ReDo alone saturates (MLP-1024),
  the floor on revived weights costs under 1 point (0.967 to 0.969 vs 0.975), against 3 points for the floor on all
  weights (0.945): restricting the floor to revived weights is the safer rule.

## exp14: ReDo and the floor on ResNet-18, random-label CIFAR-100 (`exp14_resnet_cifar100.py`, `results/exp14/`)
- **Setup.** 2500 CIFAR-100 training images (per-channel standardized), new uniform random labels over 100 classes each
  task, 500 steps per task, batch 128, Adam lr 1e-3, bf16 autocast. ResNet-18 (CIFAR stem) with batch norm (40 tasks)
  or without (convs with biases, 30 tasks). ReDo acts on block-internal channels with normalized activation ≤ 0.1
  (Sokar et al.'s score) at each boundary. Arms: Adam, ReDo, ReDo + floor, floor alone; 2 seeds. Course Open OnDemand
  PHYS 240 GPU app, NVIDIA A10G. With batch norm, the floor-only arms were stopped at task 9 to free the GPU.
- **Group norm (Dec 6 evening, `results/exp14_gn/`, course L4 GPU).** Pilot (Adam, 6 tasks): group norm at lr 3e-3 is
  the setting that loses channels yet trains (32% dead by task 6, accuracy 1.0); batch norm at 1e-2 loses 14%, other
  settings under 7%. Main run, 30 tasks, seeds 0 and 1 (several runs stopped at task 28 or 29 after a GPU
  out-of-memory error): Adam ends with 33 to 38% dead channels and fails (accuracy < 0.9) on 3 and 5 of 30 tasks (mean
  0.908, 0.837); ReDo 3 to 6% dead, 1 and 3 failures (0.969, 0.935); ReDo + floor 0.1 on revived weights 11 to 13% dead,
  1 failure each (0.969, 0.967); ReDo + floor on all weights 0.953 (one seed complete). Two seeds: the ReDo variants are
  within noise of each other. Seeds 2 and 3 of Adam, ReDo, and ReDo + revived floor were launched at 9:55 PM.
  **4 seeds (pulled Dec 7):** every arm fails task 0 (accuracy 0.04 to 0.12: lr 3e-3 from a fresh init is too high for
  the first task). Mean accuracy over tasks 1 to 29: Adam 0.872 (0.794 to 0.936; 37% dead at the end), ReDo 0.975
  (0.941 to 0.998; 5% dead; p = 0.03 vs Adam), ReDo + floor 0.1 on revived weights 0.998 (0.995 to 0.999; 11% dead; no
  failed task after task 0 in any seed; p = 0.21 vs ReDo). The floor makes ReDo consistent across seeds; the mean gain
  is not significant with 4 seeds.
- **Result.** With batch norm (2 seeds, 40 tasks): 100% end-of-task training accuracy on every task for every arm, no
  dead channels (dormant ≤ 6%), accuracy after 50 steps rises over the stream (0.02 → 0.3 to 0.7); ReDo revives 191 and
  363 channels over 40 tasks. No plasticity loss, so ReDo and the floor have nothing to act on. Without batch norm: at lr
  1e-3 about half the channels die in task 0 and all arms reach chance (Adam after 2 to 6 tasks, ReDo ± floor after 1,
  floor alone after 11 to 12); at 3e-4 and 1e-4 (first 20 tasks) accuracy alternates between ~0.9 and chance and every
  arm ends near chance (last-5 0.01 to 0.22). The no-BN network does not train stably at these lrs, so the repair is
  untested at ResNet scale.

## exp16: neuron life cycle (`exp16_neuron_lifecycle.py`, `analyze_exp16.py`, `results/exp16_summary.json`; raw npz in `results/exp16/`; Dec 7)
- **Question (TF at the talk):** is the distribution a neuron samples from different before the task, after it dies, and
  after it refires? Is it more spread in a small or a large network?
- **Setup.** Random-label MNIST, 40 tasks, widths 256 and 1024, lr 1e-3 and 3e-4, 3 seeds; Adam, ReDo, ReDo + floor 0.3
  on revived weights. Per hidden unit on 512 probe images: firing rate, pre-activation mean, weight norm, v; for revived
  units also after 10, 50, 500 steps, their update size relative to the median other unit, and whether they are dead again
  at the end of the task.
- **Result.** Fresh units fire on 50% of probes with mean pre-activation ≈ 0. Units fire on about 1% of probes in the
  check before they die. Under ReDo, revived units move 4.6 to 7.7x as far per step as the rest in their first 10 steps
  (median; matches Proposition 1). At lr 1e-3 that sends them straight back into the dead region: after 10 steps their
  median pre-activation is -1.7 (width 256) and -3.1 (width 1024), firing 0%, and 61% / 72% are dead again by the task's
  end. With the floor, revived units take much smaller first steps (0.02 to 0.03x the rest's), stay near the fresh
  distribution after 10 steps (firing 51% / 17%, pre-activation 0.0 / -0.2), and only 6% / 43% die again. At lr 3e-4,
  ReDo's re-death is 13% / 43%, the floor's 0% / 0%.
- **Small vs large.** The revived step ratio is larger and more spread in the small network (width 256: IQR 3.5 to 7.9 at
  1e-3, 6.2 to 9.6 at 3e-4; width 1024: 3.2 to 5.4 and 3.9 to 5.9).
- **Also.** Under plain Adam the surviving units of the width-256 net fire on ~100% of probes (they have become linear),
  while the rest are dead.

- **Fresh-Adam restarts (Dec 7 evening; arms redo_bc, redo_bc_m, redo_bc_v; same protocol, raw npz in `results/exp16/`).**
  Width 256, lr 1e-3 (width 1024 in brackets). Own bias correction for m and v (`bc`, as AdamGnT): revived units step
  1.2x (0.8x) the rest in their first 10 steps, keep firing (64% (11%) of probes after 10 steps), and only 2% (31%) die
  again, so this restart does fix re-death. m only (`bc_m`): 16.6x (8.4x) steps, pre-activation -7.3 after 10 steps,
  83% (81%) die again, the worst arm. v only (`bc_v`): 0.7x steps, 1% (18%) die again.
- **Reading.** The fresh-Adam restart's lower accuracy on the small MLP at lr 1e-3 (last-10 0.827 here, vs 0.892 for
  ReDo and 0.891 for the floor; 40 tasks, 3 seeds) does not come from revived units dying again: it re-kills fewer units
  than any other arm and ends with fewer dead units at task ends (3,780 dead unit-observations vs 10,694 for ReDo), yet
  learns worse. So under this restart, dead-unit count stops predicting accuracy; what else it changes is still open.
  The m-only correction confirms Proposition 1's mechanism in the extreme: full-size momentum over an uncorrected,
  near-zero v gives 8 to 17x steps and kills most revived units.

## exp17: swap over a distribution of new tasks (`exp17_swap_many_tasks.py`, `results/exp17_summary.json`, fig17)
- **Setup.** exp10's matched-step swap, ages K in {1, 2, 3, 5, 8}, each pairing tested on 10 different new random-label
  tasks per seed, 5 seeds (50 tasks per cell).
- **Result (median [IQR]).** K = 1: fresh 0.963 [0.960, 0.969], new weights + old memory 0.914 [0.904, 0.921], old
  weights 0.984 / 0.981. K = 3: 0.964 vs 0.904; old weights 0.769 / 0.714. K = 8: 0.965 vs 0.945; old weights 0.126 /
  0.122. The single-task result holds across tasks with tight spread.

## exp10: weights × optimizer-state transplant (`exp10_state_transplant.py`, `results/exp10_results*.json`)
- **Question.** After K tasks, is the lost ability to learn stored in the weights or in Adam's state?
- **Task.** The random-label stream of exp9. Train Adam (β1 0.9, β2 0.999) for K tasks; save weights W_K and
  state S_K = (m, v, step counters). W_0 is a separate fresh initialization; S_0 is all zeros.
- **Intervention.** Each of the four pairings (W_K,S_K), (W_K,S_0), (W_0,S_K), (W_0,S_0) learns the same new
  random-label task with the same minibatch order for 500 steps, under two regimes: *natural* (Adam as is) and
  *matched* (each update rescaled to the update RMS that (W_0,S_0) takes at the same step).
- **Ages and lrs.** K ∈ {0, 10, 30, 60} at lr 1e-3 (5 seeds) and lr 1e-4 (3 seeds); K ∈ {0, 1, 2, 3, 5, 8} at lr 1e-3.
- **Metric.** Training accuracy on the 2000 images after 500 steps of the new task.
- **Result (lr 1e-3; K ∈ {0,10,30,60} 5 seeds, K ∈ {1,2,3,5,8} 5 seeds; `transplant_summary.json`, fig12).** Matched steps, mean over seeds:
  K = 1: aged weights 0.984 (fresh or aged state), fresh weights + aged state 0.915 ± 0.03, fresh/fresh 0.964.
  K = 2: 0.94 to 0.95 vs 0.900; K = 3: 0.75 to 0.81 vs 0.898 (crossover); K = 5: 0.29 to 0.35 vs 0.925;
  K ≥ 8: aged weights 0.10 to 0.13 (chance 0.10) with either state, fresh weights + aged state 0.94 to 0.97.
  Natural steps: a fresh state on aged weights beats the aged state at K = 1 to 5 (0.950 vs 0.925 at K = 1,
  0.685 vs 0.600 at K = 3), then neither helps. Earlier note (K ≥ 10, 2 seeds): Aged weights fail whatever the state: (W_K,S_K) 0.11, (W_K,S_0)
  0.12, chance is 0.10. Aged state on fresh weights is fine: (W_0,S_K) 0.98 natural, 0.94 to 0.97 matched, vs
  (W_0,S_0) 0.96. At K = 2 (smoke test, 1 seed) the aged state did hurt: (W_0,S_K) 0.90 vs 0.96.

## exp12b: where the near-zero v entries are (`exp12b_near_zero_v_origin.py`, `results/exp12b_near_zero_v_origin.json`)
- **Setup.** exp12's stream (Adam lr 1e-3), K ∈ {1, 2, 3, 5}, 5 seeds. Classify v entries below 1e-3 × tensor mean in
  l1 and l2 by: l1 column of a pixel that is zero on all 2000 training images (152 such pixels); row of a unit dead on
  all 2000 images; l2 column fed by a dead layer-1 unit; other.
- **Result (K = 2).** Near-zero: 35% of l1 entries, 6% of l2. Of l1's: 55% zero pixels, 17% dead-unit rows, 28% other.
  Of l2's: 87% columns fed by dead layer-1 units. The share on dead units rises with K (l1 dead rows 10% at K = 1,
  30% at K = 5). The earlier note that the near-zero entries are "weights of units that went quiet" was wrong.

## exp12c: targeted floor (`exp12c_targeted_floor.py`, `results/exp12c_targeted_floor_K{1,2}.json`)
- **Setup.** exp12 protocol (fresh weights, matched steps, fresh m, aged v), 8 seeds. Floor (0.1 × tensor mean) applied
  only to: entries of units dead in the aged network; l1 entries of zero pixels; all other entries; or all.
- **Result.** K = 2: fresh 0.964 ± 0.006, aged v 0.906 ± 0.009, floor zero-pixel 0.906 (no change), floor dead-unit
  0.937 ± 0.006, floor other 0.929 ± 0.014, floor all 0.969 ± 0.007. K = 1 (5% dead): aged v 0.923, dead-unit 0.926,
  other 0.947, all 0.965.
- **Reading.** Near-zero v entries hurt only on weights that get a gradient in the new task. Weights of units dead in
  the aged network and quiet weights of live units share the deficit; dead-unit entries carry more as more units die.

## exp13: transplant on a CNN (`exp13_transplant_cnn.py`, `results/exp13_cnn_transplant_log.txt`)
- **Setup.** exp10 with a CNN (conv 16, conv 32, linear 64), ages K ∈ {1, 3, 10, 30}, 3 seeds; plus aged v alone,
  v mean-replaced, and v floored on fresh weights. A fresh CNN reaches only 0.37 to 0.50 in 500 steps.
- **Result.** Fresh weights + aged state (matched steps): K = 1: 0.26 to 0.33 vs fresh 0.37 to 0.46; K = 3: 0.26 to
  0.30 vs 0.38 to 0.48; K = 10: 0.33 to 0.40 vs 0.39 to 0.46; K = 30: 0.43 to 0.50 vs 0.43 to 0.50 (gone).
  v mean-replaced or floored restores the fresh level at every age. Aged weights: better than fresh at K = 1
  (0.49 to 0.72), at chance (0.10 to 0.12) from K = 10 with either state; 57 to 59% of units dead.

## exp11: gain on quiet units (`exp11_quiet_unit_gain.py`, `results/exp11/`)
- **Hypothesis.** A unit that goes quiet gets little gradient, so the v of its incoming weights decays and their
  gain lr/(√v̂ + ε) rises; the next gradient then takes an oversized step and kills the unit.
- **Part A.** Adam lr 1e-3 on the random-label stream, 40 tasks. Every 25 steps: each hidden unit's firing
  fraction on 512 probe images, the median gain of its incoming weights, and their gradient RMS. A death is a
  unit that fired at one check and is silent on every probe image at the next. Compare dying units with units
  alive at the same check, 1 to 4 checks before the death.
- **Part B.** Arms that change only the gain on quiet weights at fixed lr: default; v floor (v̂ ≥ 0.1 × tensor
  mean); ε = 1e-4; β2 = 0.9; SGD with momentum. End-of-task accuracy and dormant fraction, 3 seeds.
- **Result, part A (40 tasks).** Dying units' gain is 1.03 to 1.09× that of live units 1 to 4 checks before death;
  their gradient RMS 1.06 to 1.21×. The hypothesis is rejected: units do not die from inflated gains.
- **Result, part B (`results/exp11/*.json`, lr 1e-3, 40 tasks, 3 seeds).** Every arm collapses to chance: last-5
  accuracy Adam 0.110, β2 0.9 0.112 (95% of units dead at the end), ε 1e-4 0.108, plus v floor and SGD (see exp9).

## exp12: decomposition of the aged state (`exp12_state_decomposition.py`, `results/exp12_results*.json`, fig12 right)
- **Setup.** Fresh weights W_0, step size matched to the fresh/fresh reference at every step, the same new task
  and minibatch order; only the optimizer state differs. Ages K ∈ {1, 2, 3, 5}, lr 1e-3, 5 to 15 seeds per cell.
- **Variants.** full (aged m, v); m_only; v_only; v_shuffled (entries permuted within each tensor); v_alpha
  (spread shrunk: mean·(v/mean)^α, α ∈ {0.25, 0.5, 0.75}, mean kept); v_mean (every entry set to the tensor
  mean); v_floored (entries below 0.1 × tensor mean raised to it).
- **Result (K = 2).** fresh 0.963 ± 0.007; full 0.904 ± 0.010; m_only 0.932 ± 0.008; v_only 0.904 ± 0.007;
  v_shuffled 0.904 ± 0.008; v_alpha 0.911 to 0.914; v_mean 0.968 ± 0.003; v_floored 0.967 ± 0.008. 21 to 23% of
  v entries are below 1e-3 × the tensor mean after 1 to 2 tasks. Same ordering at K = 1, 3, 5.
- **Reading.** The early deficit is carried mostly by v and specifically by its near-zero entries: removing only
  those (floor) restores fresh-state learning, while shrinking the spread elsewhere does not. m adds a smaller
  deficit (0.932).
