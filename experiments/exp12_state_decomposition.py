"""Experiment 12: what in an aged Adam state slows learning on fresh weights?

exp10 found that early in the stream (K = 1 to 3 tasks), an aged optimizer state transplanted onto a fresh
network learns a new task worse than a fresh optimizer, even when every update is rescaled to the same RMS.
Matching the global step size leaves the per-weight allocation of step size intact, so the candidate carrier is
the per-weight pattern of the second moment v: a map of which weights were recently active, a per-synapse
plasticity gain set by history. This experiment takes the aged state apart.

All cells start from the SAME fresh weights W_0 and learn the same new random-label task with the same minibatch
order, step size matched to the (W_0, S_0) reference at every step. Only the optimizer state differs:
    fresh        m = 0, v = 0                                    (reference)
    full         aged m and v
    m_only       aged m, fresh v
    v_only       aged v, fresh m
    v_shuffled   aged v with its entries randomly permuted within each tensor (same values, pattern destroyed)
    v_mean       every entry of each tensor's aged v set to that tensor's mean (same scale, no pattern)
Ages K in {1, 2, 3, 5}; lr 1e-3; 5 seeds. Metric: training accuracy after 100 and 500 steps.

Writes results/exp12_results.json.
"""
import argparse, copy, json, os, time
import numpy as np
import torch

from exp9_plasticity_benchmark import MLP, Opt, DATA
from exp10_state_transplant import train_stream, run_cell

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def variants(S_K, fresh, g):
    out = {"fresh": fresh, "full": S_K}
    out["m_only"] = dict(m=S_K["m"], v=fresh["v"], t1=S_K["t1"], t2=0)
    out["v_only"] = dict(m=fresh["m"], v=S_K["v"], t1=0, t2=S_K["t2"])
    out["v_shuffled"] = dict(m=fresh["m"], v=[x.flatten()[torch.randperm(x.numel(), generator=g)].view_as(x) for x in S_K["v"]],
                             t1=0, t2=S_K["t2"])
    out["v_mean"] = dict(m=fresh["m"], v=[torch.full_like(x, x.mean().item()) for x in S_K["v"]], t1=0, t2=S_K["t2"])
    # v_floored: aged v with entries below 0.1 x tensor mean raised to it (the exp11 floor). Keeps the pattern of
    # active weights, removes only the near-silent entries whose gain lr/(sqrt(v)+eps) is huge.
    out["v_floored"] = dict(m=fresh["m"], v=[torch.maximum(x, 0.1 * x.mean()) for x in S_K["v"]], t1=0, t2=S_K["t2"])
    # dose-response in dispersion: v_alpha = mean * (v / mean)^alpha, alpha = 0 is v_mean, alpha = 1 is v_only.
    # Same per-tensor mean scale throughout; only the spread of per-weight gains changes.
    for al in DOSES:
        vv = []
        for x in S_K["v"]:
            mu = x.mean().clamp(min=1e-30)
            y = mu * (x / mu).clamp(min=0).pow(al)
            vv.append(y * (mu / y.mean().clamp(min=1e-30)))     # renormalize so the mean stays mu
        out[f"v_alpha{al}"] = dict(m=fresh["m"], v=vv, t1=0, t2=S_K["t2"])
    return out


DOSES = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ages", default="1,2,3,5")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--doses", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global DOSES
    DOSES = [float(x) for x in a.doses.split(",")] if a.doses else []
    ages = [int(x) for x in a.ages.split(",")]
    N, batch, T = 2000, 128, 500
    z = np.load(DATA); X = torch.from_numpy(z["X"])
    out = {"ages": ages, "lr": a.lr, "cells": {}}
    t0 = time.time()
    for seed in range(a.seeds):
        rng = np.random.default_rng(5000 + seed); torch.manual_seed(seed)
        g = torch.Generator().manual_seed(77 + seed)
        Xtr = X[rng.permutation(60000)[:N]]
        model = MLP(); opt = Opt(model.parameters(), "adam", a.lr, 0.9)
        W0 = MLP().state_dict()
        fresh = dict(m=[torch.zeros_like(p) for p in opt.p], v=[torch.zeros_like(p) for p in opt.p], t1=0, t2=0)
        done = 0
        for K in ages:
            train_stream(model, opt, Xtr, rng, K - done, T, batch, N); done = K
            S_K = dict(m=[x.clone() for x in opt.m], v=[x.clone() for x in opt.v], t1=opt.t1, t2=opt.t2)
            ytask = torch.from_numpy(np.random.default_rng(9000 + seed * 100 + K).integers(0, 10, N)).long()
            order = [torch.from_numpy(x) for x in np.random.default_rng(7000 + seed * 100 + K).integers(0, N, (T, batch))]
            acc_ref, rms_ref = run_cell(W0, fresh, Xtr, ytask, order, T, batch, a.lr, 0.9)
            line = []
            vs = variants(S_K, fresh, g)
            if DOSES:
                vs = {k: v for k, v in vs.items() if k in ("fresh", "v_only", "v_mean", "v_floored") or k.startswith("v_alpha")}
            for name, S in vs.items():
                accs = acc_ref if name == "fresh" else run_cell(W0, S, Xtr, ytask, order, T, batch, a.lr, 0.9, target_rms=rms_ref)[0]
                out["cells"].setdefault(f"K{K}|{name}", []).append(dict(seed=seed, acc=accs))
                line.append(f"{name}={accs[T]:.3f}")
            tiny = float(np.mean([(x < 1e-3 * x.mean()).float().mean().item() for x in S_K["v"][:4:2]]))
            out["cells"].setdefault(f"K{K}|frac_v_near_zero", []).append(tiny)
            print(f"seed {seed} K={K}: " + " ".join(line) + f"  near-zero v frac={tiny:.3f}  {time.time()-t0:.0f}s", flush=True)
            json.dump(out, open(os.path.join(RES, f"exp12_results{a.tag}.json"), "w"))
    print("done")


if __name__ == "__main__":
    main()
