"""Experiment 17: the swap test (exp10) evaluated on a distribution of new tasks instead of one.

TF question (Dec 7): is the after-swap measurement one task or several? Here each aged network (K tasks) and each
pairing of old/new weights with old/new optimizer memory learns --n_eval different new random-label tasks (each with
its own labels and minibatch order), with step sizes matched to the fresh/fresh pair. Reports the distribution of
accuracy over tasks and seeds. Writes results/exp17_swap_many_tasks.json.
"""
import argparse, copy, json, os, time
import numpy as np, torch
from exp9_plasticity_benchmark import MLP, Opt, DATA
from exp10_state_transplant import train_stream, run_cell

torch.set_num_threads(1)
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ages", default="1,2,3,5,8"); ap.add_argument("--seeds", default="0")
    ap.add_argument("--n_eval", type=int, default=10); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ages = [int(x) for x in a.ages.split(",")]; N, batch, T = 2000, 128, 500
    z = np.load(DATA); X = torch.from_numpy(z["X"]); out = {"ages": ages, "n_eval": a.n_eval, "cells": {}}; t0 = time.time()
    for seed in [int(x) for x in a.seeds.split(",")]:
        rng = np.random.default_rng(5000 + seed); torch.manual_seed(seed)
        Xtr = X[rng.permutation(60000)[:N]]
        model = MLP(); opt = Opt(model.parameters(), "adam", a.lr, 0.9)
        W0 = MLP().state_dict(); S0 = dict(m=[torch.zeros_like(p) for p in opt.p], v=[torch.zeros_like(p) for p in opt.p], t1=0, t2=0)
        done = 0
        for K in ages:
            train_stream(model, opt, Xtr, rng, K - done, T, batch, N); done = K
            WK = copy.deepcopy(model.state_dict()); SK = dict(m=[x.clone() for x in opt.m], v=[x.clone() for x in opt.v], t1=opt.t1, t2=opt.t2)
            for e in range(a.n_eval):
                g = np.random.default_rng(100000 + seed * 1000 + K * 50 + e)
                y = torch.from_numpy(g.integers(0, 10, N)).long()
                order = [torch.from_numpy(x) for x in g.integers(0, N, (T, batch))]
                acc_ref, rms_ref = run_cell(W0, S0, Xtr, y, order, T, batch, a.lr, 0.9)
                out["cells"].setdefault(f"K{K}|W_0,S_0", []).append(acc_ref[T])
                for name, (W, S) in {"W_K,S_K": (WK, SK), "W_K,S_0": (WK, S0), "W_0,S_K": (W0, SK)}.items():
                    acc = run_cell(W, S, Xtr, y, order, T, batch, a.lr, 0.9, target_rms=rms_ref)[0][T]
                    out["cells"].setdefault(f"K{K}|{name}", []).append(acc)
            print(f"seed {seed} K={K}: " + " ".join(f"{n}={np.mean(out['cells'][f'K{K}|{n}'][-a.n_eval:]):.3f}" for n in ("W_0,S_0", "W_0,S_K", "W_K,S_0", "W_K,S_K")) + f" {time.time()-t0:.0f}s", flush=True)
            json.dump(out, open(os.path.join(RES, f"exp17_swap_many_tasks{a.tag}.json"), "w"))
    print("done")


if __name__ == "__main__":
    main()
