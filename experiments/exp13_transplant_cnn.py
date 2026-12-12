"""Experiment 13: the weights x optimizer-state transplant (exp10) on a convolutional network.

Same design as exp10 with a CNN in place of the MLP, to check the two-stage result is not specific to MLPs:
random-label MNIST (2000 fixed images, fresh random labels per task), Adam lr 1e-3, beta1 0.9, beta2 0.999.
After K tasks, the four pairings of aged/fresh weights and aged/fresh optimizer state each learn one new task
for 500 steps with the same minibatch order, with natural steps and with steps matched to the fresh/fresh
reference. Also: aged v replaced by its tensor mean, and aged v with near-zero entries floored (exp12 variants).
CNN: conv 1->16 (3x3) ReLU maxpool, conv 16->32 (3x3) ReLU maxpool, linear 1568->64 ReLU, linear 64->10.
Ages K in {1, 3, 10, 30}; 3 seeds. Writes results/exp13_results.json.
"""
import argparse, copy, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp9_plasticity_benchmark import Opt, DATA

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1); self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.f1 = nn.Linear(32 * 7 * 7, 64); self.f2 = nn.Linear(64, 10)

    def forward(self, x, feats=False):
        x = x.view(-1, 1, 28, 28)
        a1 = F.relu(self.c1(x)); x = F.max_pool2d(a1, 2)
        a2 = F.relu(self.c2(x)); x = F.max_pool2d(a2, 2)
        a3 = F.relu(self.f1(x.flatten(1)))
        out = self.f2(a3)
        return (out, a1, a2, a3) if feats else out


@torch.no_grad()
def dormant(model, xprobe):
    _, a1, a2, a3 = model(xprobe, feats=True)
    d = [(a1.sum((0, 2, 3)) == 0), (a2.sum((0, 2, 3)) == 0), (a3.sum(0) == 0)]
    return float(sum(x.sum() for x in d) / sum(x.numel() for x in d))


def train_stream(model, opt, Xtr, rng, n_tasks, T, batch, N):
    for _ in range(n_tasks):
        y = torch.from_numpy(rng.integers(0, 10, N)).long()
        for _ in range(T):
            bi = torch.from_numpy(rng.integers(0, N, batch))
            loss = F.cross_entropy(model(Xtr[bi]), y[bi])
            for p in opt.p:
                p.grad = None
            loss.backward(); opt.step()


def run_cell(W, S, Xtr, ytask, order, T, lr, target_rms=None):
    model = CNN(); model.load_state_dict(W)
    opt = Opt(model.parameters(), "adam", lr, 0.9)
    opt.m = [x.clone() for x in S["m"]]; opt.v = [x.clone() for x in S["v"]]; opt.t1, opt.t2 = S["t1"], S["t2"]
    rms = []
    for s in range(T):
        bi = order[s]
        loss = F.cross_entropy(model(Xtr[bi]), ytask[bi])
        for p in opt.p:
            p.grad = None
        loss.backward()
        if target_rms is None:
            rms.append(opt.step())
        else:
            before = [p.detach().clone() for p in opt.p]
            r = opt.step(); sc = target_rms[s] / max(r, 1e-12)
            with torch.no_grad():
                for p, b in zip(opt.p, before):
                    p.copy_(b + (p - b) * sc)
            rms.append(target_rms[s])
    with torch.no_grad():
        acc = (model(Xtr).argmax(1) == ytask).float().mean().item()
    return acc, rms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ages", default="1,3,10,30")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed0", type=int, default=0)
    a = ap.parse_args()
    ages = [int(x) for x in a.ages.split(",")]
    N, batch, T = 2000, 128, 500
    z = np.load(DATA); X = torch.from_numpy(z["X"])
    out = {"ages": ages, "lr": a.lr, "cells": {}}
    t0 = time.time()
    for seed in range(a.seed0, a.seed0 + a.seeds):
        rng = np.random.default_rng(5000 + seed); torch.manual_seed(seed)
        Xtr = X[rng.permutation(60000)[:N]]; xprobe = X[rng.permutation(60000)[:512]]
        model = CNN(); opt = Opt(model.parameters(), "adam", a.lr, 0.9)
        W0 = CNN().state_dict()
        S0 = dict(m=[torch.zeros_like(p) for p in opt.p], v=[torch.zeros_like(p) for p in opt.p], t1=0, t2=0)
        done = 0
        for K in ages:
            train_stream(model, opt, Xtr, rng, K - done, T, batch, N); done = K
            WK = copy.deepcopy(model.state_dict())
            SK = dict(m=[x.clone() for x in opt.m], v=[x.clone() for x in opt.v], t1=opt.t1, t2=opt.t2)
            dK = dormant(model, xprobe)
            ytask = torch.from_numpy(np.random.default_rng(9000 + seed * 100 + K).integers(0, 10, N)).long()
            order = [torch.from_numpy(x) for x in np.random.default_rng(7000 + seed * 100 + K).integers(0, N, (T, batch))]
            ref_acc, ref_rms = run_cell(W0, S0, Xtr, ytask, order, T, a.lr)
            SKvmean = dict(m=S0["m"], v=[torch.full_like(x, x.mean().item()) for x in SK["v"]], t1=0, t2=SK["t2"])
            SKvfloor = dict(m=S0["m"], v=[torch.maximum(x, 0.1 * x.mean()) for x in SK["v"]], t1=0, t2=SK["t2"])
            SKvonly = dict(m=S0["m"], v=SK["v"], t1=0, t2=SK["t2"])
            cells = {"W_K,S_K": (WK, SK), "W_K,S_0": (WK, S0), "W_0,S_K": (W0, SK), "W_0,v_K": (W0, SKvonly),
                     "W_0,v_mean": (W0, SKvmean), "W_0,v_floor": (W0, SKvfloor)}
            line = [f"W_0,S_0={ref_acc:.3f}"]
            out["cells"].setdefault(f"K{K}|W_0,S_0|matched", []).append(ref_acc)
            for name, (W, S) in cells.items():
                for regime in ("natural", "matched"):
                    if name.startswith("W_0,v") and regime == "natural":
                        continue
                    acc, _ = run_cell(W, S, Xtr, ytask, order, T, a.lr, target_rms=ref_rms if regime == "matched" else None)
                    out["cells"].setdefault(f"K{K}|{name}|{regime}", []).append(acc)
                    line.append(f"{name}|{regime[0]}={acc:.3f}")
            out["cells"].setdefault(f"K{K}|dormant", []).append(dK)
            print(f"seed {seed} K={K} dormant={dK:.2f}: " + " ".join(line) + f" {time.time()-t0:.0f}s", flush=True)
            json.dump(out, open(os.path.join(RES, f"exp13_results_s{a.seed0}.json"), "w"))
    print("done")


if __name__ == "__main__":
    main()
