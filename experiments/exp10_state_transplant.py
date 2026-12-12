"""Experiment 10: where does loss of plasticity live, in the weights or in the optimizer state?

Design (the dispositive test the proposal promised). Train an MLP with Adam on the random-label MNIST stream of
exp9 for K tasks, saving the weights W_K and the Adam state S_K = (m, v, step counters). Pair them with a fresh
network W_0 (new initialization, same architecture) and a fresh optimizer state S_0 (zeros). Each of the four
combinations then learns one new random-label task:

    (W_K, S_K)  aged network, aged optimizer state   (the usual continual learner)
    (W_K, S_0)  aged network, fresh optimizer state  (an optimizer reset)
    (W_0, S_K)  fresh network, aged optimizer state  (transplant the history onto new weights)
    (W_0, S_0)  fresh network, fresh optimizer state (training from scratch)

If plasticity loss lives in the weights, the W_K rows learn worse regardless of state. If it lives in the
optimizer state, the S_K columns learn worse regardless of weights. Aged state on fresh weights is the novel
cell: history without the network that produced it.

Two step-size regimes for every cell: "natural" (Adam as is) and "matched" (each update vector is rescaled to
the update RMS that (W_0, S_0) takes at the same step, so all four cells take equal-size steps and differ only in
update direction). The matched regime separates "aged state changes step size" from "aged state points the
wrong way".

Metric: training accuracy on the 2000 images at steps 25, 100 and 500 of the new task; dormant-unit fraction
and weight norm at the start. Ages K in {0, 10, 30, 60}; 5 seeds. lr 1e-3, beta1 0.9, beta2 0.999.

Writes results/exp10_results.json and results/fig12_state_transplant.png.
"""
import argparse, copy, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

from exp9_plasticity_benchmark import MLP, Opt, diagnostics, DATA

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def train_stream(model, opt, Xtr, rng, n_tasks, T, batch, N):
    for _ in range(n_tasks):
        y = torch.from_numpy(rng.integers(0, 10, N)).long()
        for _ in range(T):
            bi = torch.from_numpy(rng.integers(0, N, batch))
            loss = F.cross_entropy(model(Xtr[bi]), y[bi])
            for p in opt.p:
                p.grad = None
            loss.backward(); opt.step()


def run_cell(W, S, Xtr, ytask, order, T, batch, lr, b1, target_rms=None):
    """Learn one new task from weights W and optimizer state S. Returns accuracy trace and update RMS trace."""
    model = MLP(); model.load_state_dict(W)
    opt = Opt(model.parameters(), "adam", lr, b1)
    opt.m = [x.clone() for x in S["m"]]; opt.v = [x.clone() for x in S["v"]]
    opt.t1, opt.t2 = S["t1"], S["t2"]
    accs, rms = {}, []
    for s in range(T):
        bi = order[s]
        loss = F.cross_entropy(model(Xtr[bi]), ytask[bi])
        for p in opt.p:
            p.grad = None
        loss.backward()
        if target_rms is None:
            rms.append(opt.step())
        else:
            # take the Adam step, then rescale the realized update to the target RMS for this step
            before = [p.detach().clone() for p in opt.p]
            r = opt.step()
            scale = target_rms[s] / max(r, 1e-12)
            with torch.no_grad():
                for p, b in zip(opt.p, before):
                    p.copy_(b + (p - b) * scale)
            rms.append(target_rms[s])
        if s + 1 in (25, 100, 500) or s + 1 == T:
            with torch.no_grad():
                accs[s + 1] = (model(Xtr).argmax(1) == ytask).float().mean().item()
    return accs, rms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ages", default="0,10,30,60")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--b1", type=float, default=0.9)
    ap.add_argument("--T", type=int, default=500)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ages = [int(x) for x in a.ages.split(",")]
    N, batch = 2000, 128
    z = np.load(DATA); X = torch.from_numpy(z["X"])
    out = {"ages": ages, "lr": a.lr, "b1": a.b1, "cells": {}}
    t0 = time.time()
    for seed in range(a.seeds):
        rng = np.random.default_rng(5000 + seed); torch.manual_seed(seed)
        Xtr = X[rng.permutation(60000)[:N]]
        xprobe = X[rng.permutation(60000)[:512]]
        model = MLP(); opt = Opt(model.parameters(), "adam", a.lr, a.b1)
        fresh_W = MLP().state_dict()  # a separate fresh initialization
        fresh_S = dict(m=[torch.zeros_like(p) for p in opt.p], v=[torch.zeros_like(p) for p in opt.p], t1=0, t2=0)
        done = 0
        for K in ages:
            train_stream(model, opt, Xtr, rng, K - done, a.T, batch, N); done = K
            W_K = copy.deepcopy(model.state_dict())
            S_K = dict(m=[x.clone() for x in opt.m], v=[x.clone() for x in opt.v], t1=opt.t1, t2=opt.t2)
            d_K, _, w_K = diagnostics(model, xprobe)
            ytask = torch.from_numpy(np.random.default_rng(9000 + seed * 100 + K).integers(0, 10, N)).long()
            order = [torch.from_numpy(x) for x in np.random.default_rng(7000 + seed * 100 + K).integers(0, N, (a.T, batch))]
            # reference step sizes: fresh weights + fresh state
            acc_ref, rms_ref = run_cell(fresh_W, fresh_S, Xtr, ytask, order, a.T, batch, a.lr, a.b1)
            cells = {"W_K,S_K": (W_K, S_K), "W_K,S_0": (W_K, fresh_S), "W_0,S_K": (fresh_W, S_K), "W_0,S_0": (fresh_W, fresh_S)}
            for name, (W, S) in cells.items():
                for regime in ("natural", "matched"):
                    if name == "W_0,S_0" and regime == "natural":
                        accs, rms = acc_ref, rms_ref
                    else:
                        accs, rms = run_cell(W, S, Xtr, ytask, order, a.T, batch, a.lr, a.b1,
                                             target_rms=rms_ref if regime == "matched" else None)
                    key = f"K{K}|{name}|{regime}"
                    out["cells"].setdefault(key, []).append(dict(seed=seed, acc=accs, rms_mean=float(np.mean(rms)),
                                                                  dormant_aged=d_K, wnorm_aged=w_K))
            print(f"seed {seed} K={K}: " + "  ".join(
                f"{n}={out['cells'][f'K{K}|{n}|natural'][-1]['acc'][a.T]:.3f}/{out['cells'][f'K{K}|{n}|matched'][-1]['acc'][a.T]:.3f}"
                for n in cells) + f"  dormant={d_K:.2f} {time.time()-t0:.0f}s", flush=True)
    json.dump(out, open(os.path.join(RES, f"exp10_results{a.tag}.json"), "w"))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
