"""Experiment 7 — the Lyle reconciliation on a CONVNET (label-permuted Continual-MNIST, MPS).

Runs instantly off the cached MNIST (no slow CIFAR download; exp6 does the same on CIFAR on the cluster).
A small CNN (not an MLP) addresses the "MLP-only" reviewer critique. Label-permuted stream (images fixed,
10-label permutation every T steps) keeps conv structure meaningful and makes this a pure PLASTICITY test.

Delivers:
  (Lyle reconciliation) adam0.9 | adam0.9 + optimizer-state RESET each boundary (Lyle's intervention) | adam0.5
    Prediction (reconciling Lyle 2023/2024 with our claim): RESET ~= default (reset does not restore plasticity),
    but a persistently SHORT ongoing horizon (adam0.5) DOES.
  (C3 check) mini tau-vs-chi sweep on the convnet.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
from exp4_adamem import Adam

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def load_mnist_images():
    z = np.load("/tmp/mnist_cache.npz")  # written by exp3 (fetch_openml mnist_784)
    Xtr = torch.from_numpy(z["Xtr"]).float().reshape(-1, 1, 28, 28)
    Xte = torch.from_numpy(z["Xte"]).float().reshape(-1, 1, 28, 28)
    return Xtr, torch.from_numpy(z["ytr"]).long(), Xte, torch.from_numpy(z["yte"]).long()


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(), nn.Linear(64, 10))

    def forward(self, x):
        return self.f(x)


def grads(model, loss):
    return [g.detach() for g in torch.autograd.grad(loss, list(model.parameters()))]


@torch.no_grad()
def test_acc(model, Xte, yte, perm, npr, n=1000):
    idx = npr.integers(0, len(Xte), n)
    return (model(Xte[idx].to(DEV)).argmax(1) == perm[yte[idx]].to(DEV)).float().mean().item()


def run(beta1, T, Xtr, ytr, Xte, yte, *, reset_boundary=False, n_tasks=8, batch=128,
        probe=8, burn_in=1, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    npr = np.random.default_rng(100 + seed)
    model = CNN().to(DEV)
    opt = Adam(model.parameters(), lr=lr, beta1=beta1)
    ce = nn.CrossEntropyLoss()
    plast = []
    for ti in range(n_tasks):
        perm = torch.from_numpy(npr.permutation(10))
        if ti > 0 and reset_boundary:
            opt.reset_m()
        acc0 = test_acc(model, Xte, yte, perm, npr)
        accp = acc0
        for s in range(T):
            idx = npr.integers(0, len(Xtr), batch)
            opt.step(grads(model, ce(model(Xtr[idx].to(DEV)), perm[ytr[idx]].to(DEV))))
            if s == probe - 1:
                accp = test_acc(model, Xte, yte, perm, npr)
        if ti >= burn_in:
            plast.append(accp - acc0)
    return float(np.mean(plast))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    t0 = time.time(); print("device:", DEV)
    Xtr, ytr, Xte, yte = load_mnist_images()
    seeds = range(1) if a.quick else range(3)
    nt = 3 if a.quick else 8

    print("[Lyle] reset vs ongoing-horizon (convnet), T=100")
    T0 = 60 if a.quick else 100
    lyle = {}
    for name, b, rst in [("adam0.9", 0.9, False), ("adam0.9+reset", 0.9, True), ("adam0.5", 0.5, False)]:
        vals = [run(b, T0, Xtr, ytr, Xte, yte, reset_boundary=rst, n_tasks=nt, seed=s) for s in seeds]
        lyle[name] = dict(plast=float(np.mean(vals)), plast_sd=float(np.std(vals)))
        print(f"  {name:14s} plast={np.mean(vals):+.3f} ± {np.std(vals):.3f}")

    print("[C3] mini tau-vs-chi sweep (convnet)")
    betas = [0.5, 0.9] if a.quick else [0.5, 0.8, 0.9, 0.95, 0.99]
    Ts = [60] if a.quick else [60, 240]
    sweep = []
    for T in Ts:
        for b in betas:
            vals = [run(b, T, Xtr, ytr, Xte, yte, n_tasks=nt, seed=s) for s in seeds]
            tau = 1 / (1 - b)
            sweep.append(dict(T=T, beta1=b, tau=tau, chi=tau / T,
                              plast=float(np.mean(vals)), plast_sd=float(np.std(vals))))
            print(f"  T={T} b1={b} tau={tau:.1f} chi={tau/T:.3f} plast={np.mean(vals):+.3f}")

    res = dict(device=DEV, dataset="label-permuted Continual-MNIST (convnet)", lyle=lyle, sweep=sweep)
    with open(os.path.join(RESULTS, "exp7_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    if not a.quick:
        make_fig(lyle, sweep)
    print(f"done in {time.time()-t0:.1f}s")


def make_fig(lyle, sweep):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    names = list(lyle.keys())
    ax[0].bar(range(len(names)), [lyle[n]["plast"] for n in names],
              yerr=[lyle[n]["plast_sd"] for n in names], capsize=3, color=["#888", "#c25442", "#3566a8"])
    ax[0].set_xticks(range(len(names)), names, rotation=20, ha="right")
    ax[0].set(ylabel="plasticity (new-task acc gain)",
              title="A  Lyle reconciliation (CNN): reset≈default, short-horizon wins")
    Ts = sorted(set(r["T"] for r in sweep))
    for T in Ts:
        rs = sorted([r for r in sweep if r["T"] == T], key=lambda r: r["tau"])
        ax[1].errorbar([r["tau"] for r in rs], [r["plast"] for r in rs], yerr=[r["plast_sd"] for r in rs],
                       marker="o", capsize=2, label=f"T={T}")
        ax[2].errorbar([r["chi"] for r in rs], [r["plast"] for r in rs], yerr=[r["plast_sd"] for r in rs],
                       marker="o", capsize=2, label=f"T={T}")
    ax[1].set(xlabel=r"$\tau=1/(1-\beta_1)$", ylabel="plasticity",
              title="B  CNN: plasticity ↓ with τ at every T", xscale="log"); ax[1].legend(frameon=False)
    ax[2].set(xlabel=r"$\chi=\tau/T$", ylabel="plasticity",
              title="C  neither τ nor χ collapses it (two-parameter)", xscale="log"); ax[2].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig9_lyle_cnn.png"), dpi=150)
    print("wrote results/fig9_lyle_cnn.png")


if __name__ == "__main__":
    main()
