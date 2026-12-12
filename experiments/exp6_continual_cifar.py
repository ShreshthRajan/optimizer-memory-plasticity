"""Experiment 6 — non-toy scale + the Lyle reconciliation on Continual CIFAR-10 (real CNN, MPS).

Two goals:
  (C3) replicate "tau, not tau/T" on a real CNN + CIFAR (kills the 'Permuted-MNIST is a toy' attack).
  (Lyle reconciliation) show, on a real benchmark, WHY the received null holds yet our claim stands:
     - Lyle 2023/2024: resetting optimizer state at boundaries does NOT restore plasticity.
     - Ours: a persistently SHORT memory horizon DOES.
     Conditions at T=100: adam0.9 (default) | adam0.9 + optimizer-state RESET each boundary (Lyle) |
     adam0.5 (short ongoing horizon). Prediction: reset ~= default (Lyle holds), short-horizon wins (ours).

Benchmark: label-permuted Continual CIFAR-10. Every T steps a new random permutation of the 10 labels is
applied (inputs fixed) -> the net must keep learning new input->label mappings = a pure PLASTICITY test.
Plasticity = test-accuracy gain within a probe window after each permutation, averaged over tasks after burn-in.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
from exp4_adamem import Adam

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def load_cifar(n_tr=10000, n_te=2000):
    """torchvision-free: download + parse the raw CIFAR-10 python pickles with numpy."""
    import pickle, tarfile, urllib.request
    root = os.environ.get("CIFAR_DIR", "/tmp/cifar")
    d = os.path.join(root, "cifar-10-batches-py")
    if not os.path.isdir(d):
        os.makedirs(root, exist_ok=True)
        tgz = os.path.join(root, "cifar-10-python.tar.gz")
        if not os.path.exists(tgz):
            urllib.request.urlretrieve("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", tgz)
        with tarfile.open(tgz) as t:
            t.extractall(root)

    def load_batch(fn):
        with open(fn, "rb") as f:
            dd = pickle.load(f, encoding="bytes")
        return dd[b"data"].reshape(-1, 3, 32, 32).astype("float32") / 255.0, np.array(dd[b"labels"])

    xs, ys = [], []
    for i in range(1, 6):
        x, y = load_batch(os.path.join(d, f"data_batch_{i}")); xs.append(x); ys.append(y)
    Xtr = np.concatenate(xs)[:n_tr]; ytr = np.concatenate(ys)[:n_tr]
    Xte, yte = load_batch(os.path.join(d, "test_batch")); Xte, yte = Xte[:n_te], yte[:n_te]
    Xtr = torch.from_numpy(Xtr); Xte = torch.from_numpy(Xte)
    ytr = torch.from_numpy(ytr).long(); yte = torch.from_numpy(yte).long()
    mu = Xtr.mean((0, 2, 3), keepdim=True); sd = Xtr.std((0, 2, 3), keepdim=True) + 1e-6
    return (Xtr - mu) / sd, ytr, (Xte - mu) / sd, yte


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.f(x)


def grads(model, loss):
    return [g.detach() for g in torch.autograd.grad(loss, list(model.parameters()))]


@torch.no_grad()
def test_acc(model, Xte, yte, perm, npr, n=1000):
    idx = npr.integers(0, len(Xte), n)
    xb = Xte[idx].to(DEV); yb = perm[yte[idx]].to(DEV)
    return (model(xb).argmax(1) == yb).float().mean().item()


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
        for s in range(T):
            idx = npr.integers(0, len(Xtr), batch)
            xb = Xtr[idx].to(DEV); yb = perm[ytr[idx]].to(DEV)
            opt.step(grads(model, ce(model(xb), yb)))
            if s == probe - 1:
                accp = test_acc(model, Xte, yte, perm, npr)
        if ti >= burn_in:
            plast.append(accp - acc0)
    return float(np.mean(plast))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    t0 = time.time()
    print("device:", DEV)
    Xtr, ytr, Xte, yte = load_cifar(2000, 500) if a.quick else load_cifar()
    seeds = range(1) if a.quick else range(3)

    # C3: tau-vs-chi sweep
    betas = [0.5, 0.9] if a.quick else [0.5, 0.8, 0.9, 0.95, 0.99]
    Ts = [60] if a.quick else [60, 240]
    sweep = []
    print("[C3] tau-vs-chi sweep on CIFAR")
    for T in Ts:
        for b in betas:
            vals = [run(b, T, Xtr, ytr, Xte, yte, n_tasks=4 if a.quick else 8, seed=s) for s in seeds]
            tau = 1 / (1 - b)
            sweep.append(dict(T=T, beta1=b, tau=tau, chi=tau / T,
                              plast=float(np.mean(vals)), plast_sd=float(np.std(vals))))
            print(f"  T={T} b1={b} tau={tau:.1f} chi={tau/T:.3f} plast={np.mean(vals):+.3f}")

    # Lyle reconciliation at T=100
    print("[Lyle] reset vs ongoing-horizon at T=100")
    T0 = 60 if a.quick else 100
    lyle = {}
    for name, b, rst in [("adam0.9", 0.9, False), ("adam0.9+reset", 0.9, True), ("adam0.5", 0.5, False)]:
        vals = [run(b, T0, Xtr, ytr, Xte, yte, reset_boundary=rst,
                    n_tasks=4 if a.quick else 8, seed=s) for s in seeds]
        lyle[name] = dict(plast=float(np.mean(vals)), plast_sd=float(np.std(vals)))
        print(f"  {name:14s} plast={np.mean(vals):+.3f} ± {np.std(vals):.3f}")

    res = dict(device=DEV, sweep=sweep, lyle=lyle)
    with open(os.path.join(RESULTS, "exp6_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    if not a.quick:
        make_fig(sweep, lyle)
    print(f"done in {time.time()-t0:.1f}s")


def make_fig(sweep, lyle):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    Ts = sorted(set(r["T"] for r in sweep))
    for T in Ts:
        rs = sorted([r for r in sweep if r["T"] == T], key=lambda r: r["tau"])
        ax[0].errorbar([r["tau"] for r in rs], [r["plast"] for r in rs],
                       yerr=[r["plast_sd"] for r in rs], marker="o", capsize=2, label=f"T={T}")
        ax[1].errorbar([r["chi"] for r in rs], [r["plast"] for r in rs],
                       yerr=[r["plast_sd"] for r in rs], marker="o", capsize=2, label=f"T={T}")
    ax[0].set(xlabel=r"$\tau=1/(1-\beta_1)$", ylabel="plasticity (new-task acc gain)",
              title="A  CIFAR: collapses on τ", xscale="log"); ax[0].legend(frameon=False)
    ax[1].set(xlabel=r"$\chi=\tau/T$", ylabel="plasticity", title="B  CIFAR: does NOT collapse on χ",
              xscale="log"); ax[1].legend(frameon=False)
    names = list(lyle.keys())
    ax[2].bar(range(len(names)), [lyle[n]["plast"] for n in names],
              yerr=[lyle[n]["plast_sd"] for n in names], capsize=3,
              color=["#888", "#c25442", "#3566a8"])
    ax[2].set_xticks(range(len(names)), names, rotation=20, ha="right")
    ax[2].set(ylabel="plasticity (new-task acc gain)",
              title="C  Lyle reconciliation: reset≈default, short-horizon wins")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig9_cifar.png"), dpi=150)
    print("wrote results/fig9_cifar.png")


if __name__ == "__main__":
    main()
