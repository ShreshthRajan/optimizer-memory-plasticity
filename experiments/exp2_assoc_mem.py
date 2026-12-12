"""Experiment 2 — Associative memory as a tractable continual-learning testbed.

We use the linear associative-memory model (Cabannes/Dohmatob/Bietti 2023,
arXiv:2310.02984; Kim/Nichani/Wu/Bietti/Lee 2026, arXiv:2603.26554) as a solvable
substrate for plasticity. Associations arrive sequentially (a nonstationary task
stream); "can the model still store NEW associations after extended training" IS
plasticity, in a model with known capacity scaling.

Model:  score(key i, class j) = u_j^T W e_i ,  W in R^{d x d} learned,
        e_i (keys) and u_j (classes) fixed random unit vectors,
        each key has a fixed true class, key frequencies are Zipf (alpha~1).

Stream: keys split into blocks; one new block becomes active every T steps.
        Train by sampling (key,class) from the active distribution, CE loss, 1 step.

Metrics:
  plasticity = recall accuracy on the most-recently-introduced block, measured a
               FIXED `probe` steps after it arrives (so larger T is not rewarded
               with more steps), averaged over blocks after a burn-in.
  retention  = accuracy on the FIRST block at the end of the stream.

Questions:
  Q1  chi = tau/T law for Adam first-moment memory tau=1/(1-beta1).
  Q2  optimizer GEOMETRY: Adam vs SGD vs Muon, update-RMS matched.

Optimizers are hand-rolled on the single matrix W. The RMS-matched mode replaces
each raw update by step_size * update/||update||_RMS, so a plasticity difference
between optimizers/betas is a difference of DIRECTION, not step size.
"""
import argparse, json, math, os, time
import numpy as np
import torch

torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)


def rms(t):
    return (t.pow(2).mean().sqrt()).item()


def newton_schulz5(G, steps=5, eps=1e-7):
    """Quintic Newton-Schulz orthogonalization of a 2D matrix (Muon)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


class AssocWorld:
    def __init__(self, N=200, M=50, d=64, alpha=1.0, n_blocks=10, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.N, self.M, self.d, self.n_blocks = N, M, d, n_blocks
        self.E = torch.nn.functional.normalize(torch.randn(N, d, generator=g), dim=1)  # keys
        self.U = torch.nn.functional.normalize(torch.randn(M, d, generator=g), dim=1)  # classes
        self.label = torch.randint(0, M, (N,), generator=g)                            # true class
        freq = torch.arange(1, N + 1, dtype=torch.float) ** (-alpha)
        self.freq = freq / freq.sum()
        self.block = torch.arange(N) % n_blocks            # round-robin so each block spans the Zipf range
        self.gen = torch.Generator().manual_seed(1234 + seed)

    def sample(self, active_blocks, n):
        mask = torch.isin(self.block, torch.tensor(active_blocks))
        idx_pool = torch.nonzero(mask, as_tuple=True)[0]
        w = self.freq[idx_pool]
        w = w / w.sum()
        choice = torch.multinomial(w, n, replacement=True, generator=self.gen)
        keys = idx_pool[choice]
        return keys

    def logits(self, W, keys):
        return (self.E[keys] @ W.T) @ self.U.T          # (n, M)

    def recall(self, W, block_id):
        idx = torch.nonzero(self.block == block_id, as_tuple=True)[0]
        pred = self.logits(W, idx).argmax(1)
        return (pred == self.label[idx]).float().mean().item()


def ce_grad(world, W, keys):
    W = W.detach().requires_grad_(True)
    logits = world.logits(W, keys)
    loss = torch.nn.functional.cross_entropy(logits, world.label[keys])
    (g,) = torch.autograd.grad(loss, W)
    return g.detach(), loss.item()


def make_optimizer(kind, d, beta1=0.9, beta2=0.999, mu=0.9, eps=1e-8):
    state = {}
    if kind in ("adam",):
        state = dict(m=torch.zeros(d, d), v=torch.zeros(d, d), t=0)
    elif kind in ("sgd", "muon"):
        state = dict(B=torch.zeros(d, d))

    def update(g):
        """return a raw update DIRECTION/vector (pre step-size)."""
        if kind == "adam":
            state["t"] += 1
            state["m"].mul_(beta1).add_(g, alpha=1 - beta1)
            state["v"].mul_(beta2).addcmul_(g, g, value=1 - beta2)
            mhat = state["m"] / (1 - beta1 ** state["t"])
            vhat = state["v"] / (1 - beta2 ** state["t"])
            return mhat / (vhat.sqrt() + eps)
        if kind == "sgd":
            state["B"].mul_(mu).add_(g)
            return state["B"].clone()
        if kind == "muon":
            state["B"].mul_(mu).add_(g)
            return newton_schulz5(state["B"])
    return update, state


def run_stream(kind, *, T, step_size=0.2, rms_match=True, beta1=0.9, N=200, M=50,
               d=64, alpha=1.0, n_blocks=10, batch=32, probe=15, burn_in=2, seed=0):
    world = AssocWorld(N, M, d, alpha, n_blocks, seed)
    W = torch.zeros(d, d)
    upd, _ = make_optimizer(kind, d, beta1=beta1)
    plasticity, measure_at = [], {}
    for b in range(n_blocks):
        measure_at[b * T + probe] = b                      # when to score block b
    total_steps = n_blocks * T
    active = []
    for step in range(total_steps):
        if step % T == 0:
            active.append(step // T)                        # a new block arrives
        keys = world.sample(active, batch)
        g, _ = ce_grad(world, W, keys)
        u = upd(g)
        if rms_match:
            u = u / (rms(u) + 1e-12)                        # unit-RMS direction
            W = W - step_size * u
        else:
            W = W - step_size * u
        if step in measure_at:
            b = measure_at[step]
            if b >= burn_in:
                plasticity.append(world.recall(W, b))
    retention = world.recall(W, 0)
    return dict(plasticity=float(np.mean(plasticity)), plasticity_sd=float(np.std(plasticity)),
                retention=retention)


# ----------------------------- Q1: chi law (Adam) -----------------------------
def sweep_chi(seeds=(0, 1, 2, 3, 4)):
    Ts = [20, 40, 80, 160]
    beta1s = [0.5, 0.8, 0.9, 0.95, 0.98, 0.99]
    rows = []
    for T in Ts:
        for b1 in beta1s:
            tau = 1.0 / (1.0 - b1); chi = tau / T
            pv = [run_stream("adam", T=T, beta1=b1, seed=s)["plasticity"] for s in seeds]
            rows.append(dict(T=T, beta1=b1, tau=tau, chi=chi,
                             plasticity=float(np.mean(pv)), plasticity_sd=float(np.std(pv))))
            print(f"  [Q1] T={T:3d} b1={b1:.3f} tau={tau:6.1f} chi={chi:7.3f} "
                  f"plast={np.mean(pv):.3f}+-{np.std(pv):.3f}")
    return rows


# ----------------------------- Q2: optimizer geometry -----------------------------
def compare_optimizers(seeds=(0, 1, 2, 3, 4), T=80):
    out = {}
    for kind in ["sgd", "adam", "muon"]:
        pl = [run_stream(kind, T=T, rms_match=True, seed=s) for s in seeds]
        out[kind] = dict(
            plasticity=float(np.mean([r["plasticity"] for r in pl])),
            plasticity_sd=float(np.std([r["plasticity"] for r in pl])),
            retention=float(np.mean([r["retention"] for r in pl])),
            retention_sd=float(np.std([r["retention"] for r in pl])),
        )
        print(f"  [Q2] {kind:5s} plast={out[kind]['plasticity']:.3f}+-{out[kind]['plasticity_sd']:.3f} "
              f"retention={out[kind]['retention']:.3f}+-{out[kind]['retention_sd']:.3f}")
    return out


def make_figures(chi_rows, optim):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    Ts = sorted(set(r["T"] for r in chi_rows))
    for T in Ts:
        rs = sorted([r for r in chi_rows if r["T"] == T], key=lambda r: r["chi"])
        ax[0].errorbar([r["tau"] for r in rs], [r["plasticity"] for r in rs],
                       yerr=[r["plasticity_sd"] for r in rs], marker="o", capsize=2, label=f"T={T}")
        ax[1].errorbar([r["chi"] for r in rs], [r["plasticity"] for r in rs],
                       yerr=[r["plasticity_sd"] for r in rs], marker="o", capsize=2, label=f"T={T}")
    ax[0].set(xlabel=r"$\tau=1/(1-\beta_1)$", ylabel="new-block recall (plasticity)",
              title="Associative memory: raw", xscale="log"); ax[0].legend(frameon=False)
    ax[1].axvline(1.0, color="0.6", ls="--", lw=1)
    ax[1].set(xlabel=r"$\chi=\tau/T$", ylabel="new-block recall (plasticity)",
              title="Associative memory: chi-collapse", xscale="log"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig3_assoc_chi.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    kinds = list(optim.keys())
    x = np.arange(len(kinds)); w = 0.38
    ax.bar(x - w / 2, [optim[k]["plasticity"] for k in kinds], w,
           yerr=[optim[k]["plasticity_sd"] for k in kinds], capsize=3, label="plasticity (new block)")
    ax.bar(x + w / 2, [optim[k]["retention"] for k in kinds], w,
           yerr=[optim[k]["retention_sd"] for k in kinds], capsize=3, label="retention (first block)")
    ax.set_xticks(x, [k.upper() for k in kinds]); ax.set_ylabel("recall accuracy")
    ax.set_title("Optimizer geometry under nonstationary storage (RMS-matched)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig4_assoc_optimizer_geometry.png"), dpi=150)
    print("figures written: fig3_assoc_chi.png, fig4_assoc_optimizer_geometry.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if args.quick:
        print(run_stream("adam", T=40, beta1=0.9, n_blocks=6, seed=0))
        print(run_stream("muon", T=40, n_blocks=6, seed=0))
        print(run_stream("sgd", T=40, n_blocks=6, seed=0))
        return
    print("[Q1] chi sweep (Adam) ...")
    chi_rows = sweep_chi()
    print("[Q2] optimizer geometry ...")
    optim = compare_optimizers()
    with open(os.path.join(RESULTS, "exp2_results.json"), "w") as f:
        json.dump(dict(chi=chi_rows, optimizers=optim), f, indent=2)
    make_figures(chi_rows, optim)
    print(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
