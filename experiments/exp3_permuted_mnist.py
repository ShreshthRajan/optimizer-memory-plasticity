"""Experiment 3 - Permuted-MNIST: optimizer memory as a causal plasticity variable on a standard benchmark.

Replicates two claims from the synthetic systems on Permuted-MNIST (MLP 784-256-256-10):
  C3 (control variable): is new-task adaptation speed organized by the absolute memory horizon
      tau = 1/(1-beta1) or by the ratio chi = tau/T?  (natural Adam dynamics)
  C1 (causal, weight-independent): at a task boundary, clone the EXACT weights and branch on
      optimizer state only, with PER-STEP update-RMS matching (every condition takes the same-size
      step each step; only direction differs). Does optimizer state change new-task learning at
      identical weights under matched step size?

Hand-rolled Adam (explicit m, v, step, bias correction, and per-step RMS normalization). Pure torch, CPU.
Deterministic per seed. Real MNIST via sklearn.fetch_openml (cached /tmp); 784-dim Gaussian-blob fallback
clearly labelled if MNIST is unavailable.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(max(1, (os.cpu_count() or 2)))
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)


# ----------------------------- data -----------------------------
def load_data():
    """Return (Xtr,ytr,Xte,yte) float tensors in [0,1], 784-dim, 10-class, and a source tag."""
    xp, yp = "/tmp/mnist_X.npy", "/tmp/mnist_y.npy"
    try:
        if os.path.exists(xp) and os.path.exists(yp):
            X = np.load(xp); y = np.load(yp)
        else:
            from sklearn.datasets import fetch_openml
            X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True, parser="liac-arff")
            X = X.astype("float32"); y = y.astype("int64")
            np.save(xp, X); np.save(yp, y)
        X = torch.tensor(X, dtype=torch.float32) / 255.0
        y = torch.tensor(np.asarray(y, dtype=np.int64))
        return X[:60000], y[:60000], X[60000:], y[60000:], "real MNIST"
    except Exception as e:  # labelled fallback
        print("MNIST unavailable (%s); using 784-dim Gaussian-blob fallback" % e)
        g = torch.Generator().manual_seed(0)
        means = torch.randn(10, 784, generator=g) * 2.0
        def make(n):
            lbl = torch.randint(0, 10, (n,), generator=g)
            x = means[lbl] + torch.randn(n, 784, generator=g)
            return (x - x.min()) / (x.max() - x.min()), lbl
        Xtr, ytr = make(20000); Xte, yte = make(4000)
        return Xtr, ytr, Xte, yte, "MNIST-like fallback (Gaussian blobs)"


# ----------------------------- model + hand-rolled Adam -----------------------------
def init_mlp(gen, d=784, h=256, c=10):
    def lin(ni, no):
        W = torch.randn(no, ni, generator=gen) * math.sqrt(2.0 / ni)
        b = torch.zeros(no)
        return [W.requires_grad_(True), b.requires_grad_(True)]
    return lin(d, h) + lin(h, h) + lin(h, c)


def forward(params, x):
    W1, b1, W2, b2, W3, b3 = params
    h = F.relu(x @ W1.T + b1)
    h = F.relu(h @ W2.T + b2)
    return h @ W3.T + b3


class Adam:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.t = 0

    def clone_state(self):
        c = Adam.__new__(Adam)
        c.lr, c.beta1, c.beta2, c.eps = self.lr, self.beta1, self.beta2, self.eps
        c.m = [mi.clone() for mi in self.m]; c.v = [vi.clone() for vi in self.v]; c.t = self.t
        return c

    def step(self, params, grads, rms_match=None):
        """One Adam step. If rms_match is not None, rescale the FULL update vector so its global
        RMS equals rms_match (per-step update-RMS matching) -- only direction then differs across runs."""
        self.t += 1
        upds = []
        for i, g in enumerate(grads):
            self.m[i].mul_(self.beta1).add_(g, alpha=1 - self.beta1)
            self.v[i].mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
            mhat = self.m[i] / (1 - self.beta1 ** self.t)
            vhat = self.v[i] / (1 - self.beta2 ** self.t)
            upds.append(mhat / (vhat.sqrt() + self.eps))
        if rms_match is not None:
            sq = sum((u * u).sum().item() for u in upds); n = sum(u.numel() for u in upds)
            cur = math.sqrt(sq / max(1, n)) + 1e-12
            scale = rms_match / cur
            for p, u in zip(params, upds):
                p.data.add_(u, alpha=-scale)
        else:
            for p, u in zip(params, upds):
                p.data.add_(u, alpha=-self.lr)


def grads(params, loss):
    return [g.detach() for g in torch.autograd.grad(loss, params)]


@torch.no_grad()
def accuracy(params, x, y):
    return (forward(params, x).argmax(1) == y).float().mean().item()


# ----------------------------- C3: tau-vs-chi sweep -----------------------------
def run_stream(beta1, T, data, *, n_tasks=10, burn_in=2, probe=15, batch=64, lr=1e-3,
               beta2=0.999, n_eval=1000, seed=0):
    Xtr, ytr, Xte, yte, _ = data
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(100 + seed)
    params = init_mlp(g)
    opt = Adam(params, lr=lr, beta1=beta1, beta2=beta2)
    gains = []
    ntr = Xtr.shape[0]
    for task in range(n_tasks):
        perm = torch.randperm(784, generator=g)
        idxe = torch.randint(0, Xte.shape[0], (n_eval,), generator=g)
        xe, ye = Xte[idxe][:, perm], yte[idxe]
        acc0 = accuracy(params, xe, ye)
        for s in range(T):
            bi = torch.randint(0, ntr, (batch,), generator=g)
            xb, yb = Xtr[bi][:, perm], ytr[bi]
            opt.step(params, grads(params, F.cross_entropy(forward(params, xb), yb)))
            if s == probe - 1:
                acc_probe = accuracy(params, xe, ye)
        if task >= burn_in:
            gains.append(acc_probe - acc0)
    return float(np.mean(gains)), float(np.std(gains))


def sweep(data, seeds=(0, 1, 2, 3, 4)):
    Ts = [50, 100, 200, 400]
    beta1s = [0.5, 0.8, 0.9, 0.95, 0.98, 0.99]
    rows = []
    for T in Ts:
        for b1 in beta1s:
            vals = [run_stream(b1, T, data, seed=s)[0] for s in seeds]
            tau = 1.0 / (1.0 - b1)
            rows.append(dict(T=T, beta1=b1, tau=tau, chi=tau / T,
                             speed=float(np.mean(vals)), speed_sd=float(np.std(vals))))
            print(f"  T={T:4d} b1={b1:.3f} tau={tau:6.1f} chi={tau/T:7.3f} "
                  f"speed={np.mean(vals):+.4f}+-{np.std(vals):.4f}")
    return rows


# ----------------------------- C1: causal per-step-RMS-matched branch -----------------------------
def causal(data, *, warm_tasks=8, T=200, probe=40, batch=64, lr=1e-3, beta1=0.98, beta2=0.999,
           short_beta1=0.8, target_rms=1e-3, seeds=(0, 1, 2, 3, 4)):
    Xtr, ytr, Xte, yte, _ = data
    conds = ["keep", "reset_m", "short_beta1", "fresh"]
    curves = {c: [] for c in conds}
    ntr = Xtr.shape[0]
    for seed in seeds:
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(500 + seed)
        params = init_mlp(g)
        opt = Adam(params, lr=lr, beta1=beta1, beta2=beta2)
        for task in range(warm_tasks):           # warm up across task changes to a steady state
            perm = torch.randperm(784, generator=g)
            for _ in range(T):
                bi = torch.randint(0, ntr, (batch,), generator=g)
                opt.step(params, grads(params, F.cross_entropy(forward(params, Xtr[bi][:, perm]), ytr[bi])))
        # NEW task boundary: snapshot exact weights + optimizer state
        new_perm = torch.randperm(784, generator=g)
        w_snap = [p.detach().clone() for p in params]
        st_snap = opt.clone_state()
        idxe = torch.randint(0, Xte.shape[0], (2000,), generator=g)
        xe, ye = Xte[idxe][:, new_perm], yte[idxe]
        for c in conds:
            p2 = [w.clone().requires_grad_(True) for w in w_snap]
            st = st_snap.clone_state()
            if c == "reset_m":
                st.m = [torch.zeros_like(mi) for mi in st.m]; st.t = 0
            elif c == "fresh":
                st.m = [torch.zeros_like(mi) for mi in st.m]
                st.v = [torch.zeros_like(vi) for vi in st.v]; st.t = 0
            elif c == "short_beta1":
                st.beta1 = short_beta1
            gb = torch.Generator().manual_seed(7777 + seed)
            curve = []
            for s in range(probe):
                bi = torch.randint(0, ntr, (batch,), generator=gb)
                xb, yb = Xtr[bi][:, new_perm], ytr[bi]
                st.step(p2, grads(p2, F.cross_entropy(forward(p2, xb), yb)), rms_match=target_rms)
                curve.append(accuracy(p2, xe, ye))
            curves[c].append(curve)
    out = {}
    for c in conds:
        a = np.array(curves[c]); out[c] = dict(mean=a.mean(0).tolist(), sd=a.std(0).tolist())
    return out


# ----------------------------- plotting -----------------------------
def figures(rows, branch, source):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    tag = "" if source.startswith("real") else "  [%s]" % source
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for T in sorted(set(r["T"] for r in rows)):
        rs = sorted([r for r in rows if r["T"] == T], key=lambda r: r["tau"])
        ax[0].errorbar([r["tau"] for r in rs], [r["speed"] for r in rs],
                       yerr=[r["speed_sd"] for r in rs], marker="o", capsize=2, label=f"T={T}")
        ax[1].errorbar([r["chi"] for r in rs], [r["speed"] for r in rs],
                       yerr=[r["speed_sd"] for r in rs], marker="o", capsize=2, label=f"T={T}")
    ax[0].set(xlabel=r"$\tau=1/(1-\beta_1)$", ylabel="new-task adaptation speed (acc gain)",
              title="Permuted-MNIST: vs memory horizon" + tag, xscale="log"); ax[0].legend(frameon=False)
    ax[1].set(xlabel=r"$\chi=\tau/T$", ylabel="new-task adaptation speed (acc gain)",
              title="vs dimensionless ratio" + tag, xscale="log"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig5_mnist_tau_vs_chi.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c, d in branch.items():
        m = np.array(d["mean"]); sd = np.array(d["sd"]); xs = np.arange(len(m))
        ax.plot(xs, m, label=c); ax.fill_between(xs, m - sd, m + sd, alpha=0.15)
    ax.set(xlabel="steps after boundary (frozen weights, per-step RMS-matched)",
           ylabel="new-task test accuracy", title="Causal: optimizer state only" + tag)
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig6_mnist_causal.png"), dpi=150)
    print("figures -> results/fig5_mnist_tau_vs_chi.png, fig6_mnist_causal.png")


def analyze(rows):
    import numpy as np
    taus = sorted(set(round(r["tau"], 3) for r in rows))
    cv_tau = [np.std([r["speed"] for r in rows if abs(r["tau"] - t) < 1e-6]) /
              (abs(np.mean([r["speed"] for r in rows if abs(r["tau"] - t) < 1e-6])) + 1e-9) for t in taus]
    lt = np.array([math.log(r["tau"]) for r in rows]); lc = np.array([math.log(r["chi"]) for r in rows])
    sp = np.array([r["speed"] for r in rows])
    ct = float(np.corrcoef(lt, sp)[0, 1]); cc = float(np.corrcoef(lc, sp)[0, 1])
    # CV across T at matched chi (nearest-chi groups)
    cvs_chi = []
    for target in [0.25, 0.5, 1.0, 2.0]:
        grp = [r["speed"] for r in rows if abs(r["chi"] - target) <= 0.12 * target]
        if len(grp) >= 2:
            cvs_chi.append(np.std(grp) / (abs(np.mean(grp)) + 1e-9))
    return dict(corr_logtau=ct, corr_logchi=cc, cv_tau=float(np.mean(cv_tau)),
                cv_chi=float(np.mean(cvs_chi)) if cvs_chi else None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    t0 = time.time(); data = load_data(); source = data[4]; print("data:", source, data[0].shape)
    if a.quick:
        rows = []
        for T in (50, 100):
            for b1 in (0.8, 0.98):
                sp, sd = run_stream(b1, T, data, n_tasks=4, burn_in=1, seed=0)
                rows.append(dict(T=T, beta1=b1, tau=1/(1-b1), chi=(1/(1-b1))/T, speed=sp, speed_sd=sd))
        branch = causal(data, warm_tasks=2, T=80, probe=10, seeds=(0, 1))
    else:
        print("[C3] tau-vs-chi sweep ..."); rows = sweep(data)
        print("[C1] causal per-step-RMS-matched branch ..."); branch = causal(data)
    stats = analyze(rows)
    print("C3 stats:", json.dumps(stats, indent=2))
    with open(os.path.join(RESULTS, "exp3_results.json"), "w") as f:
        json.dump(dict(source=source, sweep=rows, branch=branch, stats=stats), f, indent=2)
    figures(rows, branch, source)
    print(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
