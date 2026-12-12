"""Experiment 4 — C4: Adaptive-Memory Adam (AdaMem) vs baselines on a VARIABLE-duration stream.

Thesis consequence: if plasticity is governed by the absolute memory horizon tau=1/(1-beta1) (our C3),
then under a stream whose task durations VARY, no single fixed beta1 is optimal: short memory wins right
after a change (plastic), long memory wins during stable stretches (low-variance). An optimizer that
adapts its OWN memory horizon online — short after a detected shift, long when stable — should beat any
fixed beta1 and approach an oracle that resets exactly at (hidden) task boundaries, WITHOUT using boundary
information.

AdaMem rule (task-boundary-free): track the cosine between the current minibatch gradient g_t and the
running first moment m_{t-1}. A task change makes g_t misaligned with the stale momentum => cos drops.
Map cos -> beta1_t: aligned (stable) => long memory (beta1 high); misaligned (shift) => short memory
(beta1 low). This literally implements metaplasticity: recent gradient history sets the FUTURE update
susceptibility.

Baselines: fixed Adam (beta1 in {0.5,0.9,0.99}); periodic m-reset (every R steps, boundary-free);
oracle m-reset (reset at the true, hidden boundaries — privileged upper bound).
Fairness: all are the same Adam family at the same lr; we report mean update-RMS per method to confirm
step sizes are comparable (no method wins by taking bigger steps).

Metrics on the full stream (avg over seeds):
  plasticity = mean new-task test-acc `probe` steps after each switch (switches after the first),
  retention  = mean test-acc on the first `n_ret` tasks, evaluated at the END of the stream,
  online_acc = mean test-acc on the current task across the whole stream (overall quality).
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(max(1, os.cpu_count() // 2))
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


# ---------------- data ----------------
def load_mnist():
    """Real MNIST if available (cached), else an MNIST-like fallback. Returns (Xtr,ytr,Xte,yte) in [0,1]."""
    cache = "/tmp/mnist_cache.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        return z["Xtr"], z["ytr"], z["Xte"], z["yte"], "real-MNIST(cache)"
    try:
        from sklearn.datasets import fetch_openml
        mn = fetch_openml("mnist_784", version=1, as_frame=False)
        X = (mn.data.astype(np.float32) / 255.0)
        y = mn.target.astype(np.int64)
        Xtr, ytr, Xte, yte = X[:60000], y[:60000], X[60000:], y[60000:]
        # subsample for CPU speed
        rtr = np.random.default_rng(0).permutation(60000)[:10000]
        rte = np.random.default_rng(1).permutation(10000)[:3000]
        Xtr, ytr, Xte, yte = Xtr[rtr], ytr[rtr], Xte[rte], yte[rte]
        np.savez(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
        return Xtr, ytr, Xte, yte, "real-MNIST"
    except Exception as e:
        print("MNIST fetch failed, using fallback:", e)
        rng = np.random.default_rng(0)
        d, ntr, nte = 784, 8000, 2000
        centers = rng.standard_normal((10, d)) * 2.0
        def gen(n):
            y = rng.integers(0, 10, n)
            X = (centers[y] + rng.standard_normal((n, d))).astype(np.float32)
            X = (X - X.min()) / (X.max() - X.min())
            return X, y.astype(np.int64)
        Xtr, ytr = gen(ntr); Xte, yte = gen(nte)
        return Xtr, ytr, Xte, yte, "MNIST-like-fallback"


class MLP(nn.Module):
    def __init__(self, d=784, h=256, c=10):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, c))

    def forward(self, x):
        return self.net(x)


# ---------------- hand-rolled Adam with optional dynamic beta1 ----------------
class Adam:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.p = list(params); self.lr = lr; self.b1 = beta1; self.b2 = beta2; self.eps = eps
        self.m = [torch.zeros_like(x) for x in self.p]
        self.v = [torch.zeros_like(x) for x in self.p]
        self.t = 0

    def grad_momentum_cos(self, grads):
        dot = sum((mi * gi).sum().item() for mi, gi in zip(self.m, grads))
        mn = math.sqrt(sum((mi * mi).sum().item() for mi in self.m)) + 1e-12
        gn = math.sqrt(sum((gi * gi).sum().item() for gi in grads)) + 1e-12
        return dot / (mn * gn)

    def reset_m(self):
        self.m = [torch.zeros_like(x) for x in self.m]; self.t = 0

    def step(self, grads, beta1=None):
        b1 = self.b1 if beta1 is None else beta1
        self.t += 1
        sq = 0.0; n = 0
        for i, g in enumerate(grads):
            self.m[i].mul_(b1).add_(g, alpha=1 - b1)
            self.v[i].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            mhat = self.m[i] / (1 - b1 ** self.t)
            vhat = self.v[i] / (1 - self.b2 ** self.t)
            upd = self.lr * mhat / (vhat.sqrt() + self.eps)
            self.p[i].data.add_(-upd)
            sq += (upd * upd).sum().item(); n += upd.numel()
        return math.sqrt(sq / max(1, n))


# ---------------- stream + training ----------------
def perm_batch(X, y, perm, idx, device):
    xb = torch.from_numpy(X[idx][:, perm]).to(device)
    yb = torch.from_numpy(y[idx]).to(device)
    return xb, yb


@torch.no_grad()
def test_acc(model, X, y, perm, gen, n=1000):
    idx = gen.integers(0, len(X), n)
    xb = torch.from_numpy(X[idx][:, perm]); yb = torch.from_numpy(y[idx])
    return (model(xb).argmax(1) == yb).float().mean().item()


def run_method(method, Xtr, ytr, Xte, yte, durations, *, lr=1e-3, batch=128, probe=10,
               n_ret=3, reset_R=60, seed=0,
               b1_min=0.5, b1_max=0.99, k=4.0, c0=0.3):
    torch.manual_seed(seed)
    npr = np.random.default_rng(100 + seed)
    model = MLP()
    fixed_b1 = {"adam0.5": 0.5, "adam0.9": 0.9, "adam0.99": 0.99}
    b1_init = fixed_b1.get(method, 0.9)
    opt = Adam(model.parameters(), lr=lr, beta1=b1_init)
    ce = nn.CrossEntropyLoss()
    perms = [npr.permutation(784) for _ in range(len(durations))]
    plast, rms_log, b1_log = [], [], []
    post_acc = []          # test acc on each task immediately AFTER training it (learning quality)
    step = 0
    for ti, (perm, T) in enumerate(zip(perms, durations)):
        if method == "oracle_reset" and ti > 0:
            opt.reset_m()
        for s in range(T):
            idx = npr.integers(0, len(Xtr), batch)
            xb, yb = perm_batch(Xtr, ytr, perm, idx, "cpu")
            loss = ce(model(xb), yb)
            grads = [g.detach() for g in torch.autograd.grad(loss, opt.p)]
            if method == "adamem":
                cos = opt.grad_momentum_cos(grads) if opt.t > 0 else 1.0
                s_sig = 1 / (1 + math.exp(-k * (cos - c0)))   # aligned->1 (long), misaligned->0 (short)
                b1_t = b1_min + (b1_max - b1_min) * s_sig
                b1_log.append(b1_t)
                r = opt.step(grads, beta1=b1_t)
            elif method == "periodic_reset":
                if step > 0 and step % reset_R == 0:
                    opt.reset_m()
                r = opt.step(grads)
            else:
                r = opt.step(grads)
            rms_log.append(r)
            if ti > 0 and s == probe - 1:
                plast.append(test_acc(model, Xte, yte, perm, npr))
            step += 1
        post_acc.append(test_acc(model, Xte, yte, perm, npr))    # right after this task
    end_acc = [test_acc(model, Xte, yte, p, npr) for p in perms]  # all tasks at the very end
    # proper CL metrics
    forgetting = float(np.mean([post_acc[i] - end_acc[i] for i in range(len(perms))]))   # BWT drop (higher=worse)
    learned = float(np.mean(post_acc))                                                   # learning quality
    avg_end = float(np.mean(end_acc))                                                    # final avg over all tasks
    retention = float(np.mean(end_acc[:n_ret]))                                          # raw (confounded) kept metric
    return dict(plasticity=float(np.mean(plast)), learned=learned, forgetting=forgetting,
                avg_end_acc=avg_end, retention=retention,
                mean_update_rms=float(np.mean(rms_log)),
                mean_b1=float(np.mean(b1_log)) if b1_log else b1_init)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    t0 = time.time()
    Xtr, ytr, Xte, yte, src = load_mnist()
    print("data:", src, Xtr.shape, Xte.shape)
    # VARIABLE-duration stream: alternating long-stable and short-rapid tasks (no fixed beta1 is optimal)
    base = [200, 40, 40, 200, 40, 200, 40, 40, 200, 40]
    durations = base[:4] if a.quick else base
    methods = ["adam0.5", "adam0.9", "adam0.99", "periodic_reset", "oracle_reset", "adamem"]
    seeds = range(2) if a.quick else range(5)
    results = {}
    for mth in methods:
        rows = [run_method(mth, Xtr, ytr, Xte, yte, durations, seed=s) for s in seeds]
        agg = {kk: float(np.mean([r[kk] for r in rows])) for kk in rows[0]}
        agg_sd = {kk + "_sd": float(np.std([r[kk] for r in rows])) for kk in rows[0]}
        results[mth] = {**agg, **agg_sd}
        print(f"{mth:16s} plast={agg['plasticity']:.3f} learned={agg['learned']:.3f} "
              f"forget={agg['forgetting']:+.3f} avg_end={agg['avg_end_acc']:.3f} "
              f"rms={agg['mean_update_rms']:.4g} b1={agg['mean_b1']:.3f}")
    results["_meta"] = dict(source=src, durations=durations, n_seeds=len(list(seeds)))
    with open(os.path.join(RESULTS, "exp4_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    make_fig(results, methods)
    print(f"done in {time.time()-t0:.1f}s")


def make_fig(results, methods):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    xs = range(len(methods))
    pl = [results[m]["plasticity"] for m in methods]; ple = [results[m]["plasticity_sd"] for m in methods]
    ae = [results[m]["avg_end_acc"] for m in methods]; aee = [results[m]["avg_end_acc_sd"] for m in methods]
    w = 0.38
    ax[0].bar([x - w/2 for x in xs], pl, w, yerr=ple, capsize=3, label="plasticity (new-task acc@probe)")
    ax[0].bar([x + w/2 for x in xs], ae, w, yerr=aee, capsize=3, label="avg final acc (all tasks)")
    ax[0].set_xticks(list(xs), methods, rotation=30, ha="right")
    ax[0].set(ylabel="test accuracy", title="A  Plasticity & final accuracy (variable-duration stream)")
    ax[0].legend(frameon=False, fontsize=9)
    # the REAL tradeoff: plasticity (learn new fast) vs forgetting (drop on old); lower-right best? we want
    # high plasticity + low forgetting => upper-LEFT.
    for m in methods:
        ax[1].errorbar(results[m]["forgetting"], results[m]["plasticity"],
                       xerr=results[m]["forgetting_sd"], yerr=results[m]["plasticity_sd"],
                       marker="o", capsize=2)
        ax[1].annotate(m, (results[m]["forgetting"], results[m]["plasticity"]),
                       xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax[1].set(xlabel="forgetting (BWT drop; lower=better)", ylabel="plasticity",
              title="B  Plasticity vs forgetting (upper-LEFT = better)")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig7_adamem.png"), dpi=150)
    print("wrote results/fig7_adamem.png")


if __name__ == "__main__":
    main()
