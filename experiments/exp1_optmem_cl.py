"""Experiment 1 — Optimizer memory as metaplasticity: the chi = tau/T law + causal moment-swap.

Core scientific claim under test:
  Plasticity (new-task learning speed) in continual learning is organized by the
  dimensionless ratio chi = tau / T, where tau = 1/(1-beta1) is Adam's first-moment
  memory horizon (in steps) and T is the task-change interval (in steps).

Two sub-experiments:
  (S1) chi-collapse sweep: grid over beta1 (=> tau) and T on a nonstationary
       teacher-student stream; measure steady-state new-task adaptation speed;
       test whether curves collapse onto chi and whether there is an optimum.
  (S2) causal moment-swap at FROZEN weights: at a task boundary, clone the exact
       weights and branch into optimizer-state conditions
         A keep both moments | B reset m | C reset v | D reset both | E shorten beta
       with update-RMS matching, isolating optimizer state from weights/geometry.
       Also logs gradient-momentum alignment a_t = <m,g>/(|m||g|).

Hand-rolled Adam so we control m, v, the step counter, bias correction, and RMS matching.
Pure torch, CPU, small nets. Deterministic per seed.
"""
import argparse, json, math, os, time
from dataclasses import dataclass, field
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(max(1, os.cpu_count() // 2))
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)


# ----------------------------- task stream -----------------------------
class RotatingTeacher:
    """Nonstationary teacher-student regression with exact control of T and r.

    A fixed 1-hidden-layer teacher's input rotation is advanced by angle `rot` at
    each task boundary. rot sets the task-disagreement r; T sets the change interval.
    """
    def __init__(self, d=20, hidden=64, rot=0.5 * math.pi, device="cpu", seed=0):
        g = torch.Generator().manual_seed(seed)
        self.d, self.device = d, device
        self.W1 = torch.randn(hidden, d, generator=g) / math.sqrt(d)
        self.w2 = torch.randn(hidden, generator=g) / math.sqrt(hidden)
        # a fixed orthogonal rotation in the input space, applied `phase` times
        A = torch.randn(d, d, generator=g)
        Q, _ = torch.linalg.qr(A)                     # random orthonormal basis
        theta = rot
        R2 = torch.tensor([[math.cos(theta), -math.sin(theta)],
                           [math.sin(theta), math.cos(theta)]])
        R = torch.eye(d)
        R[:2, :2] = R2                                # rotate the first 2-plane
        self.rot_mat = Q @ R @ Q.T                    # one task-step rotation
        self.phase = 0
        self._cur = torch.eye(d)

    def advance(self):
        self.phase += 1
        self._cur = torch.linalg.matrix_power(self.rot_mat, self.phase)

    def batch(self, n, gen):
        x = torch.randn(n, self.d, generator=gen)
        xr = x @ self._cur.T
        with torch.no_grad():
            y = torch.tanh(xr @ self.W1.T) @ self.w2
        return x, y.unsqueeze(1)


class MLP(nn.Module):
    def __init__(self, d=20, hidden=64, depth=2):
        super().__init__()
        layers, w = [], d
        for _ in range(depth):
            layers += [nn.Linear(w, hidden), nn.Tanh()]
            w = hidden
        layers += [nn.Linear(w, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ----------------------------- hand-rolled Adam -----------------------------
@dataclass
class AdamState:
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    lr: float = 3e-3
    m: list = field(default_factory=list)
    v: list = field(default_factory=list)
    t: int = 0

    def init(self, params):
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads, lr_scale=1.0, bias_correct=True):
        """One Adam step. Returns the mean RMS of the applied update (for matching)."""
        self.t += 1
        sq = 0.0
        nparam = 0
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i].mul_(self.beta1).add_(g, alpha=1 - self.beta1)
            self.v[i].mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
            if bias_correct:
                mhat = self.m[i] / (1 - self.beta1 ** self.t)
                vhat = self.v[i] / (1 - self.beta2 ** self.t)
            else:
                mhat, vhat = self.m[i], self.v[i]
            upd = (self.lr * lr_scale) * mhat / (vhat.sqrt() + self.eps)
            p.data.add_(-upd)
            sq += (upd * upd).sum().item()
            nparam += upd.numel()
        return math.sqrt(sq / max(1, nparam))

    def alignment(self, grads):
        """cosine between stored first moment and the current gradient."""
        mdot = sum((mi * gi).sum().item() for mi, gi in zip(self.m, grads))
        mn = math.sqrt(sum((mi * mi).sum().item() for mi in self.m)) + 1e-12
        gn = math.sqrt(sum((gi * gi).sum().item() for gi in grads)) + 1e-12
        return mdot / (mn * gn)

    def clone(self):
        c = AdamState(self.beta1, self.beta2, self.eps, self.lr)
        c.m = [mi.clone() for mi in self.m]
        c.v = [vi.clone() for vi in self.v]
        c.t = self.t
        return c


def grads_of(model, loss):
    g = torch.autograd.grad(loss, list(model.parameters()))
    return [gi.detach() for gi in g]


def mse(model, x, y):
    return ((model(x) - y) ** 2).mean()


# ----------------------------- S1: chi-collapse sweep -----------------------------
def run_stream(beta1, T, *, d=20, hidden=64, depth=2, rot=0.5 * math.pi,
               n_tasks=40, batch=64, burn_in=8, probe=10, lr=3e-3, beta2=0.999,
               seed=0, device="cpu"):
    """Run a nonstationary stream; return mean steady-state new-task adaptation speed.

    adaptation speed per task = (L_at_boundary - L_after_`probe`_steps) / L_at_boundary,
    averaged over tasks after a burn-in. Higher = more plastic.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    teacher = RotatingTeacher(d, hidden, rot, device, seed=seed)
    model = MLP(d, hidden, depth)
    opt = AdamState(beta1, beta2, lr=lr); opt.init(list(model.parameters()))
    speeds = []
    for task in range(n_tasks):
        xb, yb = teacher.batch(batch, gen)
        L0 = mse(model, xb, yb).item()
        for s in range(T):
            x, y = teacher.batch(batch, gen)
            loss = mse(model, x, y)
            opt.step(list(model.parameters()), grads_of(model, loss))
            if s == probe - 1:
                Lk = mse(model, xb, yb).item()
        if task >= burn_in:
            speeds.append((L0 - Lk) / (L0 + 1e-12))
        teacher.advance()
    return float(np.mean(speeds)), float(np.std(speeds))


def sweep_chi(seeds=(0, 1, 2, 3), device="cpu"):
    Ts = [20, 50, 100, 200]
    beta1s = [0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995]
    rows = []
    for T in Ts:
        for b1 in beta1s:
            tau = 1.0 / (1.0 - b1)
            chi = tau / T
            vals = [run_stream(b1, T, seed=s, device=device)[0] for s in seeds]
            rows.append(dict(T=T, beta1=b1, tau=tau, chi=chi,
                             speed=float(np.mean(vals)), speed_sd=float(np.std(vals))))
            print(f"  T={T:4d} b1={b1:.3f} tau={tau:7.1f} chi={chi:8.3f} "
                  f"speed={np.mean(vals):.4f}+-{np.std(vals):.4f}")
    return rows


# ----------------------------- S2: causal moment-swap at frozen weights -----------------------------
def causal_branch(*, d=20, hidden=64, depth=2, rot=0.5 * math.pi, warm_tasks=12,
                  T=100, probe=40, batch=64, lr=3e-3, beta1=0.98, beta2=0.999,
                  short_beta1=0.8, seeds=(0, 1, 2, 3, 4), rms_match=True, device="cpu"):
    """Warm up a model+optimizer over a stream, then at a boundary clone the EXACT
    weights and branch into optimizer-state conditions. Weights identical at t=0 of
    the branch => any immediate difference is due to optimizer state alone.
    Returns per-condition new-task loss curves (mean over seeds) + alignment.
    """
    conds = ["A_keep", "B_reset_m", "C_reset_v", "D_reset_both", "E_short_beta1"]
    curves = {c: [] for c in conds}
    aligns = {c: [] for c in conds}
    for seed in seeds:
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(2000 + seed)
        teacher = RotatingTeacher(d, hidden, rot, device, seed=seed)
        model = MLP(d, hidden, depth)
        opt = AdamState(beta1, beta2, lr=lr); opt.init(list(model.parameters()))
        # warm up across several task changes to reach steady state
        for task in range(warm_tasks):
            for _ in range(T):
                x, y = teacher.batch(batch, gen)
                opt.step(list(model.parameters()), grads_of(model, loss=mse(model, x, y)))
            teacher.advance()
        # snapshot weights + optimizer state at the boundary (new task now active)
        w_snapshot = [p.detach().clone() for p in model.parameters()]
        state_snapshot = opt.clone()
        xb, yb = teacher.batch(512, gen)            # fixed eval batch for the new task
        # baseline (A) first-step update RMS, for matching
        base_rms = None
        for c in conds:
            m2 = MLP(d, hidden, depth)
            for p, w in zip(m2.parameters(), w_snapshot):
                p.data.copy_(w)
            st = state_snapshot.clone()
            if c == "B_reset_m":
                st.m = [torch.zeros_like(mi) for mi in st.m]; st.t = 0
            elif c == "C_reset_v":
                st.v = [torch.zeros_like(vi) for vi in st.v]; st.t = 0
            elif c == "D_reset_both":
                st.init(list(m2.parameters()))
            elif c == "E_short_beta1":
                st.beta1 = short_beta1               # shorten memory horizon only
            # branch rollout on the new task
            g0 = grads_of(m2, mse(m2, xb, yb))
            aligns[c].append(st.alignment(g0))
            # measure this branch's natural first-step RMS (probe, no apply) for matching
            lr_scale = 1.0
            if rms_match:
                probe_state = st.clone()
                tmp = [p.detach().clone() for p in m2.parameters()]
                r = probe_state.step([t.requires_grad_(False) for t in tmp], g0)
                if base_rms is None and c == "A_keep":
                    base_rms = r
                if base_rms is not None and r > 1e-12:
                    lr_scale = base_rms / r
            curve = []
            gen2 = torch.Generator().manual_seed(9000 + seed)
            for s in range(probe):
                x, y = teacher.batch(batch, gen2)
                st.step(list(m2.parameters()), grads_of(m2, mse(m2, x, y)), lr_scale=lr_scale)
                curve.append(mse(m2, xb, yb).item())
            curves[c].append(curve)
    out = {}
    for c in conds:
        arr = np.array(curves[c])
        out[c] = dict(mean=arr.mean(0).tolist(), sd=arr.std(0).tolist(),
                      align=float(np.mean(aligns[c])), align_sd=float(np.std(aligns[c])))
    return out


# ----------------------------- plotting -----------------------------
def make_figures(sweep_rows, branch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Fig 1: chi-collapse
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    Ts = sorted(set(r["T"] for r in sweep_rows))
    for T in Ts:
        rs = sorted([r for r in sweep_rows if r["T"] == T], key=lambda r: r["chi"])
        ax[0].errorbar([r["tau"] for r in rs], [r["speed"] for r in rs],
                       yerr=[r["speed_sd"] for r in rs], marker="o", capsize=2, label=f"T={T}")
        ax[1].errorbar([r["chi"] for r in rs], [r["speed"] for r in rs],
                       yerr=[r["speed_sd"] for r in rs], marker="o", capsize=2, label=f"T={T}")
    ax[0].set(xlabel=r"$\tau = 1/(1-\beta_1)$ (steps)", ylabel="new-task adaptation speed",
              title="Raw: speed vs memory horizon", xscale="log")
    ax[0].legend(frameon=False)
    ax[1].axvline(1.0, color="0.6", ls="--", lw=1, label=r"$\chi=1$")
    ax[1].set(xlabel=r"$\chi = \tau/T$", ylabel="new-task adaptation speed",
              title="Collapse: speed vs dimensionless ratio", xscale="log")
    ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig1_chi_collapse.png"), dpi=150)

    # Fig 2: causal branch curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for c, d in branch.items():
        m = np.array(d["mean"]); sd = np.array(d["sd"])
        xs = np.arange(len(m))
        ax[0].plot(xs, m, label=c)
        ax[0].fill_between(xs, m - sd, m + sd, alpha=0.15)
    ax[0].set(xlabel="steps after boundary (frozen-weight branch)",
              ylabel="new-task loss", title="Causal: optimizer state only (RMS-matched)")
    ax[0].legend(frameon=False, fontsize=8)
    names = list(branch.keys())
    al = [branch[c]["align"] for c in names]
    ale = [branch[c]["align_sd"] for c in names]
    ax[1].bar(range(len(names)), al, yerr=ale, capsize=3, color="#3566a8")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax[1].set(ylabel=r"grad-momentum alignment $\langle m,g\rangle/|m||g|$",
              title="Stored-state vs new-task gradient")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig2_causal_branch.png"), dpi=150)
    print("figures written to results/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny smoke run")
    args = ap.parse_args()
    t0 = time.time()
    if args.quick:
        rows = []
        for T in (50, 100):
            for b1 in (0.8, 0.98):
                sp, sd = run_stream(b1, T, n_tasks=10, burn_in=2, seed=0)
                rows.append(dict(T=T, beta1=b1, tau=1/(1-b1), chi=(1/(1-b1))/T,
                                 speed=sp, speed_sd=sd))
        print(json.dumps(rows, indent=2))
        branch = causal_branch(warm_tasks=4, probe=15, seeds=(0, 1))
    else:
        print("[S1] chi-collapse sweep ...")
        rows = sweep_chi(seeds=(0, 1, 2, 3))
        print("[S2] causal moment-swap ...")
        branch = causal_branch(seeds=(0, 1, 2, 3, 4))
    with open(os.path.join(RESULTS, "exp1_results.json"), "w") as f:
        json.dump(dict(sweep=rows, branch=branch), f, indent=2)
    make_figures(rows, branch)
    print(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
