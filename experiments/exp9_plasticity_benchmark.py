"""Experiment 9: long-sequence plasticity benchmark with tuned learning rates.

Why this exists. Experiments 3, 4, 6 and 7 measured "plasticity" as the accuracy gain in the first
few steps after a task switch, at one shared learning rate. Two problems follow. (1) A short window
favors a short first-moment horizon by construction, since momentum needs about tau steps to turn.
(2) At a fixed learning rate a smaller beta1 also takes larger steps (exp4 logged about 2x the update
RMS for beta1=0.5 vs 0.9). This experiment uses the standard plasticity measure instead: how well the
network can still fit task k after k-1 earlier tasks, at the END of each task, over many tasks, with
the learning rate tuned separately for every condition.

Task (random-label memorization, as in Lyle et al. 2023 and Kumar et al. 2023). A fixed set of
N=2000 MNIST training images. Each task draws fresh uniformly random labels (10 classes) for those
images. The network trains on that task for T steps (batch 128 sampled from the N images), then the
labels are redrawn. Plasticity on task k = training accuracy on the N images at the end of task k.
Loss of plasticity = that accuracy falling as k grows.
Optional --task permuted: online Permuted-MNIST (Dohare et al. 2024), fresh pixel permutation per
task, metric = test accuracy at the end of each task.

Network: MLP 784-256-256-10, ReLU. Optimizer: hand-rolled Adam (bias-corrected), so the moments
can be reset at task boundaries. Interventions applied at every task boundary:
  none   keep m and v
  m      zero the first moment
  v      zero the second moment
  both   zero both and the step counter (a fresh optimizer on the same weights)
  both+wu  as both, plus a linear learning-rate warmup over the first WU steps of the task
Conditions also vary beta1 (0, 0.5, 0.9, 0.99) and include SGD with momentum 0.9. A weight-side
intervention, shrink-and-perturb (w <- 0.8 w + 0.1 w_fresh at each boundary, Ash and Adams 2020), runs
alone and together with a full optimizer reset, giving a 2x2 of optimizer-state x weight interventions.

Diagnostics at the end of each task (probe batch of 512 images): fraction of dormant ReLU units
(zero activation on every probe image), total weight norm, effective rank of the last hidden layer's
features, and the mean update RMS during the task.

Usage: python exp9_plasticity_benchmark.py --cond adam_b0.9 --lr 1e-3 --seed 0 [--task randlabel]
Writes results/exp9/<task>/<cond>_lr<lr>_s<seed>.json
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "mnist.npz")

CONDS = {
    # name: (optimizer, beta1, reset_mode, warmup_steps)
    "adam_b0.9": ("adam", 0.9, "none", 0),
    "adam_b0.5": ("adam", 0.5, "none", 0),
    "adam_b0.99": ("adam", 0.99, "none", 0),
    "adam_b0": ("adam", 0.0, "none", 0),
    "adam_b0.9_reset_m": ("adam", 0.9, "m", 0),
    "adam_b0.9_reset_v": ("adam", 0.9, "v", 0),
    "adam_b0.9_reset_both": ("adam", 0.9, "both", 0),
    "adam_b0.9_reset_both_wu": ("adam", 0.9, "both", 100),
    "sgdm": ("sgdm", 0.9, "none", 0),
    # weight-side intervention (Ash & Adams 2020 shrink-and-perturb) at each boundary, alone and with an
    # optimizer reset: the 2x2 that separates optimizer-state effects from weight effects.
    "adam_b0.9_snp": ("adam", 0.9, "none", 0, "snp"),
    "adam_b0.9_snp_reset_both": ("adam", 0.9, "both", 0, "snp"),
    # second-moment horizon (tau2 = 1/(1-beta2)) and epsilon. Lyle et al. 2023 fix an Adam instability under
    # nonstationarity by "increas[ing] eps and set[ting] a more aggressive decay rate for the second-moment estimate".
    "adam_b0.9_b2_0.99": ("adam", 0.9, "none", 0, "none", 0.99, 1e-8),
    "adam_b0.9_b2_0.9": ("adam", 0.9, "none", 0, "none", 0.9, 1e-8),
    "adam_b0.9_eps1e-4": ("adam", 0.9, "none", 0, "none", 0.999, 1e-4),
    # ReDo (Sokar et al. 2023): at each boundary, re-initialize the incoming weights of dormant units, zero their
    # outgoing weights, and zero the Adam moments of those entries. A direct intervention on live-unit count.
    "adam_b0.9_redo": ("adam", 0.9, "none", 0, "redo"),
    # both stages treated: ReDo for dead units (stage 2) plus a floor on v-hat at 0.1 x tensor mean (stage 1)
    "adam_b0.9_vfloor": ("adam", 0.9, "none", 0, "none", 0.999, 1e-8, 0.1),
    "adam_b0.9_redo_vfloor": ("adam", 0.9, "none", 0, "redo", 0.999, 1e-8, 0.1),
    # Controls for the ReDo repair (Nov 30). What do revived weights need: a floor everywhere, or only a sane v on
    # the revived entries? (tuple field 9 = per-element bias correction, as in Dohare et al.'s AdamGnT)
    "adam_b0.9_redo_keepv": ("adam", 0.9, "none", 0, "redo_keep"),          # revive, leave m and v untouched
    "adam_b0.9_redo_vinit": ("adam", 0.9, "none", 0, "redo_vinit"),         # revive, m = 0, v = tensor mean of v
    "adam_b0.9_redo_bc": ("adam", 0.9, "none", 0, "redo", 0.999, 1e-8, 0.0, True),  # revive, m = v = 0, own step count
    "adam_b0.9_redo_bc_vfloor": ("adam", 0.9, "none", 0, "redo", 0.999, 1e-8, 0.1, True),
    # Continual backprop (Dohare et al. 2024): every step, replace a fraction 1e-4 of mature units (age > 100) with
    # the lowest contribution utility; new unit: fresh incoming weights, zero bias and outgoing weights.
    "adam_b0.9_cbp": ("adam", 0.9, "none", 0, "cbp", 0.999, 1e-8, 0.0, True),          # as published (AdamGnT)
    "adam_b0.9_cbp_vfloor": ("adam", 0.9, "none", 0, "cbp", 0.999, 1e-8, 0.1, True),
    "adam_b0.9_cbp_global": ("adam", 0.9, "none", 0, "cbp", 0.999, 1e-8, 0.0, False),  # moments zeroed, global count
    "adam_b0.9_cbp_global_vfloor": ("adam", 0.9, "none", 0, "cbp", 0.999, 1e-8, 0.1, False),
    # Where does the floor act in ReDo + floor? (Dec 6) Floor only on the entries ReDo revived at the latest
    # boundary, or only on every other entry. Field 10 = floor target.
    "adam_b0.9_redo_vfloor_revived": ("adam", 0.9, "none", 0, "redo", 0.999, 1e-8, 0.1, False, "revived"),
    "adam_b0.9_redo_vfloor_others": ("adam", 0.9, "none", 0, "redo", 0.999, 1e-8, 0.1, False, "others"),
    # Toward one restart rule that never hurts (Dec 6, evening). Field 11 = options.
    "adam_b0.9_redo_frev0.03": ("adam", 0.9, "none", 0, "redo", 0.999, 1e-8, 0.03, False, "revived"),
    "adam_b0.9_redo_frev0.3": ("adam", 0.9, "none", 0, "redo", 0.999, 1e-8, 0.3, False, "revived"),
    "adam_b0.9_redo_frev_t100": ("adam", 0.9, "none", 0, "redo", 0.999, 1e-8, 0.1, False, "revived", {"fsteps": 100}),
    "adam_b0.9_redo_bc_m": ("adam", 0.9, "none", 0, "redo", 0.999, 1e-8, 0.0, True, "all", {"bc": "m"}),
    "adam_b0.9_redo_bc_v": ("adam", 0.9, "none", 0, "redo", 0.999, 1e-8, 0.0, True, "all", {"bc": "v"}),
}


WIDTH = 256   # hidden width; --width changes it for the scale test (Dec 6)


class MLP(nn.Module):
    def __init__(self, h=None):
        super().__init__()
        h = h or WIDTH
        self.l1 = nn.Linear(784, h); self.l2 = nn.Linear(h, h); self.l3 = nn.Linear(h, 10)

    def forward(self, x, feats=False):
        a1 = F.relu(self.l1(x)); a2 = F.relu(self.l2(a1)); out = self.l3(a2)
        return (out, a1, a2) if feats else out


class Opt:
    """Adam (bias-corrected) or SGD with momentum, with explicit state for boundary resets."""

    def __init__(self, params, kind, lr, b1, b2=0.999, eps=1e-8, vfloor=0.0, per_elem=False):
        self.p = list(params); self.kind, self.lr, self.b1, self.b2, self.eps = kind, lr, b1, b2, eps
        self.vfloor = vfloor
        # per-element step counts for bias correction (Dohare et al.'s AdamGnT): a revived weight restarts its own
        # bias correction instead of sharing the network's step count
        self.per_elem = per_elem
        self.c = [torch.zeros_like(x) for x in self.p] if per_elem else None
        self.rmask = [torch.zeros_like(x, dtype=torch.bool) for x in self.p]   # entries revived at the latest boundary
        self.floor_on = "all"
        self.bc = "both"         # with per_elem: which moment uses the per-element count ("both", "m", or "v")
        self.floor_steps = 0     # >0: the floor on revived weights acts only for this many steps of each task
        self.task_step = 0       # steps since the latest task boundary (the main loop resets it)
        self.log_steps = False; self.step_log = []
        self.m = [torch.zeros_like(x) for x in self.p]
        self.v = [torch.zeros_like(x) for x in self.p]
        self.t1 = 0  # steps since m was last reset (bias correction of m)
        self.t2 = 0  # steps since v was last reset (bias correction of v)

    def reset(self, mode):
        if mode in ("m", "both"):
            self.m = [torch.zeros_like(x) for x in self.p]; self.t1 = 0
        if mode in ("v", "both"):
            self.v = [torch.zeros_like(x) for x in self.p]; self.t2 = 0

    def _rm_of(self, p):
        for q, r in zip(self.p, self.rmask):
            if q is p:
                return r

    def _c_of(self, p):
        for q, c in zip(self.p, self.c):
            if q is p:
                return c

    def zero_entries(self, j, sel, v_to=None):
        """Restart the optimizer state of parameter j at index sel (m = 0; v = 0 or v_to; own step count = 0)."""
        self.m[j][sel] = 0.0
        self.v[j][sel] = 0.0 if v_to is None else v_to
        self.rmask[j][sel] = True
        if self.per_elem:
            self.c[j][sel] = 0.0

    @torch.no_grad()
    def step(self, lr_scale=1.0):
        self.t1 += 1; self.t2 += 1; self.task_step += 1
        sq = n = 0
        lr = self.lr * lr_scale
        for p, m, v in zip(self.p, self.m, self.v):
            g = p.grad
            if self.kind == "sgdm":
                m.mul_(self.b1).add_(g)
                u = lr * m
            else:
                m.mul_(self.b1).add_(g, alpha=1 - self.b1)
                v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
                if self.per_elem:
                    c = self._c_of(p); c.add_(1)
                    c1 = c if self.bc in ("both", "m") else self.t1
                    c2 = c if self.bc in ("both", "v") else self.t2
                    mhat = m / (1 - self.b1 ** c1) if self.b1 > 0 else m
                    vhat = v / (1 - self.b2 ** c2)
                else:
                    mhat = m / (1 - self.b1 ** self.t1) if self.b1 > 0 else m
                    vhat = v / (1 - self.b2 ** self.t2)
                if self.vfloor > 0:
                    fl = torch.maximum(vhat, self.vfloor * vhat.mean())
                    if self.floor_on == "all":
                        vhat = fl
                    elif self.floor_on == "revived" and self.floor_steps and self.task_step >= self.floor_steps:
                        pass
                    else:
                        rm = self._rm_of(p)
                        vhat = torch.where(rm if self.floor_on == "revived" else ~rm, fl, vhat)
                u = lr * mhat / (vhat.sqrt() + self.eps)
            p.sub_(u)
            sq += (u * u).sum().item(); n += u.numel()
            if self.log_steps and self.kind != "sgdm":
                rm = self._rm_of(p)
                if rm.any():
                    self._acc[0] += float(u[rm].abs().sum()); self._acc[1] += int(rm.sum())
                    self._acc[2] += float(u[~rm].abs().sum()); self._acc[3] += int((~rm).sum())
        return math.sqrt(sq / n)


class CBP:
    """Continual backprop (Dohare et al. 2024, generate-and-test) for the two hidden layers of MLP."""

    def __init__(self, model, rho=1e-4, decay=0.99, maturity=100):
        self.mdl, self.rho, self.decay, self.mat = model, rho, decay, maturity
        h = model.l1.out_features
        self.util = [torch.zeros(h), torch.zeros(h)]; self.age = [torch.zeros(h), torch.zeros(h)]; self.acc = [0.0, 0.0]
        self.n_replaced = 0

    @torch.no_grad()
    def update(self, h1, h2, opt):
        m = self.mdl
        for L, (lin, nxt, h, li, ni) in enumerate(((m.l1, m.l2, h1, 0, 2), (m.l2, m.l3, h2, 2, 4))):
            contrib = h.abs().mean(0) * nxt.weight.abs().sum(0)
            self.util[L].mul_(self.decay).add_(contrib, alpha=1 - self.decay)
            self.age[L] += 1
            elig = self.age[L] > self.mat
            self.acc[L] += self.rho * float(elig.sum())
            n = int(self.acc[L])
            if n < 1:
                continue
            self.acc[L] -= n
            u = self.util[L].clone(); u[~elig] = float("inf")
            idx = torch.topk(u, n, largest=False).indices
            fresh = nn.Linear(lin.in_features, lin.out_features)
            lin.weight[idx] = fresh.weight[idx]; lin.bias[idx] = 0.0; nxt.weight[:, idx] = 0.0
            for j, sel in ((li, (idx, slice(None))), (li + 1, (idx,)), (ni, (slice(None), idx))):
                opt.zero_entries(j, sel)
            self.util[L][idx] = 0.0; self.age[L][idx] = 0.0; self.n_replaced += n


@torch.no_grad()
def diagnostics(model, xprobe):
    _, a1, a2 = model(xprobe, feats=True)
    dormant = float(((a1.sum(0) == 0).float().sum() + (a2.sum(0) == 0).float().sum()) / (a1.shape[1] + a2.shape[1]))
    a2 = torch.nan_to_num(a2, nan=0.0, posinf=0.0, neginf=0.0)   # a diverged run records erank 0, not a crash
    s = torch.linalg.svdvals(a2)
    p = s / s.sum().clamp(min=1e-12)
    erank = float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()))
    wnorm = float(torch.sqrt(sum((w * w).sum() for w in model.parameters())))
    return dormant, erank, wnorm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=list(CONDS))
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="randlabel", choices=["randlabel", "permuted"])
    ap.add_argument("--n_tasks", type=int, default=50)
    ap.add_argument("--T", type=int, default=500)
    ap.add_argument("--N", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--live", action="store_true", help="print one line per task (for the demo video) and write to results/exp9/demo")
    a = ap.parse_args()
    global WIDTH
    WIDTH = a.width; torch.set_num_threads(a.threads)
    t0 = time.time()
    kind, b1, reset_mode, wu, *extra = CONDS[a.cond]
    wmode = extra[0] if extra else "none"
    b2 = extra[1] if len(extra) > 1 else 0.999
    eps = extra[2] if len(extra) > 2 else 1e-8
    vfloor = extra[3] if len(extra) > 3 else 0.0
    per_elem = extra[4] if len(extra) > 4 else False
    floor_on = extra[5] if len(extra) > 5 else "all"
    opts = extra[6] if len(extra) > 6 else {}
    z = np.load(DATA); X = torch.from_numpy(z["X"]); Y = torch.from_numpy(z["y"])
    rng = np.random.default_rng(1000 + a.seed)
    torch.manual_seed(a.seed)
    if a.task == "randlabel":
        idx = rng.permutation(60000)[:a.N]
        Xtr = X[idx]
        Xev, evN = Xtr, a.N
    else:
        idx = rng.permutation(60000)[:10000]; Xtr, Ytr = X[idx], Y[idx]
        Xte, Yte = X[60000:62000], Y[60000:62000]
    xprobe = (X[rng.permutation(60000)[:512]])
    model = MLP()
    opt = Opt(model.parameters(), kind, a.lr, b1, b2, eps, vfloor, per_elem)
    cbp = CBP(model) if wmode == "cbp" else None
    opt.floor_on = floor_on; opt.bc = opts.get("bc", "both"); opt.floor_steps = opts.get("fsteps", 0)
    if wmode.startswith("redo"):
        rec_steps = []      # per task: mean |update| on revived entries / on the rest, over the task's first 50 steps
    rec = dict(width=a.width, cond=a.cond, lr=a.lr, seed=a.seed, task=a.task, n_tasks=a.n_tasks, T=a.T,
               final_acc=[], acc_at_25=[], auc=[], dormant=[], erank=[], wnorm=[], upd_rms=[])
    for k in range(a.n_tasks):
        if a.task == "randlabel":
            ytask = torch.from_numpy(rng.integers(0, 10, a.N)).long()
            perm = None
        else:
            perm = torch.from_numpy(rng.permutation(784))
        if k > 0 and reset_mode != "none":
            opt.reset(reset_mode)
        if k > 0 and wmode == "snp":
            # shrink-and-perturb: w <- 0.8 w + 0.1 * (fresh initialization), weights and biases
            fresh = MLP()
            with torch.no_grad():
                for p, q in zip(model.parameters(), fresh.parameters()):
                    p.mul_(0.8).add_(q, alpha=0.1)
        opt.task_step = 0
        if k > 0 and wmode.startswith("redo"):
            opt.rmask = [torch.zeros_like(x, dtype=torch.bool) for x in opt.p]
        if k > 0 and wmode in ("redo", "redo_keep", "redo_vinit"):
            fresh = MLP()
            with torch.no_grad():
                _, a1, a2 = model(xprobe if perm is None else xprobe[:, perm], feats=True)
                for (lin, nxt, act, li, ni) in ((model.l1, model.l2, a1, 0, 2), (model.l2, model.l3, a2, 2, 4)):
                    dead = (act.sum(0) == 0)
                    if dead.any():
                        fl = fresh.l1 if lin is model.l1 else fresh.l2
                        lin.weight[dead] = fl.weight[dead]; lin.bias[dead] = fl.bias[dead]
                        nxt.weight[:, dead] = 0.0
                        for j, sel in ((li, (dead, slice(None))), (li + 1, (dead,)), (ni, (slice(None), dead))):
                            if wmode == "redo":
                                opt.zero_entries(j, sel)
                            elif wmode == "redo_vinit":
                                opt.zero_entries(j, sel, v_to=opt.v[j].mean().item())
                            else:
                                opt.rmask[j][sel] = True
        accs, rms = [], []
        if wmode.startswith("redo"):
            opt.log_steps = True; opt._acc = [0.0, 0, 0.0, 0]
        for s in range(a.T):
            if wmode.startswith("redo") and s == 50:
                acc_ = opt._acc
                rec_steps.append([acc_[0] / max(acc_[1], 1), acc_[2] / max(acc_[3], 1), acc_[1] / 50])
                opt.log_steps = False
            bi = torch.from_numpy(rng.integers(0, len(Xtr), a.batch))
            if a.task == "randlabel":
                xb, yb = Xtr[bi], ytask[bi]
            else:
                xb, yb = Xtr[bi][:, perm], Ytr[bi]
            if cbp is not None:
                logits, h1, h2 = model(xb, feats=True)
            else:
                logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            for p in opt.p:
                p.grad = None
            loss.backward()
            ls = min(1.0, (s + 1) / wu) if (wu and k > 0) else 1.0
            rms.append(opt.step(ls))
            if cbp is not None:
                cbp.update(h1.detach(), h2.detach(), opt)
            if (s + 1) % 25 == 0:
                with torch.no_grad():
                    if a.task == "randlabel":
                        acc = (model(Xtr).argmax(1) == ytask).float().mean().item()
                    else:
                        acc = (model(Xte[:, perm]).argmax(1) == Yte).float().mean().item()
                accs.append(acc)
        rec["final_acc"].append(accs[-1]); rec["acc_at_25"].append(accs[0]); rec["auc"].append(float(np.mean(accs)))
        d, e, w = diagnostics(model, xprobe if perm is None else xprobe[:, perm])
        rec["dormant"].append(d); rec["erank"].append(e); rec["wnorm"].append(w); rec["upd_rms"].append(float(np.mean(rms)))
        if a.live:
            print(f"[{time.time() - t0:7.1f}s] {a.cond} task {k + 1:3d}/{a.n_tasks}  accuracy {accs[-1]:.3f}  dead units {d:.0%}", flush=True)
    rec["seconds"] = time.time() - t0
    if cbp is not None:
        rec["cbp_replaced"] = cbp.n_replaced
    if wmode.startswith("redo"):
        rec["step_revived_vs_rest"] = rec_steps     # [mean |u| revived, mean |u| rest, n revived entries] per task
    out = os.path.join(HERE, "..", "results", "exp9", "demo" if a.live else a.task)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{a.cond}{'' if a.width == 256 else f'_w{a.width}'}_lr{a.lr:g}_s{a.seed}.json"), "w") as f:
        json.dump(rec, f)
    fa = rec["final_acc"]
    print(f"{a.cond} lr={a.lr:g} s={a.seed}: first5={np.mean(fa[:5]):.3f} last5={np.mean(fa[-5:]):.3f} "
          f"dormant_last={rec['dormant'][-1]:.3f} {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
