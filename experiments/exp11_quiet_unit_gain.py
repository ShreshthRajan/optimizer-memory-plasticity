"""Experiment 11: does Adam's second moment amplify updates on quiet units until they die?

Hypothesis (from exp10: plasticity loss is stored in the weights, as dead units, not in the optimizer state).
Adam divides each update by sqrt(v_hat). When a ReLU unit goes quiet on the data, its incoming weights get
little gradient, so their v decays with horizon tau2 = 1/(1 - beta2) and their per-parameter gain
lr / (sqrt(v_hat) + eps) rises. The next gradient those weights see is then applied with an inflated gain,
which can push the unit's pre-activations below zero everywhere: the unit dies. This is a homeostatic gain
rule running away: quiet synapses become more plastic, as in a BCM sliding threshold, but here the extra
plasticity pushes them further into silence.

Part A (observation). Train Adam (lr 1e-3, beta1 0.9, beta2 0.999) on the random-label MNIST stream of exp9.
Every 25 steps record, for each hidden unit, its firing fraction on a fixed probe batch and the median gain of
its incoming weights. Mark a unit as dying at the first check where it is silent on every probe image after
having fired. Compare the gain of dying units in the checks before death with the gain of units that stay alive
at the same time, and with how fast each unit's gradient magnitude falls.

Part B (causal). Same stream, arms that change only the gain on quiet parameters, learning rate held fixed:
  adam        default
  vfloor      v_hat <- max(v_hat, 0.1 * mean of v_hat over that tensor), which caps the gain on quiet weights
              and leaves active weights untouched
  eps1e-4     a larger epsilon (Lyle et al. 2023's fix), which also caps the gain
  b2_0.9      a 10x shorter second-moment horizon, so v tracks the current gradient
  sgdm        SGD with momentum, which has no per-parameter gain (lr tuned in exp9)
Metrics per task: end-of-task accuracy, dormant fraction. 40 tasks x 500 steps, 3 seeds.

Writes results/exp11_results.json and results/fig13_quiet_unit_gain.png.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

from exp9_plasticity_benchmark import MLP, DATA

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8, vfloor=0.0, kind="adam"):
        self.p = list(params); self.lr, self.b1, self.b2, self.eps, self.vfloor, self.kind = lr, b1, b2, eps, vfloor, kind
        self.m = [torch.zeros_like(x) for x in self.p]; self.v = [torch.zeros_like(x) for x in self.p]; self.t = 0

    def vhat(self, i):
        vh = self.v[i] / (1 - self.b2 ** self.t)
        if self.vfloor > 0:
            vh = torch.maximum(vh, self.vfloor * vh.mean())
        return vh

    def gain(self, i):
        return self.lr / (self.vhat(i).sqrt() + self.eps)

    @torch.no_grad()
    def step(self):
        self.t += 1
        for i, p in enumerate(self.p):
            g = p.grad
            if self.kind == "sgdm":
                self.m[i].mul_(self.b1).add_(g); p.sub_(self.lr * self.m[i]); continue
            self.m[i].mul_(self.b1).add_(g, alpha=1 - self.b1)
            self.v[i].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            mh = self.m[i] / (1 - self.b1 ** self.t)
            p.sub_(self.lr * mh / (self.vhat(i).sqrt() + self.eps))


ARMS = {
    "adam": dict(lr=1e-3),
    "vfloor": dict(lr=1e-3, vfloor=0.1),
    "eps1e-4": dict(lr=1e-3, eps=1e-4),
    "b2_0.9": dict(lr=1e-3, b2=0.9),
    "sgdm": dict(lr=3e-2, kind="sgdm"),
}


def run(arm, seed, n_tasks, T, track):
    N, batch = 2000, 128
    z = np.load(DATA); X = torch.from_numpy(z["X"])
    rng = np.random.default_rng(1000 + seed); torch.manual_seed(seed)
    Xtr = X[rng.permutation(60000)[:N]]; xprobe = X[rng.permutation(60000)[:512]]
    model = MLP(); opt = Adam(model.parameters(), **ARMS[arm])
    acc_end, dorm_end, events = [], [], []
    alive_prev = None; hist = []   # per check: (firing frac per unit [512], gain per unit [512], grad rms per unit)
    for k in range(n_tasks):
        y = torch.from_numpy(rng.integers(0, 10, N)).long()
        for s in range(T):
            bi = torch.from_numpy(rng.integers(0, N, batch))
            loss = F.cross_entropy(model(Xtr[bi]), y[bi])
            for p in opt.p:
                p.grad = None
            loss.backward()
            if track and (s + 1) % 25 == 0 and arm != "sgdm":
                with torch.no_grad():
                    _, a1, a2 = model(xprobe, feats=True)
                    fire = torch.cat([(a1 > 0).float().mean(0), (a2 > 0).float().mean(0)])
                    # per-unit median gain of incoming weights (rows of W1 and W2), and incoming grad RMS
                    g1 = opt.gain(0).median(1).values; g2 = opt.gain(2).median(1).values
                    gr1 = opt.p[0].grad.pow(2).mean(1).sqrt(); gr2 = opt.p[2].grad.pow(2).mean(1).sqrt()
                    hist.append((fire.clone(), torch.cat([g1, g2]).clone(), torch.cat([gr1, gr2]).clone()))
                    alive = fire > 0
                    if alive_prev is not None:
                        died = (alive_prev & ~alive).nonzero().flatten().tolist()
                        for u in died:
                            events.append(dict(unit=u, check=len(hist) - 1))
                    alive_prev = alive
            opt.step()
        with torch.no_grad():
            acc_end.append((model(Xtr).argmax(1) == y).float().mean().item())
            _, a1, a2 = model(xprobe, feats=True)
            dorm_end.append(float(((a1.sum(0) == 0).sum() + (a2.sum(0) == 0).sum()) / 512))
    out = dict(arm=arm, seed=seed, acc_end=acc_end, dormant_end=dorm_end)
    if track and hist:
        # For each death at check c, compare the dying unit's gain at checks c-4..c-1 with the median gain of
        # units alive at check c (same time). Ratio > 1 means dying units carried an inflated gain.
        ratios, grad_ratios = [], []
        for e in events:
            c = e["check"]
            if c < 4:
                continue
            alive_c = hist[c][0] > 0
            for lag in range(1, 5):
                fire, gain, grad = hist[c - lag]
                ref = gain[alive_c].median().item(); refg = grad[alive_c].median().item()
                ratios.append((lag, gain[e["unit"]].item() / max(ref, 1e-30)))
                grad_ratios.append((lag, grad[e["unit"]].item() / max(refg, 1e-30)))
        out["n_deaths"] = len(events)
        out["gain_ratio_by_lag"] = {str(l): float(np.median([r for ll, r in ratios if ll == l])) for l in range(1, 5)} if ratios else {}
        out["grad_ratio_by_lag"] = {str(l): float(np.median([r for ll, r in grad_ratios if ll == l])) for l in range(1, 5)} if grad_ratios else {}
        out["frac_gain_above_alive_lag1"] = float(np.mean([r > 1 for ll, r in ratios if ll == 1])) if ratios else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=40)
    ap.add_argument("--T", type=int, default=500)
    a = ap.parse_args()
    t0 = time.time()
    r = run(a.arm, a.seed, a.n_tasks, a.T, track=True)
    os.makedirs(os.path.join(RES, "exp11"), exist_ok=True)
    json.dump(r, open(os.path.join(RES, "exp11", f"{a.arm}_s{a.seed}.json"), "w"))
    print(f"{a.arm} s{a.seed}: acc first5={np.mean(r['acc_end'][:5]):.3f} last5={np.mean(r['acc_end'][-5:]):.3f} "
          f"dormant last={r['dormant_end'][-1]:.3f} deaths={r.get('n_deaths')} gain_ratio={r.get('gain_ratio_by_lag')} "
          f"grad_ratio={r.get('grad_ratio_by_lag')} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
