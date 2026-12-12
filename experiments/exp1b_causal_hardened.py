"""Experiment 1b — HARDENED causal isolation of optimizer state (ICML-grade controls).

Fixes the two things a reviewer would attack in exp1's causal branch:
  (1) PER-STEP update-RMS matching: every condition takes the SAME-size step on every step
      (we normalize each step's full Adam update vector to a shared target RMS). Any remaining
      difference between conditions is therefore DIRECTION of the stored update, not step size.
  (2) OPTIMIZER-STATE TRANSPLANT: at identical frozen weights we compare the model's own stale
      state vs a fresh (zeroed) state vs a stale state harvested from an UNRELATED task
      (cross-task transplant). If matched-stale and cross-task differ at identical weights and
      identical step size, the CONTENT/direction of stored memory is what matters.
Plus GEOMETRY DISSOCIATION: Hessian top eigenvalue (power iteration via HVP) is identical across
conditions at the branch (same weights) and tracked over post-branch steps to show weight-space
geometry is a LAGGING variable, not the cause.

Conditions (all at the SAME cloned weights, per-step-RMS-matched):
  keep        : the model's own stale (m,v)
  reset_m     : zero first moment, keep v
  reset_v     : zero second moment, keep m
  fresh       : zero both (a fresh optimizer on identical weights)
  short_beta  : keep (m,v) but set beta1 -> 0.8 going forward (shorter ONGOING horizon)
  xtask       : transplant a stale (m,v) harvested from training on an UNRELATED teacher

Outputs: results/exp1b_results.json, results/fig_hardened_causal.png
"""
import json, math, os, time
import numpy as np
import torch
from exp1_optmem_cl import RotatingTeacher, MLP, AdamState, grads_of, mse

torch.set_num_threads(max(1, os.cpu_count() // 2))
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def adam_update_vector(st, grads, bias_correct=True):
    """Advance (m,v), return the raw Adam update tensors WITHOUT applying them."""
    st.t += 1
    ups = []
    for i, g in enumerate(grads):
        st.m[i].mul_(st.beta1).add_(g, alpha=1 - st.beta1)
        st.v[i].mul_(st.beta2).addcmul_(g, g, value=1 - st.beta2)
        mhat = st.m[i] / (1 - st.beta1 ** st.t) if bias_correct else st.m[i]
        vhat = st.v[i] / (1 - st.beta2 ** st.t) if bias_correct else st.v[i]
        ups.append(mhat / (vhat.sqrt() + st.eps))
    return ups


def rms(vectors):
    sq = sum((u * u).sum().item() for u in vectors)
    n = sum(u.numel() for u in vectors)
    return math.sqrt(sq / max(1, n))


def apply_normalized(params, ups, target_rms):
    """Apply the update DIRECTION, rescaled so its global RMS == target_rms (per-step matching)."""
    scale = target_rms / (rms(ups) + 1e-12)
    for p, u in zip(params, ups):
        p.data.add_(u, alpha=-scale)


def hessian_top_eig(model, x, y, iters=12, seed=0):
    """Top eigenvalue of the loss Hessian wrt params at current weights (power iteration via HVP)."""
    params = list(model.parameters())
    g = torch.Generator().manual_seed(seed)
    v = [torch.randn(p.shape, generator=g) for p in params]

    def norm(vs):
        n = math.sqrt(sum((vi * vi).sum().item() for vi in vs)) + 1e-12
        return [vi / n for vi in vs]

    v = norm(v)
    eig = 0.0
    for _ in range(iters):
        loss = mse(model, x, y)
        grd = torch.autograd.grad(loss, params, create_graph=True)
        gv = sum((gi * vi).sum() for gi, vi in zip(grd, v))
        Hv = [h.detach() for h in torch.autograd.grad(gv, params, retain_graph=False)]
        eig = sum((hi * vi).sum().item() for hi, vi in zip(Hv, v))
        v = norm(Hv)
    return eig


def harvest_xtask_state(d, hidden, depth, T, warm, batch, lr, beta1, beta2, seed):
    """Train a separate model on an UNRELATED teacher; return its stale (m,v) tensors."""
    torch.manual_seed(5000 + seed)
    gen = torch.Generator().manual_seed(6000 + seed)
    teacher = RotatingTeacher(d, hidden, rot=0.9 * math.pi, device="cpu", seed=777 + seed)
    model = MLP(d, hidden, depth)
    opt = AdamState(beta1, beta2, lr=lr); opt.init(list(model.parameters()))
    for _ in range(warm):
        for _ in range(T):
            opt.step(list(model.parameters()), grads_of(model, mse(model, *teacher.batch(batch, gen))))
        teacher.advance()
    return [mi.clone() for mi in opt.m], [vi.clone() for vi in opt.v]


def run(seeds=range(8), d=20, hidden=64, depth=2, rot=0.5 * math.pi, warm=12, T=100,
        probe=40, batch=64, lr=3e-3, beta1=0.98, beta2=0.999, short=0.8, geom_every=8):
    conds = ["keep", "reset_m", "reset_v", "fresh", "short_beta", "xtask"]
    curves = {c: [] for c in conds}
    hess = {c: [] for c in conds}
    aligns = {c: [] for c in conds}
    target_rms = None
    for seed in seeds:
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(2000 + seed)
        teacher = RotatingTeacher(d, hidden, rot, "cpu", seed=seed)
        model = MLP(d, hidden, depth)
        opt = AdamState(beta1, beta2, lr=lr); opt.init(list(model.parameters()))
        for _ in range(warm):
            for _ in range(T):
                opt.step(list(model.parameters()), grads_of(model, mse(model, *teacher.batch(batch, gen))))
            teacher.advance()
        w_snap = [p.detach().clone() for p in model.parameters()]
        state_snap = opt.clone()
        xm, xv = harvest_xtask_state(d, hidden, depth, T, warm, batch, lr, beta1, beta2, seed)
        xb, yb = teacher.batch(512, gen)        # fixed eval batch for the new task
        # set target step RMS once = natural APPLIED step RMS of 'keep' (= lr * raw update RMS),
        # shared across all conditions/seeds so every step is the same size; only direction differs.
        if target_rms is None:
            st0 = state_snap.clone()
            target_rms = lr * rms(adam_update_vector(st0, grads_of_from_weights(d, hidden, depth, w_snap, xb, yb)))
        for c in conds:
            m2 = MLP(d, hidden, depth)
            for p, w in zip(m2.parameters(), w_snap):
                p.data.copy_(w)
            st = state_snap.clone()
            if c == "reset_m":
                st.m = [torch.zeros_like(mi) for mi in st.m]; st.t = 0
            elif c == "reset_v":
                st.v = [torch.zeros_like(vi) for vi in st.v]; st.t = 0
            elif c == "fresh":
                st.init(list(m2.parameters()))
            elif c == "short_beta":
                st.beta1 = short
            elif c == "xtask":
                st.m = [mi.clone() for mi in xm]; st.v = [vi.clone() for vi in xv]
            g0 = grads_of(m2, mse(m2, xb, yb))
            aligns[c].append(st.alignment(g0))
            curve, hcurve = [], []
            h0 = hessian_top_eig(m2, xb, yb, seed=seed)     # identical across conds at t=0
            hcurve.append(h0)
            gen2 = torch.Generator().manual_seed(9000 + seed)
            for s in range(probe):
                ups = adam_update_vector(st, grads_of(m2, mse(m2, *teacher.batch(batch, gen2))))
                apply_normalized(list(m2.parameters()), ups, target_rms)
                curve.append(mse(m2, xb, yb).item())
                if (s + 1) % geom_every == 0:
                    hcurve.append(hessian_top_eig(m2, xb, yb, seed=seed))
            curves[c].append(curve)
            hess[c].append(hcurve)
    out = {}
    for c in conds:
        cur = np.array(curves[c]); hc = np.array(hess[c])
        out[c] = dict(loss_mean=cur.mean(0).tolist(), loss_sd=cur.std(0).tolist(),
                      hess_mean=hc.mean(0).tolist(), hess_sd=hc.std(0).tolist(),
                      align=float(np.mean(aligns[c])), align_sd=float(np.std(aligns[c])),
                      final_loss=float(cur.mean(0)[-1]), final_loss_sem=float(cur.std(0)[-1] / math.sqrt(len(cur))))
    out["_meta"] = dict(target_rms=target_rms, n_seeds=len(list(seeds)), T=T, beta1=beta1,
                        geom_every=geom_every, probe=probe)
    return out


def grads_of_from_weights(d, hidden, depth, w_snap, xb, yb):
    m = MLP(d, hidden, depth)
    for p, w in zip(m.parameters(), w_snap):
        p.data.copy_(w)
    return grads_of(m, mse(m, xb, yb))


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = [c for c in out if not c.startswith("_")]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for c in conds:
        m = np.array(out[c]["loss_mean"]); sd = np.array(out[c]["loss_sd"])
        xs = np.arange(len(m))
        ax[0].plot(xs, m, label=c); ax[0].fill_between(xs, m - sd, m + sd, alpha=0.12)
    ax[0].set(xlabel="steps after boundary (frozen weights, PER-STEP RMS-matched)",
              ylabel="new-task loss", title="A  Causal: direction of stored state only")
    ax[0].legend(frameon=False, fontsize=8)
    # final loss bar (lower = more plastic) with SEM
    fl = [out[c]["final_loss"] for c in conds]; fe = [out[c]["final_loss_sem"] for c in conds]
    ax[1].bar(range(len(conds)), fl, yerr=fe, capsize=3, color="#3566a8")
    ax[1].set_xticks(range(len(conds)), conds, rotation=30, ha="right")
    ax[1].set(ylabel="final new-task loss (lower=more plastic)", title="B  Final loss (SEM, 8 seeds)")
    # Hessian top-eig divergence
    ge = out["_meta"]["geom_every"]
    for c in conds:
        h = np.array(out[c]["hess_mean"]); xs = [0] + [ (i+1)*ge for i in range(len(h)-1) ]
        ax[2].plot(xs, h, label=c, marker="o", ms=3)
    ax[2].set(xlabel="steps after boundary", ylabel="Hessian top eigenvalue",
              title="C  Geometry is identical at t=0, diverges later")
    ax[2].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig_hardened_causal.png"), dpi=150)
    print("wrote results/fig_hardened_causal.png")


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    t0 = time.time()
    out = run(seeds=range(2), warm=4, probe=12) if a.quick else run(seeds=range(8))
    with open(os.path.join(RESULTS, "exp1b_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("--- final new-task loss (lower=more plastic) + alignment ---")
    for c in [k for k in out if not k.startswith("_")]:
        print(f"{c:11s} final={out[c]['final_loss']:.4f}+-{out[c]['final_loss_sem']:.4f} "
              f"align={out[c]['align']:+.3f}+-{out[c]['align_sd']:.3f}")
    figure(out)
    print(f"done in {time.time()-t0:.1f}s  target_rms={out['_meta']['target_rms']:.4g}")


if __name__ == "__main__":
    main()
