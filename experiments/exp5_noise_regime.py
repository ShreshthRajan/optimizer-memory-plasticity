"""Experiment 5 — the tradeoff hunt: does a NOISE-dominated regime give optimizer memory a
plasticity-stability tradeoff that an adaptive rule can exploit?

Rationale (Sahu et al. 2026 noise-vs-drift; momentum = EMA variance reduction):
  - DRIFT-dominated (clean, fast task changes): stale long memory hurts -> SHORT memory wins (exp4 result).
  - NOISE-dominated (high gradient noise, stable task): long memory averages out noise -> LONG memory wins.
  A stream mixing LONG stable phases with SHORT rapid changes under HIGH noise therefore has NO optimal fixed
  beta1: short wins transitions, long wins stable phases. An optimizer that adapts its own memory horizon
  (short on detected shift, long when stable) should then beat EVERY fixed beta1 and the oracle reset.

Teacher-student regression; training targets carry label noise (sigma) and use small batches (more gradient
noise); quality is measured as CLEAN test MSE vs the true teacher (no noise), i.e. did it learn the signal.

Part A: establish the two sides of the tradeoff — best fixed beta1 vs noise level, in a single STABLE task.
Part B: the payoff — variable-duration stream under high noise; fixed beta1 {0.5,0.9,0.99} vs oracle reset
        vs AdaMem; report plasticity, stable-phase quality, and OVERALL clean MSE. Honest: AdaMem only
        "wins" if it beats every fixed beta1 on overall; otherwise report that plainly.
"""
import argparse, json, math, os, time
import numpy as np
import torch
from exp1_optmem_cl import RotatingTeacher, MLP, mse
from exp4_adamem import Adam

torch.set_num_threads(max(1, os.cpu_count() // 2))
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def grads(model, loss):
    return [g.detach() for g in torch.autograd.grad(loss, list(model.parameters()))]


def noisy_batch(teacher, n, gen, sigma):
    x, y = teacher.batch(n, gen)
    if sigma > 0:
        y = y + sigma * torch.randn(y.shape, generator=gen)
    return x, y


def clean_mse(model, teacher, gen, n=1024):
    x, y = teacher.batch(n, gen)          # clean targets, large batch
    with torch.no_grad():
        return mse(model, x, y).item()


# ---------------- Part A: best fixed beta1 vs noise ----------------
def stable_final_mse(beta1, sigma, batch, steps, seed, d=20, hidden=64, lr=3e-3):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(100 + seed)
    teacher = RotatingTeacher(d, hidden, seed=seed)
    model = MLP(d, hidden)
    opt = Adam(model.parameters(), lr=lr, beta1=beta1)
    for _ in range(steps):
        xb, yb = noisy_batch(teacher, batch, gen, sigma)
        opt.step(grads(model, mse(model, xb, yb)))
    return clean_mse(model, teacher, gen)


def part_a(seeds=range(5)):
    betas = [0.5, 0.8, 0.9, 0.95, 0.99]
    sigmas = [0.0, 0.3, 1.0]
    out = {}
    for sg in sigmas:
        row = {}
        for b in betas:
            vals = [stable_final_mse(b, sg, batch=8, steps=600, seed=s) for s in seeds]
            row[b] = (float(np.mean(vals)), float(np.std(vals)))
        best = min(row, key=lambda b: row[b][0])
        out[sg] = dict(row=row, best_beta1=best)
        print(f"  sigma={sg}: best beta1={best}  " +
              " ".join(f"{b}:{row[b][0]:.3f}" for b in betas))
    return out


# ---------------- Part B: variable-duration stream under high noise ----------------
def run_stream(method, durations, sigma, *, d=20, hidden=64, batch=8, lr=3e-3, probe=10,
               seed=0, b1_min=0.5, b1_max=0.99, k=8.0, ema=0.9, long_thresh=120):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(200 + seed)
    teacher = RotatingTeacher(d, hidden, rot=0.5 * math.pi, seed=seed)
    model = MLP(d, hidden)
    fixed = {"adam0.5": 0.5, "adam0.9": 0.9, "adam0.99": 0.99}
    opt = Adam(model.parameters(), lr=lr, beta1=fixed.get(method, 0.9))
    plast, stable_end, clean_curve, rms_log, b1_log = [], [], [], [], []
    cos_ema = 1.0                                     # smoothed stability signal (denoises the detector)
    since_shift = 10 ** 6                             # steps since last detected shift (for adamem2)
    grow_h = 40.0                                     # horizon over which memory regrows after a shift
    for ti, T in enumerate(durations):
        if ti > 0:
            teacher.advance()                       # task change (hidden boundary)
            if method == "oracle_reset":
                opt.reset_m()
        c0_switch = clean_mse(model, teacher, gen)
        for s in range(T):
            xb, yb = noisy_batch(teacher, batch, gen, sigma)
            g = grads(model, mse(model, xb, yb))
            if method in ("adamem", "adamem2"):
                cos = opt.grad_momentum_cos(g) if opt.t > 0 else 1.0
                cos_ema = ema * cos_ema + (1 - ema) * cos        # EMA: stable->high, post-shift->dips
                if method == "adamem":
                    b1_t = b1_min + (b1_max - b1_min) / (1 + math.exp(-k * cos_ema))
                else:                                            # adamem2: grow memory with time-since-shift
                    if cos_ema < 0.0:                            # smoothed shift signal -> restart the clock
                        since_shift = 0
                    since_shift += 1
                    b1_t = b1_max - (b1_max - b1_min) * math.exp(-since_shift / grow_h)
                b1_log.append(b1_t)
                rms_log.append(opt.step(g, beta1=b1_t))
            else:
                rms_log.append(opt.step(g))
            if ti > 0 and s == probe - 1:
                plast.append(c0_switch - clean_mse(model, teacher, gen))     # drop = adaptation
            if (s + 1) % 10 == 0:
                clean_curve.append(clean_mse(model, teacher, gen))
        if T >= long_thresh:
            stable_end.append(clean_mse(model, teacher, gen))               # quality at end of a LONG task
    return dict(plasticity=float(np.mean(plast)),
                stable_end_mse=float(np.mean(stable_end)) if stable_end else float("nan"),
                overall_mse=float(np.mean(clean_curve)),
                mean_update_rms=float(np.mean(rms_log)),
                mean_b1=float(np.mean(b1_log)) if b1_log else fixed.get(method, 0.9))


def part_b(sigma, seeds=range(5), quick=False):
    base = [200, 30, 30, 200, 30, 200, 30, 30, 200, 30]
    durations = base[:4] if quick else base
    methods = ["adam0.5", "adam0.9", "adam0.99", "oracle_reset", "adamem", "adamem2"]
    out = {}
    for m in methods:
        rows = [run_stream(m, durations, sigma, seed=s) for s in seeds]
        agg = {kk: float(np.nanmean([r[kk] for r in rows])) for kk in rows[0]}
        sd = {kk + "_sd": float(np.nanstd([r[kk] for r in rows])) for kk in rows[0]}
        out[m] = {**agg, **sd}
        print(f"  {m:14s} plast={agg['plasticity']:+.3f} stable_end={agg['stable_end_mse']:.3f} "
              f"overall={agg['overall_mse']:.3f} rms={agg['mean_update_rms']:.4g} b1={agg['mean_b1']:.3f}")
    out["_meta"] = dict(sigma=sigma, durations=durations, n_seeds=len(list(seeds)))
    return out


def make_fig(a_out, b_out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    # A: final clean MSE vs beta1 for each sigma (best beta1 shifts up with noise)
    for sg, dd in a_out.items():
        betas = sorted(dd["row"].keys())
        ax[0].plot(betas, [dd["row"][b][0] for b in betas], marker="o", label=f"σ={sg}")
    ax[0].set(xlabel=r"$\beta_1$ (memory)", ylabel="clean test MSE (stable task)",
              title="A  Noise shifts the optimal memory UP", yscale="log")
    ax[0].legend(frameon=False)
    # B: overall clean MSE bar (lower=better)
    methods = [m for m in b_out if not m.startswith("_")]
    ov = [b_out[m]["overall_mse"] for m in methods]; ove = [b_out[m]["overall_mse_sd"] for m in methods]
    ax[1].bar(range(len(methods)), ov, yerr=ove, capsize=3, color="#3566a8")
    ax[1].set_xticks(range(len(methods)), methods, rotation=30, ha="right")
    ax[1].set(ylabel="overall clean MSE (lower=better)",
              title=f"B  Stream @ σ={b_out['_meta']['sigma']}: overall quality")
    # C: plasticity vs stable-phase quality tradeoff
    for m in methods:
        ax[2].errorbar(b_out[m]["stable_end_mse"], b_out[m]["plasticity"],
                       xerr=b_out[m]["stable_end_mse_sd"], yerr=b_out[m]["plasticity_sd"],
                       marker="o", capsize=2)
        ax[2].annotate(m, (b_out[m]["stable_end_mse"], b_out[m]["plasticity"]),
                       xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax[2].set(xlabel="stable-phase clean MSE (lower=better)", ylabel="plasticity (clean-MSE drop)",
              title="C  Transition vs stable-phase tradeoff")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig8_noise_regime.png"), dpi=150)
    print("wrote results/fig8_noise_regime.png")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    t0 = time.time()
    seeds = range(2) if a.quick else range(5)
    print("[Part A] best fixed beta1 vs noise (stable task)")
    a_out = {sg: d for sg, d in part_a(seeds=seeds).items()} if not a.quick else part_a(seeds=range(2))
    print("[Part B] variable-duration stream @ high noise (sigma=1.0)")
    b_out = part_b(1.0, seeds=seeds, quick=a.quick)
    res = {"part_a": {str(k): v for k, v in a_out.items()}, "part_b": b_out}
    with open(os.path.join(RESULTS, "exp5_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    make_fig(a_out, b_out)
    print(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
