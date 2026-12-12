"""Summarize exp9: best learning rate per condition, plasticity over tasks, diagnostics, figure.

For each condition, the learning rate is chosen by the mean end-of-task accuracy over all tasks,
averaged over seeds. Reported per condition at that learning rate: end-of-task accuracy on tasks
1-10 and 91-100 (mean +/- SD over seeds), the drop between them (loss of plasticity), the early
accuracy 25 steps into each task (the old "speed" metric), dormant-unit fraction, and update RMS.
"""
import glob, json, os, sys
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
task = sys.argv[1] if len(sys.argv) > 1 else "randlabel"
D = os.path.join(HERE, "..", "results", "exp9", task)
runs = defaultdict(list)
for f in glob.glob(os.path.join(D, "*.json")):
    r = json.load(open(f))
    runs[(r["cond"], r["lr"])].append(r)

ORDER = ["adam_b0", "adam_b0.5", "adam_b0.9", "adam_b0.99", "adam_b0.9_reset_m", "adam_b0.9_reset_v",
         "adam_b0.9_reset_both", "adam_b0.9_reset_both_wu", "sgdm", "adam_b0.9_snp", "adam_b0.9_snp_reset_both"]
summary = {}
print(f"{'condition':26s} {'lr':>7s} {'n':>2s} {'all':>6s} {'first10':>13s} {'last10':>13s} {'drop':>6s} {'@25 last10':>10s} {'dormant':>8s} {'updRMS':>8s}")
for c in ORDER:
    cands = {lr: rs for (cc, lr), rs in runs.items() if cc == c}
    if not cands:
        continue
    score = {lr: np.mean([np.mean(r["final_acc"]) for r in rs]) for lr, rs in cands.items()}
    lr = max(score, key=score.get)
    rs = cands[lr]
    FA = np.array([r["final_acc"] for r in rs])
    E25 = np.array([r["acc_at_25"] for r in rs])
    first = FA[:, :10].mean(1); last = FA[:, -10:].mean(1)
    dorm = np.array([r["dormant"][-1] for r in rs]); rms = np.array([np.mean(r["upd_rms"]) for r in rs])
    summary[c] = dict(lr=lr, n=len(rs), all=float(FA.mean()), first10=float(first.mean()), first10_sd=float(first.std()),
                      last10=float(last.mean()), last10_sd=float(last.std()), drop=float((first - last).mean()),
                      at25_last10=float(E25[:, -10:].mean()), dormant_last=float(dorm.mean()), upd_rms=float(rms.mean()),
                      lr_scores={str(k): float(v) for k, v in sorted(score.items())},
                      curve=FA.mean(0).tolist(), dormant_curve=np.mean([r["dormant"] for r in rs], 0).tolist())
    s = summary[c]
    print(f"{c:26s} {lr:7.0e} {len(rs):2d} {s['all']:6.3f} {s['first10']:.3f}+-{s['first10_sd']:.3f} "
          f"{s['last10']:.3f}+-{s['last10_sd']:.3f} {s['drop']:+6.3f} {s['at25_last10']:10.3f} {s['dormant_last']:8.3f} {s['upd_rms']:8.2e}")
print("\nlr scores (mean end-of-task acc over all tasks):")
for c in ORDER:
    if c in summary:
        print(f"  {c:26s} " + "  ".join(f"{k}:{v:.3f}" for k, v in summary[c]["lr_scores"].items()))
json.dump(summary, open(os.path.join(HERE, "..", "results", f"exp9_{task}_summary.json"), "w"), indent=1)

# Path length: does cumulative update size predict long-run plasticity loss across every arm and lr?
NPARAM = 784 * 256 + 256 + 256 * 256 + 256 + 256 * 10 + 10
pts = []
for (c, lr), rs in runs.items():
    for r in rs:
        T = r["T"]
        step_norm = np.array(r["upd_rms"]) * np.sqrt(NPARAM)          # per-step update L2 norm, task mean
        path = np.cumsum(step_norm * T)                               # cumulative distance travelled
        pts.append(dict(cond=c, lr=lr, path=path.tolist(), acc=r["final_acc"], wnorm=r["wnorm"], dormant=r["dormant"]))
x = np.concatenate([np.log10(np.array(p["path"])) for p in pts]); y = np.concatenate([p["acc"] for p in pts])
k = np.argsort(x); xs, ys = x[k], y[k]
bins = np.linspace(xs.min(), xs.max(), 25); idx = np.digitize(xs, bins)
resid = np.concatenate([ys[idx == i] - ys[idx == i].mean() for i in np.unique(idx)])
print(f"\npath-length collapse: var(acc)={ys.var():.4f}, var(acc | path bin)={resid.var():.4f}, "
      f"explained={1 - resid.var() / ys.var():.3f} over {len(pts)} runs")
tk = np.concatenate([np.arange(len(p["acc"])) for p in pts])[k]
bins_t = np.linspace(0, tk.max() + 1, 25); it = np.digitize(tk, bins_t)
rt = np.concatenate([ys[it == i] - ys[it == i].mean() for i in np.unique(it)])
print(f"task-index baseline: explained={1 - rt.var() / ys.var():.3f}")
json.dump(dict(explained_by_path=float(1 - resid.var() / ys.var()), explained_by_task=float(1 - rt.var() / ys.var())),
          open(os.path.join(HERE, "..", "results", f"exp9_{task}_pathlength.json"), "w"))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig2, axp = plt.subplots(1, 2, figsize=(12, 4.2))
cols = {c: plt.cm.tab10(i % 10) for i, c in enumerate(ORDER + ["adam_b0.9_snp", "adam_b0.9_snp_reset_both"])}
for p in pts:
    axp[0].plot(np.arange(len(p["acc"])), p["acc"], color=cols.get(p["cond"], "k"), alpha=0.3, lw=0.7)
    axp[1].plot(p["path"], p["acc"], color=cols.get(p["cond"], "k"), alpha=0.3, lw=0.7)
axp[0].set(xlabel="task index", ylabel="end-of-task accuracy", title="Every run, against task index")
axp[1].set(xlabel="cumulative update distance (L2)", ylabel="end-of-task accuracy", xscale="log",
           title="Every run, against distance travelled")
for c in cols:
    axp[1].plot([], [], color=cols[c], label=c)
axp[1].legend(frameon=False, fontsize=6)
fig2.tight_layout(); fig2.savefig(os.path.join(HERE, "..", "results", f"fig11_exp9_{task}_pathlength.png"), dpi=150)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
def smooth(y, w=5):
    y = np.asarray(y); return np.convolve(y, np.ones(w) / w, mode="valid")
for c in ORDER:
    if c not in summary:
        continue
    s = summary[c]; ls = "--" if "reset" in c else "-"
    ax[0].plot(np.arange(len(smooth(s["curve"]))) + 3, smooth(s["curve"]), ls, label=f"{c} (lr {s['lr']:g})")
    ax[1].plot(s["dormant_curve"], ls, label=c)
ax[0].set(xlabel="task index", ylabel="end-of-task accuracy" + (" (train, random labels)" if task == "randlabel" else " (test)"),
          title="Plasticity over tasks, best LR per condition")
ax[0].legend(frameon=False, fontsize=7)
ax[1].set(xlabel="task index", ylabel="fraction of dormant ReLU units", title="Dormant units")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "..", "results", f"fig10_exp9_{task}.png"), dpi=150)
print("wrote fig")
