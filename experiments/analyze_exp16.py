"""Summarize exp16 (neuron life cycle) and exp17 (swap over many tasks). Writes results/exp16_summary.json and
results/exp17_summary.json and figures results/fig16_lifecycle.png, results/fig17_swap_tasks.png."""
import glob, json, os
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
COL = ["task", "layer", "unit"] + [f"{q}_{t}" for t in (10, 50, 500) for q in ("fire", "pmean", "pstd", "wnorm", "vmean")] + ["ratio_1_10", "ratio_11_50", "ratio_51_500", "dead_again"]


def q(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return dict(n=int(len(x)), median=float(np.median(x)) if len(x) else None, q25=float(np.percentile(x, 25)) if len(x) else None,
                q75=float(np.percentile(x, 75)) if len(x) else None, mean=float(np.mean(x)) if len(x) else None)


summ = {}; groups = defaultdict(lambda: defaultdict(list))
for f in sorted(glob.glob(os.path.join(RES, "exp16", "*.npz"))):
    name = os.path.basename(f)[:-4]; arm, w, lr, s = name.split("_")[0], *name.split("_")[-3:]
    for pre in ("redo_frev", "redo_bc_m", "redo_bc_v", "redo_bc"):
        if name.startswith(pre + "_"):
            arm = pre; break
    key = f"{arm}|{w}|{lr}"; d = np.load(f); g = groups[key]
    for L in (0, 1):
        for stat in ("fire", "pmean", "wnorm", "vmean"):
            g[f"fresh_{stat}"] += list(d[f"ref_{L}_{stat}"])
        dead = d[f"end_{L}_dead"].astype(bool)          # tasks x units
        for stat in ("fire", "pmean", "wnorm", "vmean"):
            arr = d[f"end_{L}_{stat}"]
            g[f"alive_{stat}"] += list(arr[~dead]); g[f"dead_{stat}"] += list(arr[dead])
            # units alive at task k that are dead at task k+1: their state just before dying
            dying = (~dead[:-1]) & dead[1:]
            g[f"dying_{stat}"] += list(arr[:-1][dying])
    r = d["revived"]
    if len(r):
        R = {c: r[:, i] for i, c in enumerate(COL)}
        for t in (10, 50, 500):
            for stat in ("fire", "pmean", "wnorm", "vmean"):
                g[f"revived{t}_{stat}"] += list(R[f"{stat}_{t}"])
        for c in ("ratio_1_10", "ratio_11_50", "ratio_51_500", "dead_again"):
            g[c] += list(R[c])
    g["acc_last10"].append(float(np.mean(d["acc_end"][-10:])))
for key, g in groups.items():
    summ[key] = {k: q(v) for k, v in g.items()}
json.dump(summ, open(os.path.join(RES, "exp16_summary.json"), "w"), indent=1)
for key in sorted(summ):
    s = summ[key]
    line = f"{key:28s} acc10={s['acc_last10']['mean']:.3f}"
    for k in ("fresh_fire", "alive_fire", "dying_fire", "revived10_fire", "revived500_fire"):
        if k in s and s[k]["n"]:
            line += f" {k}={s[k]['median']:.2f}"
    for k in ("ratio_1_10", "ratio_11_50", "ratio_51_500", "dead_again"):
        if k in s and s[k]["n"]:
            line += f" {k}={s[k]['median'] if k != 'dead_again' else s[k]['mean']:.2f}"
    print(line)

# exp17: swap over many tasks
cells = defaultdict(list)
for f in glob.glob(os.path.join(RES, "exp17_swap_many_tasks_s*.json")):
    for k, v in json.load(open(f))["cells"].items():
        cells[k] += v
if cells:
    s17 = {k: q(v) for k, v in cells.items()}
    json.dump(s17, open(os.path.join(RES, "exp17_summary.json"), "w"), indent=1)
    ages = sorted({int(k.split("|")[0][1:]) for k in cells})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n, c, lab in (("W_0,S_0", "#4f8a43", "new weights + new memory"), ("W_0,S_K", "#2f5fa3", "new weights + old memory"),
                      ("W_K,S_0", "#c0503d", "old weights + new memory"), ("W_K,S_K", "#1f2430", "old weights + old memory")):
        data = [cells[f"K{K}|{n}"] for K in ages]
        pos = np.arange(len(ages)) + {"W_0,S_0": -0.3, "W_0,S_K": -0.1, "W_K,S_0": 0.1, "W_K,S_K": 0.3}[n]
        bp = ax.boxplot(data, positions=pos, widths=0.16, patch_artist=True, showfliers=False)
        for b in bp["boxes"]:
            b.set_facecolor(c); b.set_alpha(0.7)
        ax.plot([], [], color=c, lw=8, alpha=0.7, label=lab)
    ax.set_xticks(range(len(ages)), ages); ax.set(xlabel="tasks before the swap", ylabel="accuracy on a new task")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(RES, "fig17_swap_tasks.png"), dpi=200)
    for K in ages:
        print(f"K={K} " + " ".join(f"{n}={s17[f'K{K}|{n}']['median']:.3f}[{s17[f'K{K}|{n}']['q25']:.3f},{s17[f'K{K}|{n}']['q75']:.3f}]" for n in ("W_0,S_0", "W_0,S_K", "W_K,S_0", "W_K,S_K")))
