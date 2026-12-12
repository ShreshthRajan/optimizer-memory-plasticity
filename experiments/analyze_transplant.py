"""Summarize exp10 (weights x state transplant) and exp12 (what in the aged state hurts), with a figure.

Prints mean +/- SD over seeds of new-task accuracy after 500 steps for each cell and age, and writes
results/transplant_summary.json and results/fig12_transplant.png.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
summary = {}


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def ms(xs):
    xs = np.array(xs, dtype=float); return float(xs.mean()), float(xs.std()), len(xs)


# exp10: merge the main run (ages 0,10,30,60) and the early-age run (0,1,2,3,5,8), both lr 1e-3
cells10 = {}
for f in ("exp10_results.json", "exp10_results_early_lr1e-3.json"):
    d = load(f)
    if d:
        for k, v in d["cells"].items():
            cells10.setdefault(k, []).extend([r["acc"]["500"] for r in v])
ages10 = sorted({int(k.split("|")[0][1:]) for k in cells10})
names = ["W_K,S_K", "W_K,S_0", "W_0,S_K", "W_0,S_0"]
print("exp10 (lr 1e-3): new-task accuracy after 500 steps, mean +/- SD over seeds [natural | matched]")
summary["exp10"] = {}
for K in ages10:
    row = {}
    for n in names:
        for reg in ("natural", "matched"):
            k = f"K{K}|{n}|{reg}"
            if k in cells10:
                row[f"{n}|{reg}"] = ms(cells10[k])
    summary["exp10"][K] = row
    print(f"  K={K:2d} " + "  ".join(f"{n}: {row[n+'|natural'][0]:.3f}+-{row[n+'|natural'][1]:.3f} | {row[n+'|matched'][0]:.3f}" for n in names if n + "|natural" in row))

# exp12: decomposition on fresh weights, matched steps
cells12 = {}
for f in ("exp12_results.json", "exp12_results_dose.json", "exp12_results_floor.json"):
    d = load(f)
    if d:
        for k, v in d["cells"].items():
            if k.endswith("frac_v_near_zero"):
                cells12.setdefault(k, []).extend(v)
            else:
                cells12.setdefault(k, []).extend([r["acc"]["500"] for r in v])
ages12 = sorted({int(k.split("|")[0][1:]) for k in cells12})
order = ["fresh", "full", "m_only", "v_only", "v_shuffled", "v_alpha0.25", "v_alpha0.5", "v_alpha0.75", "v_mean", "v_floored"]
print("\nexp12 (fresh weights, matched steps): accuracy after 500 steps")
summary["exp12"] = {}
for K in ages12:
    row = {n: ms(cells12[f"K{K}|{n}"]) for n in order if f"K{K}|{n}" in cells12}
    nz = cells12.get(f"K{K}|frac_v_near_zero")
    if nz:
        row["frac_v_near_zero"] = ms(nz)
    summary["exp12"][K] = row
    print(f"  K={K}: " + "  ".join(f"{n}={row[n][0]:.3f}+-{row[n][1]:.3f}(n={row[n][2]})" for n in order if n in row)
          + (f"  near-zero v={row['frac_v_near_zero'][0]:.3f}" if nz else ""))
json.dump(summary, open(os.path.join(RES, "transplant_summary.json"), "w"), indent=1, default=str)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
col = {"W_K,S_K": "#444444", "W_K,S_0": "#c25442", "W_0,S_K": "#3566a8", "W_0,S_0": "#7fa36b"}
lab = {"W_K,S_K": "aged weights, aged state", "W_K,S_0": "aged weights, fresh state",
       "W_0,S_K": "fresh weights, aged state", "W_0,S_0": "fresh weights, fresh state"}
for n in names:
    ks = [K for K in ages10 if f"{n}|matched" in summary["exp10"][K]]
    m = [summary["exp10"][K][f"{n}|matched"][0] for K in ks]; s = [summary["exp10"][K][f"{n}|matched"][1] for K in ks]
    ax[0].errorbar([k + 0.5 for k in ks], m, yerr=s, marker="o", capsize=2, color=col[n], label=lab[n])
ax[0].set(xscale="log", xlabel="tasks trained before the test (K, +0.5 for log axis)", ylabel="new-task accuracy after 500 steps",
          title="Where the deficit lives (equal step sizes)")
ax[0].axhline(0.1, color="0.7", ls=":", lw=1); ax[0].legend(frameon=False, fontsize=8)
show = ["fresh", "full", "m_only", "v_only", "v_shuffled", "v_mean", "v_floored"]
K0 = 2 if 2 in summary["exp12"] else ages12[0]
vals = [summary["exp12"][K0][n][0] for n in show if n in summary["exp12"][K0]]
errs = [summary["exp12"][K0][n][1] for n in show if n in summary["exp12"][K0]]
ax[1].bar(range(len(vals)), vals, yerr=errs, capsize=3, color=["#7fa36b"] + ["#3566a8"] * (len(vals) - 1))
ax[1].set_xticks(range(len(vals)), [n for n in show if n in summary["exp12"][K0]], rotation=25, ha="right")
ax[1].set(ylim=(0.8, 1.0), ylabel="new-task accuracy after 500 steps", title=f"Fresh weights + parts of the state aged {K0} tasks")
fig.tight_layout(); fig.savefig(os.path.join(RES, "fig12_transplant.png"), dpi=150)
print("wrote fig12_transplant.png")
