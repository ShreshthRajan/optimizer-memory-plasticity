"""Figures for the interim report, from saved results only.

figA_two_stages.png  left: exp10 transplant timeline (MLP, matched steps); right: exp12 decomposition at K = 2.
figB_long_run.png    left: end-of-task accuracy over 100 random-label tasks for optimizer-side and weight-side arms;
                     right: held-out prediction of accuracy from live units and learning rate.
"""
import glob, json, os
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
S = json.load(open(os.path.join(RES, "transplant_summary.json")))

# ---------- Figure A ----------
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3))
col = {"W_K,S_K": "#444444", "W_K,S_0": "#c25442", "W_0,S_K": "#3566a8", "W_0,S_0": "#7fa36b"}
lab = {"W_K,S_K": "aged weights + aged state", "W_K,S_0": "aged weights + fresh state",
       "W_0,S_K": "fresh weights + aged state", "W_0,S_0": "fresh weights + fresh state"}
ages = sorted(int(k) for k in S["exp10"])
for n in col:
    ks = [K for K in ages if f"{n}|matched" in S["exp10"][str(K)]]
    m = [S["exp10"][str(K)][f"{n}|matched"][0] for K in ks]; e = [S["exp10"][str(K)][f"{n}|matched"][1] for K in ks]
    ax[0].errorbar(ks, m, yerr=e, marker="o", ms=3.5, capsize=2, color=col[n], label=lab[n])
ax[0].set_xscale("symlog", linthresh=1); ax[0].set_xticks([0, 1, 2, 3, 5, 10, 30, 60]); ax[0].set_xticklabels([0, 1, 2, 3, 5, 10, 30, 60])
ax[0].axhline(0.1, color="0.75", ls=":", lw=1)
ax[0].set(xlabel="tasks trained before the test, K", ylabel="accuracy on a new task (500 steps)")
ax[0].legend(frameon=False, fontsize=7, loc="center left")
K0 = "2"; row = S["exp12"][K0]
show = [("fresh", "fresh\nstate"), ("full", "aged\nm and v"), ("m_only", "aged\nm only"), ("v_only", "aged\nv only"),
        ("v_shuffled", "aged v\nshuffled"), ("v_mean", "aged v\nmean only"), ("v_floored", "aged v\nfloored")]
vals = [row[k][0] for k, _ in show]; errs = [row[k][1] for k, _ in show]
ax[1].bar(range(len(show)), vals, yerr=errs, capsize=2, color=["#7fa36b", "#3566a8", "#8aa6cf", "#3566a8", "#3566a8", "#7fa36b", "#7fa36b"])
ax[1].set_xticks(range(len(show)), [l for _, l in show], fontsize=7)
ax[1].set(ylim=(0.85, 0.99), ylabel="accuracy on a new task (500 steps)")
fig.tight_layout(); fig.savefig(os.path.join(RES, "figA_two_stages.png"), dpi=200)

# ---------- Figure B ----------
runs = defaultdict(list)
for f in glob.glob(os.path.join(RES, "exp9", "randlabel", "*.json")):
    r = json.load(open(f))
    if "redo" not in r["cond"]:          # ReDo arms come from the 5-seed, one-machine set below
        runs[(r["cond"], r["lr"])].append(r)
C = defaultdict(list)                     # ReDo controls and continual backprop: 5 seeds, all on cloud machine C
for f in glob.glob(os.path.join(RES, "exp9", "randlabel_cloudC", "*.json")):
    r = json.load(open(f)); C[(r["cond"], r["lr"])].append(r)
for k in (("adam_b0.9_redo", 1e-3), ("adam_b0.9_redo_vfloor", 1e-3)):
    runs[k] = C[k]
# each arm at its best learning rate by mean end-of-task accuracy over all 100 tasks (analyze_exp9.py)
arms = [("adam_b0.9", 1e-4, "Adam", "#444444", "-"), ("adam_b0.9_reset_both_wu", 1e-4, "Adam, optimizer reset + warmup each task", "#c25442", "-"),
        ("sgdm", 3e-3, "SGD + momentum", "#999999", "-"), ("adam_b0.9_snp", 3e-4, "shrink-and-perturb", "#8aa6cf", "-"),
        ("adam_b0.9_redo", 1e-3, "ReDo (revive dead units)", "#3566a8", "-"),
        ("adam_b0.9_redo_vfloor", 1e-3, "ReDo + floor on v", "#7fa36b", "-")]
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
for c, lr, name, color, ls in arms:
    rs = runs.get((c, lr))
    if not rs:
        continue
    FA = np.array([r["final_acc"] for r in rs]); m = FA.mean(0)
    sm = np.convolve(m, np.ones(5) / 5, mode="valid")
    ax[0].plot(np.arange(len(sm)) + 3, sm, ls, color=color, label=f"{name} (lr {lr:g})", lw=1.4)
ax[0].axhline(0.1, color="0.75", ls=":", lw=1)
ax[0].set(xlabel="task index", ylabel="end-of-task accuracy (random labels)", ylim=(0, 1))
ax[0].legend(frameon=False, fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
law = json.load(open(os.path.join(RES, "state_law_randlabel.json")))
names = [c for c in ("adam_b0.9_redo", "adam_b0.9_snp", "adam_b0.9_reset_m", "adam_b0.9_reset_both", "adam_b0.9_reset_both_wu", "adam_b0.9_vfloor") if c in law["per_arm"]]
r2s = [law["per_arm"][c]["live x lr"] for c in names]
ax[1].barh(range(len(names)), [max(r, 0) for r in r2s], color=["#bbbbbb" if ("snp" in c or "redo" in c) else "#3566a8" for c in names])
for i, r in enumerate(r2s):
    ax[1].text(max(r, 0) + 0.01, i, f"{r:.2f}", va="center", fontsize=7)
ax[1].text(0.25, 0.0, "weight-side: not predicted", fontsize=7, color="0.4", va="center")
pretty = {"adam_b0.9_redo": "ReDo", "adam_b0.9_snp": "shrink-and-\nperturb", "adam_b0.9_reset_m": "reset m", "adam_b0.9_reset_both": "reset both", "adam_b0.9_reset_both_wu": "reset both\n+ warmup",
          "adam_b0.9_vfloor": "floor on v"}
ax[1].set_yticks(range(len(names)), [pretty[c] for c in names], fontsize=7.5)
ax[1].set(xlim=(0, 1.08), xlabel="held-out $R^2$ from live units and lr (negative shown as 0)")
fig.tight_layout(); fig.savefig(os.path.join(RES, "figB_long_run.png"), dpi=200)

# ---------- Figure C: the ReDo repair under controls (a), and at scale (b) ----------
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
ctrl = [("adam_b0.9_redo", "ReDo\n(v = 0)"), ("adam_b0.9_redo_vfloor", "ReDo\n+ floor"), ("adam_b0.9_redo_keepv", "ReDo,\nkeep old v"),
        ("adam_b0.9_redo_bc", "ReDo, own\nbias corr."), ("adam_b0.9_redo_vinit", "ReDo,\nv = mean"), ("adam_b0.9_cbp", "continual\nbackprop")]
w = 0.38
for j, (lr, col) in enumerate(((1e-3, "#3566a8"), (3e-4, "#8aa6cf"))):
    m = [np.mean([np.mean(r["final_acc"][-10:]) for r in C[(c, lr)]]) for c, _ in ctrl]
    e = [np.std([np.mean(r["final_acc"][-10:]) for r in C[(c, lr)]]) for c, _ in ctrl]
    ax[0].bar(np.arange(len(ctrl)) + (j - 0.5) * w, m, w, yerr=e, capsize=2, color=col, label=f"lr {lr:g}")
ax[0].set_xticks(range(len(ctrl)), [l for _, l in ctrl], fontsize=7)
ax[0].set(ylabel="accuracy, last 10 of 100 tasks", ylim=(0, 1.05)); ax[0].legend(frameon=False, fontsize=7, loc="upper right")
R14 = defaultdict(list)
for f in glob.glob(os.path.join(RES, "exp14", "*.json")):
    r = json.load(open(f))
    if r["lr"] == 1e-3:
        R14[(r.get("nobn", False), r["arm"])].append(r)
sty = {"adam": ("#444444", "Adam"), "redo": ("#3566a8", "ReDo"), "redo_vfloor": ("#7fa36b", "ReDo + floor")}
for (nobn, arm), rs in sorted(R14.items()):
    if arm not in sty or (not nobn and arm == "redo_vfloor"):
        continue                       # floor arms with batch norm stopped at task 9; Adam and ReDo carry the panel
    n = min(len(r["final_acc"]) for r in rs)
    acc = np.mean([r["final_acc"][:n] for r in rs], 0)
    ax[1].plot(np.arange(n), acc, "-" if nobn else ":", color=sty[arm][0], lw=1.6 if nobn else 2.2,
               label=f"{sty[arm][1]}, {'no batch norm' if nobn else 'batch norm'}")
ax[1].axhline(0.01, color="0.75", ls=":", lw=1)
ax[1].set(xlabel="task index", ylabel="end-of-task accuracy (CIFAR-100)", ylim=(-0.02, 1.05))
ax[1].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(RES, "figC_redo_repair.png"), dpi=200)

# ---------- Figure 2 of the compressed report: long run (a) + ReDo restart controls (b) ----------
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3))
for c, lr, name, color, ls in arms:
    rs = runs.get((c, lr))
    if not rs:
        continue
    m = np.array([r["final_acc"] for r in rs]).mean(0); sm = np.convolve(m, np.ones(5) / 5, mode="valid")
    ax[0].plot(np.arange(len(sm)) + 3, sm, ls, color=color, label=name, lw=1.4)
ax[0].axhline(0.1, color="0.75", ls=":", lw=1)
ax[0].set(xlabel="task index", ylabel="end-of-task accuracy", ylim=(0, 1))
ax[0].legend(frameon=False, fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
for j, (lr, col) in enumerate(((1e-3, "#3566a8"), (3e-4, "#8aa6cf"))):
    m = [np.mean([np.mean(r["final_acc"][-10:]) for r in C[(c, lr)]]) for c, _ in ctrl]
    e = [np.std([np.mean(r["final_acc"][-10:]) for r in C[(c, lr)]]) for c, _ in ctrl]
    ax[1].bar(np.arange(len(ctrl)) + (j - 0.5) * w, m, w, yerr=e, capsize=2, color=col, label=f"lr {lr:g}")
ax[1].set_xticks(range(len(ctrl)), [l for _, l in ctrl], fontsize=7)
ax[1].set(ylabel="accuracy, last 10 of 100 tasks", ylim=(0, 1.05)); ax[1].legend(frameon=False, fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(RES, "fig2_long_run_and_redo.png"), dpi=200)
print("wrote figA_two_stages.png, figB_long_run.png, figC_redo_repair.png, fig2_long_run_and_redo.png")
