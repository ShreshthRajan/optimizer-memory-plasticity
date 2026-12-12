"""Figures for the final paper (final/paper/figures/), from saved results only. Sized for a 6.5 in text width with
9 pt text, so figure text is at least 3/4 of the 10 pt body text."""
import glob, json, os
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "paper", "figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "axes.titlesize": 9, "savefig.bbox": "tight"})
INK, BLUE, LBLUE, GREEN, RED, GREY = "#1f2430", "#2f5fa3", "#9db6dc", "#4f8a43", "#c0503d", "#8a8f99"


def load(d):
    R = defaultdict(list)
    for f in glob.glob(os.path.join(RES, "exp9", d, "*.json")):
        r = json.load(open(f)); R[(r["cond"], r["lr"])].append(r)
    return R


def last10(rs):
    return np.array([np.mean(r["final_acc"][-10:]) for r in rs])


# ---------------- Figure 1: the swap and the near-zero entries of v ----------------
S = json.load(open(os.path.join(RES, "transplant_summary.json")))
c17 = defaultdict(list)
for f in glob.glob(os.path.join(RES, "exp17_swap_many_tasks_s*.json")):
    for k, v in json.load(open(f))["cells"].items():
        c17[k] += v
fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.7), gridspec_kw={"width_ratios": [1.35, 1]})
col = {"W_0,S_0": GREEN, "W_0,S_K": BLUE, "W_K,S_0": RED, "W_K,S_K": INK}
lab = {"W_0,S_0": "fresh weights, fresh state", "W_0,S_K": "fresh weights, aged state",
       "W_K,S_0": "aged weights, fresh state", "W_K,S_K": "aged weights, aged state"}
ages = sorted(int(k) for k in S["exp10"])
for n in col:
    ks = [K for K in ages if f"{n}|matched" in S["exp10"][str(K)]]
    m = [S["exp10"][str(K)][f"{n}|matched"][0] for K in ks]; e = [S["exp10"][str(K)][f"{n}|matched"][1] for K in ks]
    ax[0].errorbar(ks, m, yerr=e, marker="o", ms=3, lw=1.3, capsize=2, color=col[n], label=lab[n])
    k17 = [K for K in (1, 2, 3, 5, 8) if f"K{K}|{n}" in c17]
    q = np.array([np.percentile(c17[f"K{K}|{n}"], [25, 75]) for K in k17])
    if len(k17):
        ax[0].fill_between(k17, q[:, 0], q[:, 1], color=col[n], alpha=0.18, lw=0)
ax[0].set_xscale("symlog", linthresh=1); ax[0].set_xticks([0, 1, 2, 3, 5, 8, 30, 60]); ax[0].set_xticklabels([0, 1, 2, 3, 5, 8, 30, 60])
ax[0].axhline(0.1, color=GREY, ls=":", lw=1)
ax[0].set(xlabel="tasks trained before the swap, $K$", ylabel="accuracy on a new task", ylim=(0, 1.03), title="(a) swap of weights and optimizer state")
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.16))
t = json.load(open(os.path.join(RES, "exp12c_targeted_floor_K2.json")))["summary"]
items = [("fresh", "fresh state", GREEN), ("v_only", "aged $v$", RED), ("floor_zeropixel", "floor blank pixels", RED),
         ("floor_deadunit", "floor dead units", BLUE), ("floor_other", "floor other", BLUE), ("floor_all", "floor all", GREEN)]
for i, (k, _, c) in enumerate(items):
    ax[1].errorbar(i, t[k][0], yerr=t[k][1], fmt="o", ms=5, color=c, capsize=3, lw=1.3)
ax[1].set_xticks(range(len(items)), [l for _, l, _ in items], fontsize=9, rotation=40, ha="right", rotation_mode="anchor")
ax[1].set(ylim=(0.88, 0.98), xlim=(-0.5, 5.5), ylabel="accuracy on a new task", title="(b) fresh weights + parts of aged $v$ ($K=2$)")
ax[1].grid(axis="y", color="#e5e2da", lw=0.6)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_swap.pdf")); plt.close(fig)

# ---------------- Figure 2: long run, optimizer vs weight interventions; live-unit law ----------------
A, C = load("randlabel"), load("randlabel_cloudC")
law = json.load(open(os.path.join(RES, "state_law_randlabel.json")))
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw={"width_ratios": [1.5, 1]})
for key, name, c, ls in [(("adam_b0.9", 1e-4), "Adam", RED, "-"), (("adam_b0.9_reset_both_wu", 1e-4), "Adam, state reset each task", RED, "--"),
                         (("sgdm", 3e-3), "SGD with momentum", GREY, "-"), (("adam_b0.9_snp", 3e-4), "shrink-and-perturb", BLUE, "--"),
                         (("adam_b0.9_redo", 1e-3), "ReDo", BLUE, "-")]:
    rs = C[key] if key in C else A[key]
    M = np.array([r["final_acc"] for r in rs]); m = M.mean(0); sd = M.std(0)
    sm = np.convolve(m, np.ones(5) / 5, "valid"); ss = np.convolve(sd, np.ones(5) / 5, "valid"); x = np.arange(len(sm)) + 3
    ax[0].plot(x, sm, ls, color=c, lw=1.4, label=f"{name} ({key[1]:g})"); ax[0].fill_between(x, sm - ss, sm + ss, color=c, alpha=0.12, lw=0)
ax[0].axhline(0.1, color=GREY, ls=":", lw=1)
ax[0].set(xlabel="task", ylabel="end-of-task accuracy", ylim=(0, 1), xlim=(0, 100), title="(a) accuracy over 100 random-label tasks")
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.22), title="method (best learning rate)", title_fontsize=8.5)
names = ["adam_b0.9_redo", "adam_b0.9_snp", "adam_b0.9_reset_m", "adam_b0.9_reset_both", "adam_b0.9_reset_both_wu", "adam_b0.9_vfloor"]
pretty = ["ReDo", "shrink-and-perturb", "reset $m$", "reset $m$ and $v$", "reset + warmup", "floor on $v$"]
r2 = [law["per_arm"][c]["live x lr"] for c in names]
ax[1].barh(range(len(names)), [max(r, 0) for r in r2], color=[LBLUE, LBLUE, BLUE, BLUE, BLUE, BLUE])
for i, r in enumerate(r2):
    ax[1].text(max(r, 0) + 0.02, i, f"{r:.2f}" if r > 0 else "below 0", va="center", fontsize=9)
ax[1].set_yticks(range(len(names)), pretty); ax[1].set(xlim=(0, 1.15), xlabel="held-out $R^2$", title="(b) predicted from live units")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_long_run.pdf")); plt.close(fig)

# ---------------- Figure 3: oversized steps of revived weights, and what happens to revived units ----------------
D = load("randlabel_cloudD")
n = np.arange(1, 51); pred = (1 - 0.9 ** n) / np.sqrt(1 - 0.999 ** n)
meas = {lr: np.median([tt[0] / max(tt[1], 1e-12) for r in D[("adam_b0.9_redo", lr)] for tt in r["step_revived_vs_rest"][1:]]) for lr in (1e-3, 3e-4)}
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.4), gridspec_kw={"width_ratios": [1.1, 1.1, 1.0]})
ax[0].plot(n, pred, color=BLUE, lw=1.6, label="prediction (Eq. 3)")
for lr, ls in ((1e-3, "-."), (3e-4, ":")):
    ax[0].plot([1, 50], [meas[lr]] * 2, ls, color=RED, lw=1.4, label=f"measured, lr {lr:g}")
ax[0].axhline(1, color=GREY, ls=":", lw=1)
ax[0].set(xlabel="steps since revival, $n$", ylabel="step size / normal step", ylim=(0, 9.5), title="(a) revived weights' step size")
ax[0].text(1, 8.3, "prediction (Eq. 3)", color=BLUE, fontsize=9, ha="left", va="bottom")
for lr, dy in ((1e-3, -0.3), (3e-4, 0.95)):
    ax[0].text(50, meas[lr] + dy, f"measured, lr {lr:g}", color=RED, fontsize=8.5, ha="right", va="top" if dy < 0 else "bottom")
arms = [("redo", "ReDo ($v=0$)", RED), ("redo_frev", "ReDo + floor", GREEN), ("redo_bc", "ReDo, fresh-Adam", BLUE)]
bins = np.linspace(-6, 2, 41)
for arm, name, c in arms:
    vals = []
    for f in glob.glob(os.path.join(RES, "exp16", f"{arm}_w256_lr0.001_s*.npz")):
        rr = np.load(f)["revived"]
        if len(rr):
            vals += list(rr[:, 4])          # pre-activation mean 10 steps after revival
    ax[1].hist(np.clip(vals, -6, 2), bins=bins, histtype="step", lw=1.5, color=c, density=True, label=name)
ref = np.concatenate([np.load(f)["ref_0_pmean"] for f in glob.glob(os.path.join(RES, "exp16", "redo_w256_lr0.001_s*.npz"))])
ax[1].hist(ref, bins=bins, color=GREY, alpha=0.35, density=True, label="fresh unit")
ax[1].set(xlabel="mean pre-activation 10 steps after revival\n(values below $-6$ shown at $-6$)", ylabel="density", title="(b) where revived units go")
ax[1].legend(frameon=False, fontsize=9, loc="upper left")
summ = json.load(open(os.path.join(RES, "exp16_summary.json")))
w = 0.38
for j, (width, cc) in enumerate((("w256", BLUE), ("w1024", LBLUE))):
    vals = [summ[f"{a}|{width}|lr0.001"]["dead_again"]["mean"] for a, _, _ in arms]
    ax[2].bar(np.arange(3) + (j - 0.5) * w, vals, w, color=cc, label=f"width {width[1:]}")
ax[2].set_xticks(range(3), ["ReDo", "floor", "fresh\nAdam"], fontsize=9)
ax[2].set(ylabel="fraction dead again", ylim=(0, 1.15), yticks=[0, 0.5, 1], title="(c) re-death within the task")
ax[2].legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_revival.pdf")); plt.close(fig)

# ---------------- Figure 4: one restart rule across networks; ResNet-18 ----------------
RA = load("randlabel_ruleA"); W = load("randlabel_wide1024")
for k, v in RA.items():
    D.setdefault(k, v)
E = defaultdict(list)
for f in glob.glob(os.path.join(RES, "exp15", "*.json")):
    r = json.load(open(f)); E[(r["arm"], r["lr"])].append(r)
nets = [("MLP-256", D, "adam_b0.9_redo", "adam_b0.9_redo_frev0.3"), ("CNN", E, "redo", "redo_frev0.3"),
        ("MLP-1024", W, "adam_b0.9_redo", "adam_b0.9_redo_frev0.3")]
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.4), gridspec_kw={"width_ratios": [1, 1, 0.9]})
for a_, lr in zip(ax[:2], (1e-3, 3e-4)):
    for i, (name, src, a, b) in enumerate(nets):
        for j, (arm, c) in enumerate(((a, BLUE), (b, GREEN))):
            v = last10(src[(arm, lr)])
            a_.errorbar(i + (j - 0.5) * 0.28, v.mean(), yerr=v.std(), fmt="o", ms=4.5, color=c, capsize=3, lw=1.3,
                        label=("ReDo" if j == 0 else "ReDo + floor 0.3 (revived only)") if i == 0 else None)
    a_.set_xticks(range(3), [n_[0].replace("-", "\n") for n_ in nets]); a_.set(ylim=(0.3, 1.03), xlim=(-0.5, 2.5), title=f"({'ab'[lr < 1e-3]}) learning rate {lr:g}")
    a_.grid(axis="y", color="#e5e2da", lw=0.6)
ax[0].set(ylabel="accuracy, last 10 tasks"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="lower center", ncol=2, bbox_to_anchor=(0.36, -0.08))
gn = defaultdict(list)
for f in glob.glob(os.path.join(RES, "exp14_gn", "*.json")):
    r = json.load(open(f))
    if r["arm"] in ("adam", "redo", "redo_frev") and len(r["final_acc"]) >= 29:
        gn[r["arm"]].append(np.mean(r["final_acc"][1:]))
order = [("adam", "Adam", RED), ("redo", "ReDo", BLUE), ("redo_frev", "+floor\n0.1", GREEN)]
for i, (k, _, c) in enumerate(order):
    v = np.array(gn[k]); ax[2].errorbar(i, v.mean(), yerr=v.std(), fmt="o", ms=5, color=c, capsize=3, lw=1.3)
    ax[2].scatter(np.full(len(v), i + 0.18), v, s=8, color=c, alpha=0.6)
ax[2].set_xticks(range(3), [l for _, l, _ in order]); ax[2].set(ylim=(0.75, 1.01), xlim=(-0.5, 2.6), ylabel="mean accuracy, tasks 1-29", title="(c) ResNet-18, CIFAR-100")
ax[2].grid(axis="y", color="#e5e2da", lw=0.6)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_repair.pdf")); plt.close(fig)
print("wrote", sorted(os.listdir(OUT)))
