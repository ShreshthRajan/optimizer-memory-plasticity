"""Slide-sized single-panel figures for the Dec 7 talk, from saved results only (results/slides/)."""
import glob, json, os
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results"); OUT = os.path.join(RES, "slides", "v2")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 24, "legend.fontsize": 22, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.2,
                     "font.family": "DejaVu Sans"})
INK, BLUE, GREEN, RED, GREY = "#1f2430", "#2f5fa3", "#4f8a43", "#c0503d", "#8a8f99"
S = json.load(open(os.path.join(RES, "transplant_summary.json")))

def load(d):
    R = defaultdict(list)
    for f in glob.glob(os.path.join(RES, "exp9", d, "*.json")):
        r = json.load(open(f)); R[(r["cond"], r["lr"])].append(r)
    return R
A, C = load("randlabel"), load("randlabel_cloudC")

def curve(rs):
    m = np.array([r["final_acc"] for r in rs]).mean(0); return np.arange(len(m) - 4) + 3, np.convolve(m, np.ones(5) / 5, "valid")

# 1. the problem: plain Adam loses the ability to learn
fig, ax = plt.subplots(figsize=(10, 5.6))
x, y = curve(A[("adam_b0.9", 1e-4)]); ax.plot(x, y, color=RED, lw=3)
ax.axhline(0.1, color=GREY, ls=":", lw=1.5); ax.text(2, 0.03, "chance level", color=GREY, ha="left", fontsize=22)
ax.set(xlabel="task number", ylabel="end-of-task accuracy", ylim=(0, 1), xlim=(0, 100))
ax.text(98, 0.9, "Adam, learning rate 0.0001 (its best)", ha="right", fontsize=21, color=RED)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s1_adam_collapse.png"), dpi=200); plt.close(fig)

# 2. transplant timeline
fig, ax = plt.subplots(figsize=(15, 6.5))
col = {"W_K,S_K": INK, "W_K,S_0": RED, "W_0,S_K": BLUE, "W_0,S_0": GREEN}
lab = {"W_K,S_K": "old weights + old memory", "W_K,S_0": "old weights + new memory", "W_0,S_K": "new weights + old memory",
       "W_0,S_0": "new weights + new memory"}
ages = sorted(int(k) for k in S["exp10"])
for n in ["W_0,S_0", "W_0,S_K", "W_K,S_0", "W_K,S_K"]:
    ks = [K for K in ages if f"{n}|matched" in S["exp10"][str(K)]]
    ax.plot(ks, [S["exp10"][str(K)][f"{n}|matched"][0] for K in ks], "o-", ms=6, lw=2.6, color=col[n], label=lab[n])
ax.set_xscale("symlog", linthresh=1); ax.set_xticks([0, 1, 2, 3, 5, 8, 30, 60]); ax.set_xticklabels([0, 1, 2, 3, 5, 8, 30, 60])
ax.axhline(0.1, color=GREY, ls=":", lw=1.5)
ax.set(xlabel="tasks trained before the swap", ylabel="accuracy on a new task", ylim=(0, 1.02))
ax.legend(frameon=False, fontsize=21, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s2_transplant.png"), dpi=200); plt.close(fig)

# 3. which entries of v hurt (targeted floor, K = 2)
t = json.load(open(os.path.join(RES, "exp12c_targeted_floor_K2.json")))["summary"]
items = [("fresh", "new\nmemory", GREEN), ("v_only", "old v", RED), ("floor_zeropixel", "fix: never-\nused pixels", RED),
         ("floor_deadunit", "fix: dead\nneurons", BLUE), ("floor_other", "fix: other\nquiet weights", BLUE),
         ("floor_all", "fix: all\nnear-zero", GREEN)]
fig, ax = plt.subplots(figsize=(13, 6.5))
for i, (k, _, c) in enumerate(items):
    ax.errorbar(i, t[k][0], yerr=t[k][1], fmt="o", ms=18, color=c, capsize=8, lw=3)
ax.set_xticks(range(len(items)), [l for _, l, _ in items], fontsize=20)
ax.set(ylim=(0.88, 0.98), ylabel="accuracy on a new task", xlim=(-0.5, len(items) - 0.5)); ax.grid(axis="y", color="#e5e2da", lw=1)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s3_which_v.png"), dpi=200); plt.close(fig)

# 4. long run: optimizer fixes vs weight fixes
fig, ax = plt.subplots(figsize=(17, 7))
for key, name, c, ls in [(("adam_b0.9", 1e-4), "Adam", RED, "-"), (("adam_b0.9_reset_both_wu", 1e-4), "Adam + memory reset every task", RED, "--"),
                         (("sgdm", 3e-3), "SGD (no per-weight memory)", GREY, "-"), (("adam_b0.9_snp", 3e-4), "shrink-and-perturb", BLUE, "--"),
                         (("adam_b0.9_redo", 1e-3), "ReDo (revive dead neurons)", BLUE, "-")]:
    rs = C[key] if key in C else A[key]; x, y = curve(rs); ax.plot(x, y, ls, color=c, lw=2.8, label=name)
ax.axhline(0.1, color=GREY, ls=":", lw=1.5)
ax.set(xlabel="task number", ylabel="end-of-task accuracy", ylim=(0, 1), xlim=(0, 100))
ax.legend(frameon=False, fontsize=21, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s4_long_run.png"), dpi=200); plt.close(fig)

# 5. ReDo restart variants
ctrl = [("adam_b0.9_redo", "ReDo"), ("adam_b0.9_redo_vfloor", "ReDo\n+ floor"), ("adam_b0.9_redo_keepv", "ReDo,\nkeep old v"),
        ("adam_b0.9_redo_bc", "ReDo,\nfresh Adam"), ("adam_b0.9_redo_vinit", "ReDo,\nv = average")]
fig, ax = plt.subplots(figsize=(11, 5.8)); w = 0.38
for j, (lr, c) in enumerate(((1e-3, BLUE), (3e-4, "#9db6dc"))):
    m = [np.mean([np.mean(r["final_acc"][-10:]) for r in C[(k, lr)]]) for k, _ in ctrl]
    e = [np.std([np.mean(r["final_acc"][-10:]) for r in C[(k, lr)]]) for k, _ in ctrl]
    ax.bar(np.arange(len(ctrl)) + (j - 0.5) * w, m, w, yerr=e, capsize=4, color=c, label=f"learning rate {lr:g}")
ax.set_xticks(range(len(ctrl)), [l for _, l in ctrl], fontsize=20)
ax.set(ylabel="accuracy, last 10 of 100 tasks", ylim=(0, 1.3), yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.legend(frameon=False, fontsize=20, loc="upper center", ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s5_redo_variants.png"), dpi=200); plt.close(fig)
print("wrote", sorted(os.listdir(OUT)))

# 6. where the floor acts, and how big revived weights' steps are
D = load("randlabel_cloudD")
arms6 = [("adam_b0.9_redo", "ReDo", BLUE), ("adam_b0.9_redo_vfloor_others", "floor:\nother", "#9db6dc"),
         ("adam_b0.9_redo_vfloor_revived", "floor:\nrevived", GREEN), ("adam_b0.9_redo_vfloor", "floor:\nall", GREEN)]
fig, ax = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1.5, 1]})
for i, (c, l, colr) in enumerate(arms6):
    v = [np.mean(r["final_acc"][-10:]) for r in D[(c, 3e-4)]]
    ax[0].bar(i, np.mean(v), yerr=np.std(v), capsize=4, color=colr, width=0.65)
ax[0].set_xticks(range(4), [l for _, l, _ in arms6], fontsize=21); ax[0].set(ylim=(0.4, 0.7), ylabel="accuracy, last 10 tasks")

rat = [np.median([t[0] / max(t[1], 1e-12) for r in D[(c, 3e-4)] for t in r["step_revived_vs_rest"][1:]]) for c, _, _ in arms6]
ax[1].bar(range(4), rat, color=[c for _, _, c in arms6], width=0.65); ax[1].axhline(1, color=GREY, ls=":", lw=1.5)
ax[1].set_xticks(range(4), ["ReDo", "other", "revived", "all"], fontsize=21)
ax[1].set(ylabel="revived step ÷ other step")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s6_floor_target.png"), dpi=200); plt.close(fig)

# 7. CNN
E = defaultdict(list)
for f in glob.glob(os.path.join(RES, "exp15", "*.json")):
    r = json.load(open(f)); E[(r["arm"], r["lr"])].append(r)
fig, ax = plt.subplots(figsize=(17, 7))
for arm, name, c in [("adam", "Adam", RED), ("redo", "ReDo", BLUE), ("redo_vfloor", "ReDo + floor on v", GREEN)]:
    for lr, ls in ((1e-3, "-"), (3e-4, "--")):
        x, y = curve(E[(arm, lr)]); ax.plot(x, y, ls, color=c, lw=2.8, label=f"{name}, learning rate {lr:g}")
ax.axhline(0.1, color=GREY, ls=":", lw=1.5)
ax.set(xlabel="task number", ylabel="end-of-task accuracy", ylim=(0, 1), xlim=(0, 50))
ax.legend(frameon=False, fontsize=21, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s7_cnn.png"), dpi=200); plt.close(fig)
print("wrote s6, s7")

# 8. predicted vs measured step ratio of revived weights (ReDo: m = v = 0 under the network's shared step count)
n = np.arange(1, 51); pred = (1 - 0.9 ** n) / np.sqrt(1 - 0.999 ** n)
meas = {lr: np.median([t[0] / max(t[1], 1e-12) for r in D[("adam_b0.9_redo", lr)] for t in r["step_revived_vs_rest"][1:]]) for lr in (1e-3, 3e-4)}
fig, ax = plt.subplots(figsize=(13, 6.5))
ax.plot(n, pred, color=BLUE, lw=3.5, label="predicted from Adam's update rule")
ax.axhline(pred.mean(), color=BLUE, ls="--", lw=2, label=f"predicted average, first 50 steps ({pred.mean():.1f}x)")
for lr, ls in ((1e-3, "-."), (3e-4, ":")):
    ax.plot([1, 50], [meas[lr]] * 2, ls, color=RED, lw=3, label=f"measured average, learning rate {lr:g} ({meas[lr]:.1f}x)")
ax.axhline(1, color=GREY, ls=":", lw=2); ax.text(1, 1.15, "normal step", color=GREY, ha="left", fontsize=22)
ax.set(xlabel="steps since the neuron was revived", ylabel="step size ÷ normal step", ylim=(0, 7.5))
ax.set(ylim=(0, 9.5)); ax.legend(frameon=False, fontsize=19, loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s8_prediction.png"), dpi=200); plt.close(fig)

# 9. floor target, accuracy only, one panel per learning rate
fig, axs = plt.subplots(1, 2, figsize=(15, 6.5))
labs = ["ReDo", "floor:\nother", "floor:\nrevived", "floor:\nall"]
for ax, lr, lim in ((axs[0], 1e-3, (0.92, 0.99)), (axs[1], 3e-4, (0.4, 0.7))):
    m = [np.mean([np.mean(r["final_acc"][-10:]) for r in D[(k, lr)]]) for k, _, _ in arms6]
    e = [np.std([np.mean(r["final_acc"][-10:]) for r in D[(k, lr)]]) for k, _, _ in arms6]
    for i, (mm, ee, (_, _, c)) in enumerate(zip(m, e, arms6)):
        ax.errorbar(i, mm, yerr=ee, fmt="o", ms=18, color=c, capsize=8, lw=3)
    ax.set_xticks(range(4), labs, fontsize=21); ax.set(ylim=lim, xlim=(-0.5, 3.5)); ax.set_title(f"learning rate {lr:g}", fontsize=22)
    ax.grid(axis="y", color="#e5e2da", lw=1)
axs[0].set(ylabel="accuracy, last 10 tasks")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s9_floor_target_acc.png"), dpi=200); plt.close(fig)
print("wrote s8, s9", meas, pred.mean())

# 10. where the floor helps: three networks, ReDo vs ReDo + floor
W = load("randlabel_wide1024")
RA = load("randlabel_ruleA")
for k, v in RA.items():
    D.setdefault(k, v)
nets = [("MLP, width 256", D, "adam_b0.9_redo", "adam_b0.9_redo_frev0.3"), ("CNN", None, "redo", "redo_frev0.3"),
        ("MLP, width 1024", W, "adam_b0.9_redo", "adam_b0.9_redo_frev0.3")]
fig, axs = plt.subplots(1, 2, figsize=(15, 6.2))
for ax, lr in zip(axs, (1e-3, 3e-4)):
    for i, (name, src, a, b) in enumerate(nets):
        for j, (arm, c) in enumerate(((a, BLUE), (b, GREEN))):
            rs = E[(arm, lr)] if src is None else src[(arm, lr)]
            v = [np.mean(r["final_acc"][-10:]) for r in rs]
            ax.errorbar(i + (j - 0.5) * 0.25, np.mean(v), yerr=np.std(v), fmt="o", ms=16, color=c, capsize=6, lw=3,
                        label=("ReDo" if j == 0 else "ReDo + floor 0.3 on revived weights") if i == 0 else None)
    ax.set_xticks(range(3), [n for n, *_ in nets], fontsize=19); ax.set(ylim=(0.3, 1.02), xlim=(-0.5, 2.5))
    ax.set_title(f"learning rate {lr:g}", fontsize=22); ax.grid(axis="y", color="#e5e2da", lw=1)
axs[0].set(ylabel="accuracy, last 10 tasks"); axs[1].legend(frameon=False, fontsize=18, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s10_regime.png"), dpi=200); plt.close(fig)
print("wrote s10")

# 11. what one task looks like: MNIST images with random labels
z = np.load(os.path.join(HERE, "..", "data", "mnist.npz")); Xm, ym = z["X"], z["y"]
rng = np.random.default_rng(3)
idx = rng.permutation(60000)[:6]; labA = rng.integers(0, 10, 6); labB = rng.integers(0, 10, 6)
fig, ax = plt.subplots(3, 6, figsize=(12, 6.6), gridspec_kw={"height_ratios": [1, 0.18, 0.18]})
for j, i in enumerate(idx):
    ax[0, j].imshow(Xm[i].reshape(28, 28), cmap="gray_r"); ax[0, j].axis("off")
    ax[1, j].axis("off"); ax[1, j].text(0.5, 0.5, f"task 1: {labA[j]}", ha="center", va="center", fontsize=21, color=BLUE)
    ax[2, j].axis("off"); ax[2, j].text(0.5, 0.5, f"task 2: {labB[j]}", ha="center", va="center", fontsize=21, color=GREEN)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s11_task_example.png"), dpi=200); plt.close(fig)
print("wrote s11", [int(ym[i]) for i in idx])
