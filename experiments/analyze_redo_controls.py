"""Summarize the ReDo repair controls and continual backprop arms (exp9, random-label MNIST, 100 tasks).

For each (arm, lr): seeds, mean end-of-task accuracy over all tasks, over the last 10 tasks (mean +/- SD over
seeds), dead fraction at the end, and a Welch t-test of last-10 accuracy against ReDo at the same lr.
Writes results/exp9_redo_controls_summary.json.
"""
import glob, json, os
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
ARMS = ["adam_b0.9_redo", "adam_b0.9_redo_vfloor", "adam_b0.9_redo_keepv", "adam_b0.9_redo_vinit", "adam_b0.9_redo_bc",
        "adam_b0.9_redo_bc_vfloor", "adam_b0.9_cbp", "adam_b0.9_cbp_vfloor", "adam_b0.9_cbp_global",
        "adam_b0.9_cbp_global_vfloor"]
runs = defaultdict(list)
for f in glob.glob(os.path.join(RES, "exp9", "randlabel", "*.json")):
    r = json.load(open(f))
    if r["cond"] in ARMS and len(r["final_acc"]) == 100:
        runs[(r["cond"], r["lr"])].append(r)


def welch_p(a, b):
    from math import erf, sqrt
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    se = sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    if se == 0:
        return float("nan")
    t = (a.mean() - b.mean()) / se
    try:
        from scipy import stats
        df = se ** 4 / ((a.var(ddof=1) / len(a)) ** 2 / (len(a) - 1) + (b.var(ddof=1) / len(b)) ** 2 / (len(b) - 1))
        return float(2 * stats.t.sf(abs(t), df))
    except ImportError:
        return float(2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2)))))


out = {}
print(f"{'arm':30s} {'lr':>7s} n   all    last10          dead_end  p(vs ReDo)")
for lr in sorted({k[1] for k in runs}, reverse=True):
    base = [np.mean(r["final_acc"][-10:]) for r in runs.get(("adam_b0.9_redo", lr), [])]
    for c in ARMS:
        rs = runs.get((c, lr))
        if not rs:
            continue
        l10 = [np.mean(r["final_acc"][-10:]) for r in rs]
        row = dict(n=len(rs), seeds=sorted(r["seed"] for r in rs), all=float(np.mean([np.mean(r["final_acc"]) for r in rs])),
                   last10=float(np.mean(l10)), last10_sd=float(np.std(l10)), dead_end=float(np.mean([r["dormant"][-1] for r in rs])),
                   p_vs_redo=welch_p(l10, base) if c != "adam_b0.9_redo" else None)
        if "cbp_replaced" in rs[0]:
            row["cbp_replaced"] = float(np.mean([r["cbp_replaced"] for r in rs]))
        out[f"{c}|{lr:g}"] = row
        p = "" if row["p_vs_redo"] is None else f"{row['p_vs_redo']:.1e}"
        print(f"{c:30s} {lr:7g} {row['n']}  {row['all']:.3f}  {row['last10']:.3f}+-{row['last10_sd']:.3f}  {row['dead_end']:.3f}  {p}")
json.dump(out, open(os.path.join(RES, "exp9_redo_controls_summary.json"), "w"), indent=1)
