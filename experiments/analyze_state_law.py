"""Does the live-unit fraction (with the learning rate) predict plasticity for interventions it never saw?

Fit: on the plain Adam arms (beta1 in {0, 0.5, 0.9, 0.99}, no resets), learn end-of-task accuracy as a function
of (live fraction, learning rate) by averaging within bins of live fraction at each learning rate.
Test: predict end-of-task accuracy for every other arm (resets, SGD, shrink-and-perturb, beta2, eps, ReDo, v floor)
from its own live fraction and learning rate. Report held-out R^2 per arm and overall, against two baselines:
predicting from the learning rate alone, and from the task index alone.
Usage: python analyze_state_law.py [randlabel|permuted]
"""
import glob, json, os, sys
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
task = sys.argv[1] if len(sys.argv) > 1 else "randlabel"
FIT = {"adam_b0", "adam_b0.5", "adam_b0.9", "adam_b0.99"}
rows = []
for f in glob.glob(os.path.join(RES, "exp9", task, "*.json")):
    r = json.load(open(f))
    if not np.all(np.isfinite(r["upd_rms"])):
        continue                    # diverged run (non-finite updates): a numerical failure, reported separately
    for k, (a, d, u) in enumerate(zip(r["final_acc"], r["dormant"], r["upd_rms"])):
        if np.isfinite(a) and np.isfinite(d):
            rows.append((r["cond"], r["lr"], k, a, 1 - d, u))
cond = np.array([x[0] for x in rows]); lr = np.array([x[1] for x in rows]); K = np.array([x[2] for x in rows])
acc = np.array([x[3] for x in rows]); live = np.array([x[4] for x in rows]); urms = np.array([x[5] for x in rows])
edges = np.linspace(0, 1, 21)


def fit_predict(train, test, feats):
    """Bin on the given features in the train set, predict test by bin mean (fallback: nearest filled bin)."""
    keys = lambda m: tuple(np.digitize(f[m], e) if e is not None else f[m] for f, e in feats)
    tr_keys = list(zip(*keys(train))); te_keys = list(zip(*keys(test)))
    table = defaultdict(list)
    for kk, a in zip(tr_keys, acc[train]):
        table[kk].append(a)
    means = {kk: np.mean(v) for kk, v in table.items()}
    allk = np.array(list(means.keys()), dtype=float); allv = np.array(list(means.values()))
    pred = []
    for kk in te_keys:
        if kk in means:
            pred.append(means[kk])
        else:
            dist = np.abs(allk - np.array(kk, dtype=float)).sum(1); pred.append(allv[np.argmin(dist)])
    return np.array(pred)


def r2(y, p):
    return 1 - ((y - p) ** 2).mean() / y.var()


train = np.isin(cond, list(FIT)); test = ~train
if test.sum() == 0:
    sys.exit("no held-out arms yet")
loglr = np.log10(lr)
lu = np.log10(np.maximum(urms, 1e-12)); ue = np.quantile(lu[np.isin(cond, list(FIT))], np.linspace(0, 1, 13))
models = {"live x lr": [(live, edges), (loglr, None)], "live x step": [(live, edges), (lu, ue)],
          "lr only": [(loglr, None)], "step only": [(lu, ue)], "task index": [(K // 5, None)]}
out = {"task": task, "n_train": int(train.sum()), "n_test": int(test.sum()), "overall": {}, "per_arm": {}}
preds = {name: fit_predict(train, test, feats) for name, feats in models.items()}
for name, p in preds.items():
    out["overall"][name] = float(r2(acc[test], p))
print(f"[{task}] fit on {sorted(FIT)} ({train.sum()} task endpoints), test on {test.sum()} endpoints")
print("held-out R^2: " + "  ".join(f"{n}={v:.3f}" for n, v in out["overall"].items()))
for c in sorted(set(cond[test])):
    m = cond[test] == c
    if m.sum() < 10 or acc[test][m].var() < 1e-6:
        continue
    out["per_arm"][c] = {n: float(r2(acc[test][m], p[m])) for n, p in preds.items()}
    out["per_arm"][c]["mae_live_lr"] = float(np.abs(acc[test][m] - preds["live x lr"][m]).mean())
    print(f"  {c:28s} n={m.sum():5d}  " + "  ".join(f"{n}={out['per_arm'][c][n]:+.3f}" for n in models) +
          f"  MAE(live x lr)={out['per_arm'][c]['mae_live_lr']:.3f}")
json.dump(out, open(os.path.join(RES, f"state_law_{task}.json"), "w"), indent=1)
