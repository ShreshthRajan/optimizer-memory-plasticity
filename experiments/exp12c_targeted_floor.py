"""Which near-zero v entries carry the early deficit? (follow-up to exp12, exp12b)

Same protocol as exp12 (fresh weights W_0, aged state S_K, step size matched to the fresh/fresh reference at every
step, same new task and minibatches). Variants of the aged state, each with fresh m:
  v_only            aged v
  floor_all         entries below 0.1 x tensor mean raised to it (exp12's v_floored)
  floor_deadunit    floor applied only to entries attached to units dead in the aged network
                    (l1 rows of dead layer-1 units, l2 rows of dead layer-2 units and columns fed by dead layer-1 units,
                    the matching biases, l3 columns fed by dead layer-2 units)
  floor_zeropixel   floor applied only to l1 columns of pixels that are zero on all 2000 training images
  floor_other       floor applied only to entries in neither group
Prediction: floor_deadunit recovers what floor_all recovers; floor_zeropixel recovers nothing (those weights never
get a gradient). Writes results/exp12c_targeted_floor.json.
"""
import json, os
import numpy as np, torch
from exp9_plasticity_benchmark import MLP, Opt, DATA
from exp10_state_transplant import train_stream, run_cell
torch.set_num_threads(2)
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
N, T, batch, lr = 2000, 500, 128, 1e-3
z = np.load(DATA); X = torch.from_numpy(z["X"]); out = {"cells": {}}
import sys
K = int(sys.argv[1]) if len(sys.argv) > 1 else 2; seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 8
for seed in range(seeds):
    rng = np.random.default_rng(5000 + seed); torch.manual_seed(seed)
    Xtr = X[rng.permutation(60000)[:N]]
    model = MLP(); opt = Opt(model.parameters(), "adam", lr, 0.9); W0 = MLP().state_dict()
    fresh = dict(m=[torch.zeros_like(p) for p in opt.p], v=[torch.zeros_like(p) for p in opt.p], t1=0, t2=0)
    train_stream(model, opt, Xtr, rng, K, T, batch, N)
    with torch.no_grad():
        _, a1, a2 = model(Xtr, feats=True)
    d1 = (a1 > 0).sum(0) == 0; d2 = (a2 > 0).sum(0) == 0; zp = (Xtr != 0).sum(0) == 0
    # masks per parameter in order l1.w, l1.b, l2.w, l2.b, l3.w, l3.b
    names = [n for n, _ in model.named_parameters()]; assert names == ["l1.weight", "l1.bias", "l2.weight", "l2.bias", "l3.weight", "l3.bias"]
    dead = [d1[:, None].expand(256, 784), d1, d2[:, None] | d1[None, :], d2, d2[None, :].expand(10, 256), torch.zeros(10, dtype=torch.bool)]
    zero = [zp[None, :].expand(256, 784) & ~dead[0], torch.zeros(256, dtype=torch.bool), torch.zeros(256, 256, dtype=torch.bool),
            torch.zeros(256, dtype=torch.bool), torch.zeros(10, 256, dtype=torch.bool), torch.zeros(10, dtype=torch.bool)]
    other = [~(a | b) for a, b in zip(dead, zero)]
    vK = [x.clone() for x in opt.v]
    def floored(mask):
        return [torch.where(mk, torch.maximum(x, 0.1 * x.mean()), x) for x, mk in zip(vK, mask)]
    allm = [torch.ones_like(x, dtype=torch.bool) for x in vK]
    variants = {"v_only": vK, "floor_all": floored(allm), "floor_deadunit": floored(dead), "floor_zeropixel": floored(zero), "floor_other": floored(other)}
    ytask = torch.from_numpy(np.random.default_rng(9000 + seed * 100 + K).integers(0, 10, N)).long()
    order = [torch.from_numpy(x) for x in np.random.default_rng(7000 + seed * 100 + K).integers(0, N, (T, batch))]
    acc_ref, rms_ref = run_cell(W0, fresh, Xtr, ytask, order, T, batch, lr, 0.9)
    line = [f"fresh={acc_ref[T]:.3f}"]; out["cells"].setdefault("fresh", []).append(acc_ref[T])
    for name, v in variants.items():
        S = dict(m=fresh["m"], v=v, t1=0, t2=opt.t2)
        a = run_cell(W0, S, Xtr, ytask, order, T, batch, lr, 0.9, target_rms=rms_ref)[0][T]
        out["cells"].setdefault(name, []).append(a); line.append(f"{name}={a:.3f}")
    print(f"K={K} seed {seed} dead1={d1.float().mean():.2f} " + " ".join(line), flush=True)
out["summary"] = {k: [float(np.mean(v)), float(np.std(v)), len(v)] for k, v in out["cells"].items()}
out["K"] = K
json.dump(out, open(os.path.join(RES, f"exp12c_targeted_floor_K{K}.json"), "w"), indent=1)
print({k: f"{m:.3f}+-{s:.3f}" for k, (m, s, n) in out["summary"].items()})
