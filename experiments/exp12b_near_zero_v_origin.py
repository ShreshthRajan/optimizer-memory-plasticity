"""Where are the near-zero entries of an aged v? (follow-up to exp12)

After K tasks of the random-label stream (Adam lr 1e-3, as exp12), classify each entry of v for the two hidden
weight matrices whose v is below 1e-3 x its tensor mean:
  l1: input pixel constant zero on all 2000 training images (no gradient ever) / row of a dead layer-1 unit / other
  l2: row of a dead layer-2 unit / column fed by a dead layer-1 unit / other
Dead = zero output on every one of the 2000 training images. Writes results/exp12b_near_zero_v_origin.json.
"""
import json, os
import numpy as np, torch, torch.nn.functional as F
from exp9_plasticity_benchmark import MLP, Opt, DATA
from exp10_state_transplant import train_stream
torch.set_num_threads(4)
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
z = np.load(DATA); X = torch.from_numpy(z["X"]); out = {}
for seed in range(5):
    rng = np.random.default_rng(5000 + seed); torch.manual_seed(seed)
    Xtr = X[rng.permutation(60000)[:2000]]
    model = MLP(); opt = Opt(model.parameters(), "adam", 1e-3, 0.9); done = 0
    for K in (1, 2, 3, 5):
        train_stream(model, opt, Xtr, rng, K - done, 500, 128, 2000); done = K
        with torch.no_grad():
            _, a1, a2 = model(Xtr, feats=True)
        dead1 = (a1 > 0).sum(0) == 0; dead2 = (a2 > 0).sum(0) == 0; zpix = (Xtr != 0).sum(0) == 0
        v1, v2 = opt.v[0], opt.v[2]
        n1 = v1 < 1e-3 * v1.mean(); n2 = v2 < 1e-3 * v2.mean()
        r = dict(frac_near_zero=float((n1.sum() + n2.sum()) / (n1.numel() + n2.numel())),
                 dead1=float(dead1.float().mean()), dead2=float(dead2.float().mean()), zero_pixels=int(zpix.sum()),
                 l1_frac=float(n1.float().mean()), l1_zero_pixel=float((n1 & zpix[None, :]).sum() / n1.sum().clamp(min=1)),
                 l1_dead_row=float((n1 & dead1[:, None] & ~zpix[None, :]).sum() / n1.sum().clamp(min=1)),
                 l2_frac=float(n2.float().mean()), l2_dead_row=float((n2 & dead2[:, None]).sum() / n2.sum().clamp(min=1)),
                 l2_dead_col=float((n2 & dead1[None, :] & ~dead2[:, None]).sum() / n2.sum().clamp(min=1)))
        r["l1_other"] = 1 - r["l1_zero_pixel"] - r["l1_dead_row"]; r["l2_other"] = 1 - r["l2_dead_row"] - r["l2_dead_col"]
        out.setdefault(str(K), []).append(r)
        print(seed, K, {k: round(v, 3) for k, v in r.items()}, flush=True)
summ = {K: {k: float(np.mean([r[k] for r in rs])) for k in rs[0]} for K, rs in out.items()}
json.dump({"per_seed": out, "mean": summ}, open(os.path.join(RES, "exp12b_near_zero_v_origin.json"), "w"), indent=1)
for K, s in summ.items(): print("K", K, {k: round(v, 3) for k, v in s.items()})
