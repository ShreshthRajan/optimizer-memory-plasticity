"""Experiment 15: does the floor on v also raise ReDo's accuracy on a CNN?

Task: random-label MNIST, as in exp9 (2000 fixed training images, new uniform random labels over 10 classes at each
task, 500 steps per task, batch 128), scored by training accuracy at the end of each task.
Network: the CNN of exp13 (conv 16 channels, conv 32 channels, each 3x3 + ReLU + 2x2 max-pool, then a 64-unit ReLU
layer and a 10-way output).
Arms (Adam, beta1 0.9, beta2 0.999, eps 1e-8, hand-written as in exp9):
  adam          plain Adam
  redo          at each task boundary, every dead unit or channel (zero output on all 512 probe images and positions)
                gets fresh incoming weights and bias, its outgoing weights are set to zero, and the Adam moments of
                all those entries are set to zero
  redo_vfloor   redo, plus at every step v_hat <- max(v_hat, 0.1 x the mean of v_hat over its tensor)
Usage: python exp15_cnn_redo.py --arm redo --lr 1e-3 --seed 0 --n_tasks 50
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from exp9_plasticity_benchmark import Opt, DATA
from exp13_transplant_cnn import CNN

torch.set_num_threads(1)
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "exp15")


@torch.no_grad()
def dead_masks(model, xprobe):
    _, a1, a2, a3 = model(xprobe, feats=True)
    return (a1.amax((0, 2, 3)) <= 0), (a2.amax((0, 2, 3)) <= 0), (a3.amax(0) <= 0)


ARMS = {  # arm: (vfloor, floor_on, per_elem, bc, floor_steps)
    "redo": (0.0, "all", False, "both", 0), "redo_vfloor": (0.1, "all", False, "both", 0),
    "redo_frev": (0.1, "revived", False, "both", 0), "redo_frev0.03": (0.03, "revived", False, "both", 0),
    "redo_frev0.3": (0.3, "revived", False, "both", 0), "redo_frev_t100": (0.1, "revived", False, "both", 100),
    "redo_bc": (0.0, "all", True, "both", 0), "redo_bc_m": (0.0, "all", True, "m", 0), "redo_bc_v": (0.0, "all", True, "v", 0)}


@torch.no_grad()
def redo(model, opt, xprobe):
    opt.rmask = [torch.zeros_like(x, dtype=torch.bool) for x in opt.p]
    d1, d2, d3 = dead_masks(model, xprobe)
    fresh = CNN(); P = {id(p): i for i, p in enumerate(opt.p)}
    def z(param, sel):
        opt.zero_entries(P[id(param)], sel)
    n = 0
    for dead, lin, flin, nxt, cols in ((d1, model.c1, fresh.c1, model.c2, None), (d2, model.c2, fresh.c2, model.f1, 49),
                                       (d3, model.f1, fresh.f1, model.f2, None)):
        idx = dead.nonzero().flatten()
        if len(idx) == 0:
            continue
        n += len(idx)
        lin.weight[idx] = flin.weight[idx]; lin.bias[idx] = flin.bias[idx]; z(lin.weight, (idx,)); z(lin.bias, (idx,))
        if cols is None:
            nxt.weight[:, idx] = 0.0; z(nxt.weight, (slice(None), idx))
        else:   # conv2 channel c feeds f1 columns c*49 .. c*49+48 (channel-major flatten of 32x7x7)
            cidx = (idx[:, None] * cols + torch.arange(cols)[None, :]).flatten()
            nxt.weight[:, cidx] = 0.0; z(nxt.weight, (slice(None), cidx))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["adam"] + list(ARMS))
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=50); ap.add_argument("--T", type=int, default=500)
    a = ap.parse_args()
    z = np.load(DATA); X = torch.from_numpy(z["X"])
    rng = np.random.default_rng(1000 + a.seed); torch.manual_seed(a.seed)
    Xtr = X[rng.permutation(60000)[:2000]]; xprobe = X[rng.permutation(60000)[:512]]
    vf, fon, pe, bc, fst = ARMS.get(a.arm, (0.0, "all", False, "both", 0))
    model = CNN(); opt = Opt(model.parameters(), "adam", a.lr, 0.9, vfloor=vf, per_elem=pe)
    opt.floor_on, opt.bc, opt.floor_steps = fon, bc, fst
    rec = dict(arm=a.arm, lr=a.lr, seed=a.seed, final_acc=[], dead=[], revived=[]); t0 = time.time()
    os.makedirs(RES, exist_ok=True)
    for k in range(a.n_tasks):
        y = torch.from_numpy(rng.integers(0, 10, 2000)).long()
        opt.task_step = 0
        rec["revived"].append(redo(model, opt, xprobe) if (k > 0 and a.arm != "adam") else 0)
        for s in range(a.T):
            bi = torch.from_numpy(rng.integers(0, 2000, 128))
            loss = F.cross_entropy(model(Xtr[bi]), y[bi])
            for p in opt.p:
                p.grad = None
            loss.backward(); opt.step()
        with torch.no_grad():
            rec["final_acc"].append(float((model(Xtr).argmax(1) == y).float().mean()))
        d = dead_masks(model, xprobe); rec["dead"].append(float(sum(x.sum() for x in d) / sum(x.numel() for x in d)))
        rec["seconds"] = time.time() - t0
        json.dump(rec, open(os.path.join(RES, f"{a.arm}_lr{a.lr:g}_s{a.seed}.json"), "w"))
    fa = rec["final_acc"]
    print(f"{a.arm} lr={a.lr:g} s={a.seed}: first5={np.mean(fa[:5]):.3f} last10={np.mean(fa[-10:]):.3f} dead={rec['dead'][-1]:.3f} {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
