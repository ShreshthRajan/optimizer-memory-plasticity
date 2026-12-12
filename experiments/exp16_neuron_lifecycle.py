"""Experiment 16: the distribution a neuron samples from, before it dies, while dead, and after it is revived.

Follow-up to the Dec 7 talk (TF question): is the distribution of a neuron's inputs, outputs, and updates different
before the task, after death, and after refiring? And is it more spread in a small network or a large one?

Stream: random-label MNIST as exp9 (2000 images, new random labels each task, 500 steps, batch 128), MLP with hidden
width --width, Adam lr --lr. Arms: adam (no revival), redo (revived weights get m = v = 0, shared step count), redo_frev
(redo + floor 0.3 x layer-mean v on revived weights only).

For every hidden unit (both layers) at the end of each task, on 512 probe images: firing rate (fraction of probes with
positive pre-activation), pre-activation mean and std, incoming-weight norm, mean v-hat of its incoming weights, and
alive/dead. For units revived at a task boundary, the same quantities after 10, 50 and 500 steps of the task, plus the
mean |update| of their incoming weights relative to the median over all other units' incoming weights, over steps 1-10,
11-50 and 51-500; and whether the unit is dead again at the task's end. A fresh network's units give the reference.
Writes results/exp16/<arm>_w<width>_lr<lr>_s<seed>.npz.
"""
import argparse, os, time
import numpy as np, torch, torch.nn.functional as F
import exp9_plasticity_benchmark as E

torch.set_num_threads(1)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "exp16")


@torch.no_grad()
def unit_stats(model, opt, xprobe):
    _, a1, a2 = model(xprobe, feats=True)
    h1 = model.l1(xprobe); h2 = model.l2(a1)
    res = []
    for L, (pre, lin, vi) in enumerate(((h1, model.l1, 0), (h2, model.l2, 2))):
        vh = opt.v[vi] / (1 - opt.b2 ** max(opt.t2, 1))
        res.append(dict(fire=(pre > 0).float().mean(0).numpy(), pmean=pre.mean(0).numpy(), pstd=pre.std(0).numpy(),
                        wnorm=lin.weight.norm(dim=1).numpy(), vmean=vh.mean(1).numpy(),
                        dead=((pre > 0).sum(0) == 0).numpy()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["adam", "redo", "redo_frev", "redo_bc", "redo_bc_m", "redo_bc_v"])
    ap.add_argument("--width", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n_tasks", type=int, default=40)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); E.WIDTH = a.width
    z = np.load(E.DATA); X = torch.from_numpy(z["X"])
    rng = np.random.default_rng(1000 + a.seed); torch.manual_seed(a.seed)
    Xtr = X[rng.permutation(60000)[:2000]]; xprobe = X[rng.permutation(60000)[:512]]
    model = E.MLP(); opt = E.Opt(model.parameters(), "adam", a.lr, 0.9, vfloor=0.3 if a.arm == "redo_frev" else 0.0,
                                 per_elem=a.arm.startswith("redo_bc"))
    opt.floor_on = "revived"
    opt.bc = {"redo_bc": "both", "redo_bc_m": "m", "redo_bc_v": "v"}.get(a.arm, "both")   # own bias-correction count
    fresh = E.MLP(); fopt = E.Opt(fresh.parameters(), "adam", a.lr, 0.9)
    ref = unit_stats(fresh, fopt, xprobe)
    rec = {f"ref_{L}_{k}": v for L, d in enumerate(ref) for k, v in d.items()}
    task_end = {L: {k: [] for k in ref[0]} for L in (0, 1)}
    rev = []   # one row per revived unit: [task, layer, unit, then stats at 10/50/500, step ratios, dead_again]
    acc_end = []; t0 = time.time()
    for k in range(a.n_tasks):
        y = torch.from_numpy(rng.integers(0, 10, 2000)).long()
        opt.task_step = 0; opt.rmask = [torch.zeros_like(x, dtype=torch.bool) for x in opt.p]
        revived = {0: np.zeros(0, int), 1: np.zeros(0, int)}
        if k > 0 and a.arm != "adam":
            fr = E.MLP()
            with torch.no_grad():
                _, h1, h2 = model(xprobe, feats=True)
                for L, (lin, nxt, act, li, ni, flin) in enumerate(((model.l1, model.l2, h1, 0, 2, fr.l1), (model.l2, model.l3, h2, 2, 4, fr.l2))):
                    dead = act.sum(0) == 0
                    if dead.any():
                        lin.weight[dead] = flin.weight[dead]; lin.bias[dead] = flin.bias[dead]; nxt.weight[:, dead] = 0.0
                        for j, sel in ((li, (dead, slice(None))), (li + 1, (dead,)), (ni, (slice(None), dead))):
                            opt.zero_entries(j, sel)
                        revived[L] = dead.nonzero().flatten().numpy()
        snaps = {}; upd = {L: np.zeros((3, len(revived[L]))) for L in (0, 1)}; upd_other = {L: np.zeros(3) for L in (0, 1)}
        for s in range(500):
            bi = torch.from_numpy(rng.integers(0, 2000, 128))
            loss = F.cross_entropy(model(Xtr[bi]), y[bi])
            for p in opt.p:
                p.grad = None
            loss.backward()
            before = [model.l1.weight.detach().clone(), model.l2.weight.detach().clone()]
            opt.step()
            win = 0 if s < 10 else (1 if s < 50 else 2)
            with torch.no_grad():
                for L, (w0, lin) in enumerate(((before[0], model.l1), (before[1], model.l2))):
                    du = (lin.weight - w0).abs().mean(1).numpy()
                    if len(revived[L]):
                        upd[L][win] += du[revived[L]]
                        mask = np.ones(len(du), bool); mask[revived[L]] = False
                        upd_other[L][win] += np.median(du[mask])
            if s + 1 in (10, 50) and any(len(revived[L]) for L in (0, 1)):
                snaps[s + 1] = unit_stats(model, opt, xprobe)
        with torch.no_grad():
            acc_end.append(float((model(Xtr).argmax(1) == y).float().mean()))
        st = unit_stats(model, opt, xprobe); snaps[500] = st
        for L in (0, 1):
            for key, v in st[L].items():
                task_end[L][key].append(v)
            for i, u in enumerate(revived[L]):
                row = [k, L, int(u)]
                for t in (10, 50, 500):
                    d = snaps[t][L]
                    row += [d["fire"][u], d["pmean"][u], d["pstd"][u], d["wnorm"][u], d["vmean"][u]]
                row += [upd[L][w, i] / max(upd_other[L][w], 1e-12) for w in range(3)]
                row += [float(st[L]["dead"][u])]
                rev.append(row)
        if k % 10 == 9:
            print(f"{a.arm} w{a.width} lr{a.lr:g} s{a.seed} task {k}: acc={acc_end[-1]:.3f} dead={np.mean(np.concatenate([st[0]['dead'], st[1]['dead']])):.2f} revived_total={len(rev)} {time.time()-t0:.0f}s", flush=True)
    for L in (0, 1):
        for key, v in task_end[L].items():
            rec[f"end_{L}_{key}"] = np.array(v)
    rec["revived"] = np.array(rev, dtype=np.float32) if rev else np.zeros((0, 22), np.float32)
    rec["acc_end"] = np.array(acc_end)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"{a.arm}_w{a.width}_lr{a.lr:g}_s{a.seed}.npz"), **rec)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
