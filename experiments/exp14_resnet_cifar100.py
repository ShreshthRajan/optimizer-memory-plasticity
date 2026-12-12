"""Experiment 14: the ReDo repair at scale. ResNet-18 on random-label CIFAR-100, on a GPU (course Open OnDemand).

Task. N = 2500 CIFAR-100 training images (fixed per seed, standardized per channel, no augmentation). Each task draws
new uniform random labels over the 100 classes; the network trains T steps (batch 128) on the task and is scored by
training accuracy on all N images at the task's end (chance 0.01). n_tasks tasks in a stream.

Model. ResNet-18, CIFAR variant (3x3 stem, no max-pool), batch norm, widths 64-128-256-512, 100 outputs. Trained in
bfloat16 autocast; the optimizer and its state are fp32.

Arms (all hand-written Adam, beta1 0.9, beta2 0.999, eps 1e-8, the same as the MNIST runs):
  adam           plain Adam
  redo           at every task boundary, every block-internal channel (output of conv1 -> bn1 -> ReLU inside each
                 BasicBlock) that is dormant on 512 probe images (Sokar et al. 2023 score: mean |activation| over the
                 channel divided by the layer's average, <= tau) gets fresh conv1 filters, bn1 weight 1 and bias 0, and
                 zero outgoing weights in conv2; the Adam moments of all those entries are set to zero
  redo_vfloor    redo, plus at every step v_hat <- max(v_hat, 0.1 * mean of v_hat over that tensor) (the MNIST floor)
  vfloor         the floor alone
Diagnostics at each task end: dead fraction (exactly zero on every probe image and position) and dormant fraction
(score <= tau) of the block-internal channels; number revived.

Variant --nobn: the same network without batch norm, so ReLU channels can die as in the MNIST runs.

Usage: python exp14_resnet_cifar100.py --arm redo --lr 1e-3 --seed 0 --n_tasks 40 --T 500 --out results/exp14
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


NORM = "bn"   # "bn" batch norm, "gn" group norm (8 groups; no batch statistics), "none" (--nobn)


def norm(c):
    if NORM == "bn":
        return nn.BatchNorm2d(c)
    if NORM == "gn":
        return nn.GroupNorm(8, c)
    return nn.Identity()


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        nb = NORM == "none"   # without normalization, convs get biases
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=nb); self.bn1 = norm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=nb); self.bn2 = norm(cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=nb), norm(cout))
        self.h = None

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        self.h = h
        return F.relu(self.bn2(self.conv2(h)) + self.short(x))


class ResNet18(nn.Module):
    def __init__(self, n_out=100):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3, 1, 1, bias=NORM == "none"); self.bn = norm(64)
        cfg, blocks, cin = [(64, 1), (128, 2), (256, 2), (512, 2)], [], 64
        for c, s in cfg:
            blocks += [BasicBlock(cin, c, s), BasicBlock(c, c, 1)]; cin = c
        self.blocks = nn.ModuleList(blocks); self.fc = nn.Linear(512, n_out)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        for b in self.blocks:
            x = b(x)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


class Adam:
    """Bias-corrected Adam with explicit, editable state and an optional floor on v_hat (fp32)."""

    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8, vfloor=0.0):
        self.p = list(params); self.lr, self.b1, self.b2, self.eps, self.vfloor = lr, b1, b2, eps, vfloor
        self.m = [torch.zeros_like(x) for x in self.p]; self.v = [torch.zeros_like(x) for x in self.p]; self.t = 0
        self.index = {id(x): i for i, x in enumerate(self.p)}
        self.floor_revived_only = False
        self.rmask = [torch.zeros_like(x, dtype=torch.bool) for x in self.p]

    @torch.no_grad()
    def step(self):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, m, v in zip(self.p, self.m, self.v):
            g = p.grad
            if g is None:
                continue
            m.mul_(self.b1).add_(g, alpha=1 - self.b1); v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            vh = v / c2
            if self.vfloor > 0:
                fl = torch.maximum(vh, self.vfloor * vh.mean())
                vh = torch.where(self.rmask[self.index[id(p)]], fl, vh) if self.floor_revived_only else fl
            p.sub_(self.lr * (m / c1) / (vh.sqrt() + self.eps))

    def zero(self, param, sel):
        i = self.index[id(param)]; self.m[i][sel] = 0.0; self.v[i][sel] = 0.0; self.rmask[i][sel] = True


@torch.no_grad()
def channel_stats(model, xprobe, tau):
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model(xprobe)
    model.train()
    out = []
    for b in model.blocks:
        a = b.h.float().abs().mean(dim=(0, 2, 3))           # mean |activation| per channel
        score = a / a.mean().clamp(min=1e-12)
        dead = b.h.float().amax(dim=(0, 2, 3)) <= 0
        out.append((score <= tau, dead))
    return out


@torch.no_grad()
def redo(model, opt, xprobe, tau):
    n = 0
    for b, (dorm, _) in zip(model.blocks, channel_stats(model, xprobe, tau)):
        idx = dorm.nonzero().flatten()
        if len(idx) == 0:
            continue
        fresh = nn.Conv2d(b.conv1.in_channels, b.conv1.out_channels, 3, b.conv1.stride, 1,
                          bias=b.conv1.bias is not None).to(xprobe.device)
        b.conv1.weight[idx] = fresh.weight[idx]; opt.zero(b.conv1.weight, (idx,))
        if b.conv1.bias is not None:
            b.conv1.bias[idx] = fresh.bias[idx]; opt.zero(b.conv1.bias, (idx,))
        if isinstance(b.bn1, (nn.BatchNorm2d, nn.GroupNorm)):
            b.bn1.weight[idx] = 1.0; b.bn1.bias[idx] = 0.0
            if isinstance(b.bn1, nn.BatchNorm2d):
                b.bn1.running_mean[idx] = 0.0; b.bn1.running_var[idx] = 1.0
            opt.zero(b.bn1.weight, (idx,)); opt.zero(b.bn1.bias, (idx,))
        b.conv2.weight[:, idx] = 0.0; opt.zero(b.conv2.weight, (slice(None), idx))
        n += len(idx)
    return n


def load_cifar100(root):
    import pickle, tarfile, urllib.request
    path = os.path.join(root, "cifar-100-python")
    if not os.path.exists(os.path.join(path, "train")):
        os.makedirs(root, exist_ok=True)
        tgz = os.path.join(root, "cifar-100-python.tar.gz")
        if not os.path.exists(tgz):
            urllib.request.urlretrieve("https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz", tgz)
        with tarfile.open(tgz) as t:
            t.extractall(root)
    d = pickle.load(open(os.path.join(path, "train"), "rb"), encoding="latin1")
    return d["data"].reshape(-1, 3, 32, 32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["adam", "redo", "redo_vfloor", "redo_frev", "vfloor"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=40)
    ap.add_argument("--T", type=int, default=500)
    ap.add_argument("--N", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--data", default=os.path.expanduser("~/data"))
    ap.add_argument("--out", default="results/exp14")
    ap.add_argument("--nobn", action="store_true", help="ResNet-18 without normalization (convs with biases)")
    ap.add_argument("--norm", default="bn", choices=["bn", "gn", "none"])
    ap.add_argument("--clip", type=float, default=0.0, help="clip the global gradient norm to this value (0: off)")
    ap.add_argument("--warmup", type=int, default=0, help="linear learning-rate warmup over the first N steps of the run")
    a = ap.parse_args()
    global NORM
    NORM = "none" if a.nobn else a.norm
    dev = "cuda"
    torch.manual_seed(a.seed); rng = np.random.default_rng(3000 + a.seed)
    X = load_cifar100(a.data)
    idx = rng.permutation(len(X))[: a.N + 512]
    Xs = torch.tensor(X[idx], dtype=torch.float32) / 255.0
    mu, sd = Xs.mean(dim=(0, 2, 3), keepdim=True), Xs.std(dim=(0, 2, 3), keepdim=True)
    Xs = ((Xs - mu) / sd).to(dev).contiguous(memory_format=torch.channels_last)
    Xtr, xprobe = Xs[: a.N], Xs[a.N:]
    model = ResNet18().to(dev).to(memory_format=torch.channels_last)
    opt = Adam(model.parameters(), a.lr, vfloor=0.1 if ("vfloor" in a.arm or a.arm == "redo_frev") else 0.0)
    opt.floor_revived_only = a.arm == "redo_frev"
    rec = dict(nobn=a.nobn, norm=NORM, clip=a.clip, warmup=a.warmup, arm=a.arm, lr=a.lr, seed=a.seed, N=a.N, T=a.T, tau=a.tau, final_acc=[], acc_at_50=[], dead=[], dormant=[],
               revived=[], device=torch.cuda.get_device_name(0))
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    tagn = "" if NORM == "bn" else f"{NORM}_"
    fn = os.path.join(a.out, f"{tagn}{a.arm}_lr{a.lr:g}_s{a.seed}{'_clip' if a.clip else ''}.json")
    for k in range(a.n_tasks):
        y = torch.from_numpy(rng.integers(0, 100, a.N)).long().to(dev)
        opt.rmask = [torch.zeros_like(x, dtype=torch.bool) for x in opt.p]
        rec["revived"].append(redo(model, opt, xprobe, a.tau) if (k > 0 and a.arm.startswith("redo")) else 0)
        for s in range(a.T):
            bi = torch.from_numpy(rng.integers(0, a.N, a.batch)).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(Xtr[bi]), y[bi])
            for p in opt.p:
                p.grad = None
            loss.backward()
            if a.clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            gstep = k * a.T + s
            opt.lr = a.lr * min(1.0, (gstep + 1) / a.warmup) if a.warmup else a.lr
            opt.step()
            if s + 1 in (50, a.T):
                model.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    acc = float(sum((model(Xtr[i:i + 500]).argmax(1) == y[i:i + 500]).sum() for i in range(0, a.N, 500)) / a.N)
                model.train()
                rec["acc_at_50" if s + 1 == 50 else "final_acc"].append(acc)
        st = channel_stats(model, xprobe, a.tau)
        tot = sum(len(d) for d, _ in st)
        rec["dormant"].append(float(sum(int(d.sum()) for d, _ in st) / tot))
        rec["dead"].append(float(sum(int(z.sum()) for _, z in st) / tot))
        rec["seconds"] = time.time() - t0
        json.dump(rec, open(fn, "w"))
        print(f"{a.arm} lr={a.lr:g} s={a.seed} task {k}: acc={rec['final_acc'][-1]:.3f} @50={rec['acc_at_50'][-1]:.3f} "
              f"dead={rec['dead'][-1]:.3f} dormant={rec['dormant'][-1]:.3f} revived={rec['revived'][-1]} {time.time()-t0:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
