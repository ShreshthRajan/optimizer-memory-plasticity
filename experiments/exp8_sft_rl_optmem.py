"""Track B — Optimizer memory across the SFT->RL boundary in an LLM (carry vs reset Adam moments).

The empty, frontier-relevant cell (white-space + LLM scouts): every lab silently resets optimizer state
across training stages with no published justification; Asadi (NeurIPS'23) showed reset helps in RL; "Do We
Need Adam?" (2602.07729) showed SFT-tuned Adam state is mismatched to RL; nobody closed the loop in LLM
post-training with a controlled moment-decomposed ablation.

Design: (1) brief SFT of Qwen2.5-0.5B-Instruct on GSM8K CoT with a HAND-ROLLED Adam (so we own m,v,t).
Snapshot weights W and state S. (2) GRPO/RLVR on GSM8K (verifiable reward) from W, branching ONLY on the
optimizer state:  carry (S) | reset_m | reset_v | reset_both (fresh) ;  x  LR re-warm (on/off).
Measure the RL reward curve + response entropy + the SFT-state/RL-grad cosine (staleness). Controlled so a
"reset helps" result is not merely a larger first step (LR re-warm is an explicit factor).

Minimal faithful GRPO (DeepSeekMath/DeepSeek-R1): group G samples/question, advantage=(r-mean)/std, token-mean
policy gradient, k3 KL to a frozen ref. No critic, no trl, no vllm. Pure torch + HF generate.
"""
import argparse, json, os, re, time, copy
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.bfloat16 if DEV == "cuda" else torch.float32


# ---------------- hand-rolled Adam with full state control ----------------
class Adam:
    def __init__(self, params, lr=1e-6, b1=0.9, b2=0.999, eps=1e-8):
        self.p = [p for p in params if p.requires_grad]
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [torch.zeros_like(p, dtype=torch.float32) for p in self.p]
        self.v = [torch.zeros_like(p, dtype=torch.float32) for p in self.p]
        self.t = 0

    def snapshot(self):
        return ([mi.clone() for mi in self.m], [vi.clone() for vi in self.v], self.t)

    def load(self, snap, which="both"):
        m, v, t = snap
        if which in ("both", "m"):
            self.m = [mi.clone() for mi in m]
        if which in ("both", "v"):
            self.v = [vi.clone() for vi in v]
        self.t = t if which == "both" else 0

    def reset(self, which="both"):
        if which in ("both", "m"):
            self.m = [torch.zeros_like(x) for x in self.m]
        if which in ("both", "v"):
            self.v = [torch.zeros_like(x) for x in self.v]
        self.t = 0

    def grad_state_cos(self):
        """cosine between stored first moment and the current gradient (SFT-state vs RL-grad staleness)."""
        dot = mn = gn = 0.0
        for p, mi in zip(self.p, self.m):
            if p.grad is None:
                continue
            g = p.grad.float()
            dot += (mi * g).sum().item(); mn += (mi * mi).sum().item(); gn += (g * g).sum().item()
        return dot / (np.sqrt(mn) * np.sqrt(gn) + 1e-12)

    @torch.no_grad()
    def step(self, lr_scale=1.0):
        self.t += 1
        for p, m, v in zip(self.p, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad.float()
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            mhat = m / (1 - self.b1 ** self.t); vhat = v / (1 - self.b2 ** self.t)
            p.add_((-self.lr * lr_scale) * (mhat / (vhat.sqrt() + self.eps)).to(p.dtype))

    def zero_grad(self):
        for p in self.p:
            p.grad = None


# ---------------- GSM8K ----------------
def gold_answer(ans):
    m = re.search(r"####\s*(-?[\d,]+)", ans)
    return m.group(1).replace(",", "") if m else None


def _norm(s):
    s = s.strip().replace(",", "").replace("$", "").rstrip("%").strip()
    try:
        f = float(s); return str(int(f)) if f.is_integer() else str(f)
    except ValueError:
        return None


def extract_pred(text):
    # prefer \boxed{...}, else the last number in the completion; normalize (strip commas, 72.0==72)
    b = re.search(r"\\boxed\{([^}]*)\}", text)
    if b:
        return _norm(b.group(1))
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return _norm(nums[-1]) if nums else None


def reward(text, gold):
    pred = extract_pred(text)
    correct = 1.0 if (pred is not None and gold is not None and pred == gold) else 0.0
    fmt = 0.1 if ("####" in text or "answer is" in text.lower()) else 0.0
    return correct + fmt, correct


def load_gsm8k(split, n=None):
    ds = load_dataset("openai/gsm8k", "main", split=split)
    if n:
        ds = ds.select(range(min(n, len(ds))))
    return [(ex["question"], gold_answer(ex["answer"]), ex["answer"]) for ex in ds]


def chat(tok, q):
    return tok.apply_chat_template([{"role": "user", "content": q + "\nShow reasoning, end with '#### <answer>'."}],
                                   tokenize=False, add_generation_prompt=True)


# ---------------- SFT (brief; builds a realistic stale Adam state) ----------------
def sft(model, tok, data, opt, steps, bs=4, maxlen=640, log=None):
    model.train()
    for s in range(steps):
        batch = [data[np.random.randint(len(data))] for _ in range(bs)]
        texts = [chat(tok, q) + a + tok.eos_token for q, g, a in batch]
        prompts = [chat(tok, q) for q, g, a in batch]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=maxlen).to(DEV)
        plen = [len(tok(p).input_ids) for p in prompts]
        labels = enc.input_ids.clone()
        for i, pl in enumerate(plen):
            labels[i, :pl] = -100
        labels[enc.attention_mask == 0] = -100
        out = model(**enc)
        logits = out.logits[:, :-1]; tgt = labels[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
        if log is not None and s % 10 == 0:
            lv = float(loss.detach()); log.append(lv); print(f"  sft {s} loss {lv:.3f}", flush=True)


# ---------------- GRPO ----------------
@torch.no_grad()
def generate_group(model, tok, prompt, G, max_new):
    enc = tok(prompt, return_tensors="pt").to(DEV)
    out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=max_new,
                         num_return_sequences=G, pad_token_id=tok.pad_token_id)
    plen = enc.input_ids.shape[1]
    comps = tok.batch_decode(out[:, plen:], skip_special_tokens=True)
    return out, plen, comps


def seq_token_logp(model, ids, attn, comp_from):
    """logp + completion mask for a (micro)batch. Caller micro-batches to bound the 152k-vocab logits."""
    out = model(input_ids=ids, attention_mask=attn)
    logits = out.logits[:, :-1]
    tgt = ids[:, 1:]
    logp = torch.log_softmax(logits.float(), -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    mask = torch.zeros_like(logp)
    for i, c in enumerate(comp_from):
        mask[i, c - 1:] = 1.0
    mask = mask * attn[:, 1:].float()
    return logp, mask


def grpo_step(policy, ref, opt, tok, batch, G, max_new, beta, lr_scale, micro=6):
    all_ids, all_from, advs, rews, corrects = [], [], [], [], []
    for q, gold, _ in batch:
        out, plen, comps = generate_group(policy, tok, chat(tok, q), G, max_new)
        rs, cs = zip(*[reward(c, gold) for c in comps])
        rs = np.array(rs); a = (rs - rs.mean()) / (rs.std() + 1e-4)
        for g in range(G):
            all_ids.append(out[g]); all_from.append(plen); advs.append(a[g])
        rews.append(rs.mean()); corrects.extend(cs)
    B = len(all_ids); L = max(x.shape[0] for x in all_ids)
    ids = torch.full((B, L), tok.pad_token_id, device=DEV, dtype=torch.long)
    attn = torch.zeros((B, L), device=DEV, dtype=torch.long)
    for i, x in enumerate(all_ids):
        ids[i, :x.shape[0]] = x; attn[i, :x.shape[0]] = 1
    advs = torch.tensor(advs, device=DEV, dtype=torch.float32)
    # total completion tokens (for a global token-mean loss) computed once from the mask
    tot = 0.0
    for i in range(0, B, micro):
        with torch.no_grad():
            _, m = seq_token_logp(ref, ids[i:i+micro], attn[i:i+micro], all_from[i:i+micro])
        tot += m.sum().item()
    tot = max(tot, 1.0)
    opt.zero_grad()
    loss_acc = ent_acc = 0.0
    for i in range(0, B, micro):
        sl = slice(i, i + micro)
        with torch.no_grad():
            lref, _ = seq_token_logp(ref, ids[sl], attn[sl], all_from[i:i+micro])
        lp, m = seq_token_logp(policy, ids[sl], attn[sl], all_from[i:i+micro])  # with grad
        kl = torch.exp(lref - lp) - (lref - lp) - 1.0
        per_tok = -(advs[sl].unsqueeze(1) * lp) + beta * kl
        loss = (per_tok * m).sum() / tot           # normalized by GLOBAL token count -> micro losses sum to full
        loss.backward()
        loss_acc += float(loss.detach())
        with torch.no_grad():
            ent_acc += (-(lp.exp() * lp) * m).sum().item()
    cos = opt.grad_state_cos()
    opt.step(lr_scale=lr_scale)
    return dict(reward=float(np.mean(rews)), acc=float(np.mean(corrects)),
                loss=loss_acc, entropy=ent_acc / tot, grad_state_cos=float(cos))


def set_opt_state(opt, snap_cpu, which):
    """Load the CPU-resident SFT Adam snapshot into opt (on GPU) per the branch."""
    m, v, t = snap_cpu
    dev = opt.p[0].device
    if which == "carry":
        opt.m = [mi.to(dev) for mi in m]; opt.v = [vi.to(dev) for vi in v]; opt.t = t
    elif which == "m":                                   # reset first moment, KEEP second
        opt.v = [vi.to(dev) for vi in v]; opt.m = [torch.zeros_like(p, dtype=torch.float32) for p in opt.p]; opt.t = 0
    elif which == "v":                                   # reset second moment, KEEP first
        opt.m = [mi.to(dev) for mi in m]; opt.v = [torch.zeros_like(p, dtype=torch.float32) for p in opt.p]; opt.t = 0
    else:                                                # both = fresh optimizer
        opt.reset("both")


def run_rl_loop(policy, ref, opt, tok, data, *, steps, Q, G, max_new, beta, lr_rewarm, tag):
    policy.train()
    curve = []
    for s in range(steps):
        batch = [data[np.random.randint(len(data))] for _ in range(Q)]
        ls = min(1.0, (s + 1) / 10) if lr_rewarm else 1.0     # LR re-warm confound control
        m = grpo_step(policy, ref, opt, tok, batch, G, max_new, beta, ls)
        m["step"] = s; curve.append(m)
        print(f"  [{tag}] step {s} reward {m['reward']:.3f} acc {m['acc']:.3f} "
              f"ent {m['entropy']:.3f} cos {m['grad_state_cos']:+.3f}", flush=True)
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sft_steps", type=int, default=120)
    ap.add_argument("--rl_steps", type=int, default=60)
    ap.add_argument("--conditions", default="carry,both,both+rw")  # carry vs fresh vs fresh+LR-rewarm (confound ctrl)
    ap.add_argument("--Q", type=int, default=6)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--max_new", type=int, default=200)
    a = ap.parse_args()
    t0 = time.time(); print("device", DEV, "dtype", DT, "model", MODEL, flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    train = load_gsm8k("train", 200 if a.quick else 2000)
    # ONE bf16 policy, reused across conditions; snapshots live on CPU to fit the 20GB shared MIG slice.
    policy = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DT).to(DEV)

    print("=== SFT (builds the stale Adam state) ===", flush=True)
    sft_opt = Adam(policy.parameters(), lr=1e-5)
    sft_log = []
    sft(policy, tok, train, sft_opt, steps=4 if a.quick else a.sft_steps, log=sft_log)
    W_cpu = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    snap = ([mi.cpu().clone() for mi in sft_opt.m], [vi.cpu().clone() for vi in sft_opt.v], sft_opt.t)
    del sft_opt; torch.cuda.empty_cache()

    ref = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DT).to(DEV).eval()
    ref.load_state_dict({k: v.to(DEV) for k, v in W_cpu.items()})
    for p in ref.parameters():
        p.requires_grad = False

    Q, G, mn = (2, 2, 64) if a.quick else (a.Q, a.G, a.max_new)
    steps = 3 if a.quick else a.rl_steps
    results = {"sft_loss": sft_log, "meta": dict(model=MODEL, Q=Q, G=G, max_new=mn, rl_steps=steps), "rl": {}}
    for cond in a.conditions.split(","):
        rewarm = cond.endswith("+rw"); which = cond.replace("+rw", "")
        print(f"=== RL condition: {cond} (which={which}, rewarm={rewarm}) ===", flush=True)
        policy.load_state_dict({k: v.to(DEV) for k, v in W_cpu.items()})   # reset weights to post-SFT
        opt = Adam(policy.parameters(), lr=1e-6)
        set_opt_state(opt, snap, which)
        results["rl"][cond] = run_rl_loop(policy, ref, opt, tok, train,
                                          steps=steps, Q=Q, G=G, max_new=mn, beta=0.04, lr_rewarm=rewarm, tag=cond)
        del opt; torch.cuda.empty_cache()
        with open(os.path.join(RESULTS, "exp8_results.json"), "w") as f:
            json.dump(results, f, indent=2)
    print(f"done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
