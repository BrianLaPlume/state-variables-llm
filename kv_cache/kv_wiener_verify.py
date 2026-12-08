# /// script
# requires-python = ">=3.10"
# dependencies = ["torch>=2.2", "transformers>=4.44", "datasets>=2.20", "numpy"]
# ///
"""Verification run for the one positive lead: a token-axis Wiener post-filter on a
quantized KV cache.

Differences from kv_noise_shaping.py (which fake-quantized k_proj/v_proj outputs):
  * Quantization happens inside a registered attention function, so each query sees a
    KIVI-style cache: tokens in completed G-token groups are quantized, the residual
    (current, incomplete group) stays full precision, and the first `fp_sink` tokens
    stay full precision. Every Wiener block is complete before any query reads it.
  * K can be quantized post-RoPE (what the attention kernel sees) or pre-RoPE (undo
    the rotation, quantize, redo it).
  * Two Wiener variants: `wiener` estimates its per-frequency gain from the sequence
    itself (uses future blocks to estimate the 128-number gain profile); `wienercal`
    freezes a per-layer gain profile estimated on WikiText-2 *train* windows.
  * Per-sequence KL and NLL, batch size 1 (so sequences do not share a Wiener
    estimate), paired bootstrap CIs vs RTN.

Usage:
  uv run kv_wiener_verify.py --selftest
  uv run kv_wiener_verify.py --model Qwen/Qwen2.5-0.5B --windows 32 --ctx 1024 --out q05.json
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer

from kv_noise_shaping import dct_matrix, quantize

CFG: dict = {}  # current run config, read by the attention function
ROPE: dict = {}  # cos, sin for positions 0..T-1, shape [1, T, D]
CAL: dict = {}  # frozen Wiener gain profiles keyed by (layer, kind, kpos, bits)


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def unrotate(k):  # inverse RoPE: rotate by -theta
    cos, sin = ROPE["cos"][:, None, : k.shape[2]], ROPE["sin"][:, None, : k.shape[2]]
    return k * cos - rotate_half(k) * sin


def rerotate(k):
    cos, sin = ROPE["cos"][:, None, : k.shape[2]], ROPE["sin"][:, None, : k.shape[2]]
    return k * cos + rotate_half(k) * sin


def wiener_gain(q, st, G):
    """Per-DCT-bin Wiener gain for RTN noise (white, step^2/12), pooled over blocks and channels."""
    B, T, C = q.shape
    nb = T // G
    D = dct_matrix(G, q.device, q.dtype)
    Z = torch.einsum("kn,bmnc->bmkc", D, q[:, : nb * G].reshape(B, nb, G, C))
    s2 = st[:, : nb * G].reshape(B, nb, G, C).mean(2, keepdim=True) ** 2 / 12.0
    snr = ((Z.pow(2) / (s2 + 1e-12)).mean(dim=(0, 1, 3)) - 1.0).clamp_min(0)
    return snr / (snr + 1.0)  # [G]


def wiener_apply(q, G, g):
    B, T, C = q.shape
    nb = T // G
    if nb == 0:
        return q
    D = dct_matrix(G, q.device, q.dtype)
    Z = torch.einsum("kn,bmnc->bmkc", D, q[:, : nb * G].reshape(B, nb, G, C))
    out = q.clone()
    out[:, : nb * G] = torch.einsum("kn,bmkc->bmnc", D, Z * g.view(1, 1, G, 1)).reshape(B, nb * G, C)
    return out


def quant_cache(x, layer, kind):
    """x: [B, H, T, D] -> fake-quantized copy. Channels = (head, dim); groups run along T."""
    B, H, T, D = x.shape
    s, G, bits, arm = CFG["fp_sink"], CFG["group"], CFG["bits"], CFG["arm"]
    pre = kind == "k" and CFG["kpos"] == "pre"
    y = unrotate(x) if pre else x
    flat = y.permute(0, 2, 1, 3).reshape(B, T, H * D).float()
    body = flat[:, s:]
    q, st = quantize(body, bits, G, "rtn")
    if arm != "rtn":
        key = (layer, kind, CFG["kpos"] if kind == "k" else "-", bits)
        if arm == "wiener":
            g = wiener_gain(q, st, G)
        elif arm == "wienercal":
            if CFG.get("calibrating"):
                CAL.setdefault(key, []).append(wiener_gain(q, st, G))
                g = None
            else:
                g = CAL[key]
        if g is not None:
            q = wiener_apply(q, G, g)
    out = flat.clone()
    out[:, s:] = q
    out = out.reshape(B, T, H, D).permute(0, 2, 1, 3).to(x.dtype)
    return rerotate(out) if pre else out


def quant_mask(T, device):
    """M[i, j] = True when query i reads key j from the quantized cache."""
    s, G = CFG["fp_sink"], CFG["group"]
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    flushed = s + G * torch.div(i - s + 1, G, rounding_mode="floor")  # end of last complete group
    if CFG.get("recent", True):
        return (j >= s) & (j < flushed) & (j <= i)
    return (j >= s) & (j <= i)


def repeat_kv(x, n):
    return x if n == 1 else x.repeat_interleave(n, dim=1)


def kvq_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    layer, n = module.layer_idx, module.num_key_value_groups
    T = key.shape[2]
    arm = CFG.get("arm", "fp")
    kq = quant_cache(key, layer, "k") if arm != "fp" and "k" in CFG["target"] else key
    vq = quant_cache(value, layer, "v") if arm != "fp" and "v" in CFG["target"] else value
    k, v, kq, vq = (repeat_kv(t, n) for t in (key, value, kq, vq))
    M = quant_mask(T, query.device)
    S = torch.where(M, query @ kq.transpose(2, 3), query @ k.transpose(2, 3)) * scaling
    causal = torch.ones(T, T, dtype=torch.bool, device=query.device).tril()
    S = S.masked_fill(~causal, float("-inf"))
    P = torch.softmax(S, dim=-1, dtype=torch.float32).to(query.dtype)
    out = (P * ~M) @ v + (P * M) @ vq
    return out.transpose(1, 2).contiguous(), P


AttentionInterface.register("kvq", kvq_attention)


def windows(tok, split, ctx, n, offset=0):
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    ids = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
    return torch.stack([ids[(offset + i) * ctx : (offset + i + 1) * ctx] for i in range(n)])


def set_rope(model, T):
    x = torch.zeros(1, T, model.config.hidden_size)
    cos, sin = model.model.rotary_emb(x, torch.arange(T)[None])
    ROPE["cos"], ROPE["sin"] = cos, sin


@torch.no_grad()
def per_seq(model, W, ref=None, skip=0):
    """Returns per-sequence NLL/token and (if ref given) KL/token over positions >= skip."""
    nll, kl, lps = [], [], []
    for i in range(len(W)):
        x = W[i : i + 1]
        lp = torch.log_softmax(model(x).logits[:, :-1].float(), -1)[:, skip:]
        tgt = x[:, 1 + skip :]
        nll.append(-lp.gather(-1, tgt[..., None]).mean().item())
        if ref is None:
            lps.append(lp)
        else:
            r = ref[i]
            kl.append((r.exp() * (r - lp)).sum(-1).mean().item())
    return nll, kl, lps


def boot_ci(a, b, n=10000, seed=0):
    """Paired bootstrap of mean(b)/mean(a) - 1 over sequences."""
    a, b = torch.tensor(a), torch.tensor(b)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(a), (n, len(a)), generator=g)
    r = b[idx].mean(1) / a[idx].mean(1) - 1
    return (b.mean() / a.mean() - 1).item(), r.quantile(0.025).item(), r.quantile(0.975).item(), int((b < a).sum())


@torch.no_grad()
def selftest(model_id):
    tok = AutoTokenizer.from_pretrained(model_id)
    W = windows(tok, "test", 256, 2)
    stock = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, attn_implementation="eager").eval()
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, attn_implementation="kvq").eval()
    set_rope(model, 256)
    CFG.clear(); CFG.update(arm="fp", fp_sink=1, group=128, recent=True)
    d = (stock(W).logits - model(W).logits).abs().max().item()
    print(f"[1] kvq attention with no quantization vs stock eager: max |dlogit| = {d:.2e}  {'PASS' if d < 1e-3 else 'FAIL'}")
    # [2] unrotate(post-RoPE key) must equal the k_proj output
    cap = {}
    attn0 = model.model.layers[0].self_attn
    h1 = attn0.k_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("kproj", o))
    orig = AttentionInterface._global_mapping["kvq"] if hasattr(AttentionInterface, "_global_mapping") else None

    def grab(module, query, key, value, *a, **k):
        if module.layer_idx == 0:
            cap["key"] = key
        return kvq_attention(module, query, key, value, *a, **k)

    AttentionInterface.register("kvq", grab)
    model(W[:1])
    AttentionInterface.register("kvq", kvq_attention)
    h1.remove()
    B, H, T, D = cap["key"].shape
    kp = cap["kproj"].view(B, T, H, D).transpose(1, 2)
    d2 = (unrotate(cap["key"]) - kp).abs().max().item() / kp.abs().max().item()
    print(f"[2] unrotate(post-RoPE key) vs k_proj output: rel max err = {d2:.2e}  {'PASS' if d2 < 1e-4 else 'FAIL'}")
    # [3] mask: with G=128, sink=1, query 200 reads tokens 1..128 quantized, 129..200 fp
    CFG.update(fp_sink=1, group=128, recent=True)
    M = quant_mask(256, "cpu")
    row = M[200].nonzero().flatten()
    ok = row.min().item() == 1 and row.max().item() == 128 and not M[100].any()
    print(f"[3] cache mask: query 200 quantized keys {row.min().item()}..{row.max().item()}, query 100 none: {'PASS' if ok else 'FAIL'}")
    # [4] quantization actually changes the output
    CFG.update(arm="rtn", bits=2, target="kv", kpos="post")
    d4 = (stock(W).logits - model(W).logits).abs().max().item()
    print(f"[4] 2-bit rtn changes logits: max |dlogit| = {d4:.2f}  {'PASS' if d4 > 1e-2 else 'FAIL'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--cal-windows", type=int, default=4)
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--fp-sink", type=int, default=1)
    ap.add_argument("--no-recent", action="store_true", help="quantize every past token (no fp residual group)")
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    if a.selftest:
        selftest(a.model)
        return

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="kvq").eval()
    set_rope(model, a.ctx)
    W = windows(tok, "test", a.ctx, a.windows)
    C = windows(tok, "train", a.ctx, a.cal_windows)
    skip = a.group + a.fp_sink  # positions before this never read a quantized token
    base = dict(group=a.group, fp_sink=a.fp_sink, recent=not a.no_recent)

    CFG.clear(); CFG.update(base, arm="fp")
    nll0, _, ref = per_seq(model, W, skip=skip)
    print(f"{a.model}: {len(W)} x {a.ctx} test tokens, KL over positions >= {skip}; fp NLL {sum(nll0)/len(nll0):.4f}")

    plan = []
    for target in ["k", "v", "kv"]:
        for bits in a.bits:
            for kpos in (["post", "pre"] if "k" in target else ["post"]):
                plan.append((target, bits, kpos))
    rows = []
    for target, bits, kpos in plan:
        res = {}
        for arm in ["rtn", "wiener", "wienercal"]:
            CFG.clear(); CFG.update(base, arm=arm, bits=bits, target=target, kpos=kpos)
            if arm == "wienercal":
                CAL.clear(); CFG["calibrating"] = True
                per_seq(model, C, skip=skip)
                for k_ in list(CAL):
                    CAL[k_] = torch.stack(CAL[k_]).mean(0)
                CFG["calibrating"] = False
            t0 = time.time()
            nll, kl, _ = per_seq(model, W, ref, skip=skip)
            res[arm] = (nll, kl)
            rows.append(dict(target=target, bits=bits, kpos=kpos, arm=arm, nll=nll, kl=kl, sec=time.time() - t0))
        for arm in ["wiener", "wienercal"]:
            d, lo, hi, wins = boot_ci(res["rtn"][1], res[arm][1])
            dn = sum(res[arm][0]) / len(W) - sum(res["rtn"][0]) / len(W)
            print(f"{target:3s} {bits}b K-{kpos:4s} {arm:9s}  KL rtn {sum(res['rtn'][1])/len(W):.4f} -> {sum(res[arm][1])/len(W):.4f}"
                  f"  rel {d:+.1%} [95% CI {lo:+.1%}, {hi:+.1%}]  better on {wins}/{len(W)}  dNLL {dn:+.4f}", flush=True)
    if a.out:
        json.dump({"args": vars(a), "fp_nll": nll0, "rows": rows}, open(a.out, "w"))


if __name__ == "__main__":
    main()
