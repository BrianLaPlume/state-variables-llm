# /// script
# requires-python = ">=3.10"
# dependencies = ["torch>=2.2", "transformers>=4.44", "datasets>=2.20", "numpy"]
# ///
"""Noise-shaped (sigma-delta) KV-cache quantization along the token axis.

Hypothesis: attention output is a weighted sum over tokens, sum_t a_t v_t. When the
attention weights are smooth over t (diffuse heads), it acts as a low-pass filter
along the sequence. Error feedback pushes quantization noise to high sequence
frequencies, where that low-pass rejects it. Peaked heads get no benefit, and shaping
raises total noise power (x2 first order, x6 second order), so it can also hurt.

Arms (per channel, per group of G tokens, asymmetric b-bit):
  rtn        round-to-nearest (the KIVI/KVQuant-style baseline)
  sr         stochastic rounding
  ef1        first-order error feedback: noise transfer (1 - z^-1)
  ef2        second-order error feedback: noise transfer (1 - z^-1)^2
  *+wiener   block-DCT Wiener post-filter over each G-token block. Noise PSD is
             known analytically (step^2/12 x |NTF|^2), signal PSD is estimated from
             the data. Non-causal inside a block; in a real cache this runs once a
             block is complete.

Simulation notes (read before trusting numbers):
  * Hooks fake-quantize k_proj / v_proj outputs during one full-sequence forward.
    For V this equals a quantized V cache. For K it is PRE-RoPE key quantization
    (the KVQuant choice), not post-RoPE.
  * Every position is quantized, including the current token and recent ones. KIVI
    keeps a full-precision recent window, so this is pessimistic for all arms.

Usage:
  uv run kv_noise_shaping.py --selftest
  uv run kv_noise_shaping.py --bits 3 --target v --windows 4
  uv run kv_noise_shaping.py --bits 2 3 --target v kv --windows 16 --out results.json
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch

# ---------------------------------------------------------------- quantizers

NTF = {  # noise transfer FIR taps applied to past errors: q = x + sum_k c_k e_{t-k}
    "rtn": [1.0],
    "sr": [1.0],
    "ef1": [1.0, -1.0],
    "ef2": [1.0, -2.0, 1.0],
}


def group_ranges(x: torch.Tensor, G: int):
    """Per-channel min and step for each G-token group. x: [B, T, C]."""
    B, T, C = x.shape
    pad = (-T) % G
    xp = torch.nn.functional.pad(x, (0, 0, 0, pad), mode="replicate") if pad else x
    xg = xp.view(B, -1, G, C)
    lo = xg.amin(2)
    hi = xg.amax(2)
    return lo, hi  # [B, T/G, C]


def quantize(x: torch.Tensor, bits: int, G: int, method: str, gen: torch.Generator | None = None):
    """Return (dequantized x, per-token step tensor [B,T,C]). Error feedback runs along T."""
    B, T, C = x.shape
    L = 2**bits - 1
    lo, hi = group_ranges(x, G)
    step = ((hi - lo) / L).clamp_min(1e-8)
    lo_t = lo.repeat_interleave(G, 1)[:, :T]
    st_t = step.repeat_interleave(G, 1)[:, :T]

    if method in ("rtn", "sr"):
        z = (x - lo_t) / st_t
        if method == "sr":
            z = z + (torch.rand(z.shape, generator=gen, device="cpu").to(z) - 0.5)
        q = z.round().clamp(0, L) * st_t + lo_t
        return q, st_t

    taps = NTF[method][1:]  # coefficients on e_{t-1}, e_{t-2}, ...
    hist = [torch.zeros(B, C, dtype=x.dtype, device=x.device) for _ in taps]
    out = torch.empty_like(x)
    for t in range(T):
        u = x[:, t]
        for c, e in zip(taps, hist):
            u = u + c * e
        s, l0 = st_t[:, t], lo_t[:, t]
        q = ((u - l0) / s).round().clamp(0, L) * s + l0
        e = (q - u).clamp(-s, s)  # overload guard: clipped residual keeps the loop stable
        hist = [e] + hist[:-1]
        out[:, t] = q
    return out, st_t


def dct_matrix(N: int, device, dtype):
    n = torch.arange(N, device=device, dtype=dtype)
    k = n[:, None]
    D = torch.cos(math.pi / N * (n[None, :] + 0.5) * k) * math.sqrt(2.0 / N)
    D[0] /= math.sqrt(2.0)
    return D  # orthonormal DCT-II, rows = frequencies


def wiener(q: torch.Tensor, st_t: torch.Tensor, G: int, method: str):
    """Block-DCT Wiener post-filter along T with an analytic noise PSD."""
    B, T, C = q.shape
    nb = T // G
    if nb == 0:
        return q
    Tm = nb * G
    D = dct_matrix(G, q.device, q.dtype)
    blk = q[:, :Tm].reshape(B, nb, G, C)
    Z = torch.einsum("kn,bmnc->bmkc", D, blk)
    # noise power per DCT bin: step^2/12 * |NTF(e^{jw})|^2 at w = pi*k/G
    w = math.pi * torch.arange(G, device=q.device, dtype=q.dtype) / G
    order = len(NTF[method]) - 1
    gain2 = (2 - 2 * torch.cos(w)) ** order if order else torch.ones_like(w)
    s2 = st_t[:, :Tm].reshape(B, nb, G, C).mean(2, keepdim=True) ** 2 / 12.0  # [B,nb,1,C]
    Nk = s2 * gain2.view(1, 1, G, 1)
    # signal PSD pooled over channels (in noise-normalized units) and blocks
    snr = (Z.pow(2) / (Nk + 1e-12)).mean(dim=(0, 1, 3)) - 1.0  # [G]
    snr = snr.clamp_min(0)
    g = (snr / (snr + 1.0)).view(1, 1, G, 1)
    out = q.clone()
    out[:, :Tm] = torch.einsum("kn,bmkc->bmnc", D, Z * g).reshape(B, Tm, C)
    return out


def apply_arm(x, bits, G, arm, gen=None):
    method, _, post = arm.partition("+")
    q, st = quantize(x, bits, G, method, gen)
    if post == "wiener":
        q = wiener(q, st, G, method)
    return q


# ---------------------------------------------------------------- self-test


def selftest(bits=2, G=128, T=4096, C=64):
    """AR(1) low-pass channels. Check that the noise spectrum is shaped and that an
    averaging read-out (moving average, a stand-in for a diffuse head) benefits."""
    torch.manual_seed(0)
    a = 0.98
    e = torch.randn(1, T, C)
    x = torch.zeros_like(e)
    for t in range(1, T):
        x[:, t] = a * x[:, t - 1] + math.sqrt(1 - a * a) * e[:, t]
    k = 32
    box = torch.ones(1, 1, k) / k

    def ma(y):  # causal moving average along T
        y = y.permute(0, 2, 1).reshape(-1, 1, T)
        return torch.nn.functional.conv1d(torch.nn.functional.pad(y, (k - 1, 0)), box).reshape(1, C, T).permute(0, 2, 1)

    print(f"selftest: AR(1) a={a}, {bits}-bit, G={G}, T={T}, C={C}; read-out = {k}-tap moving average")
    print(f"{'arm':14s} {'raw MSE':>10s} {'HF/LF noise':>12s} {'after MA':>10s}")
    gen = torch.Generator().manual_seed(0)
    for arm in ["rtn", "sr", "ef1", "ef2", "rtn+wiener", "ef1+wiener", "ef2+wiener"]:
        q = apply_arm(x, bits, G, arm, gen)
        n = q - x
        P = torch.fft.rfft(n, dim=1).abs().pow(2).mean(dim=(0, 2))
        F = P.numel()
        hf_lf = (P[F // 2 :].mean() / P[1 : F // 8].mean()).item()
        print(f"{arm:14s} {n.pow(2).mean().item():10.5f} {hf_lf:12.2f} {(ma(q) - ma(x)).pow(2).mean().item():10.6f}")


# ---------------------------------------------------------------- LLM eval


def load_windows(tok, ctx, n):
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
    W = [ids[i * ctx : (i + 1) * ctx] for i in range(min(n, len(ids) // ctx))]
    return torch.stack(W)


def kv_modules(model):
    for i, layer in enumerate(model.model.layers):
        yield "k", layer.self_attn.k_proj, i
        yield "v", layer.self_attn.v_proj, i


@torch.no_grad()
def evaluate(model, windows, device, hook_cfg=None, ref_logp=None, bs=4):
    handles, recon = [], []
    if hook_cfg:
        bits, G, arm, target, shape_layers, fp_sink = hook_cfg
        gen = torch.Generator().manual_seed(0)

        def make_hook(layer_arm):
            def hook(_m, _inp, out):
                x = out.float()
                q = x.clone()
                q[:, fp_sink:] = apply_arm(x[:, fp_sink:], bits, G, layer_arm, gen)
                q = q.to(out.dtype)
                recon.append(((q - out).pow(2).mean() / out.pow(2).mean().clamp_min(1e-12)).item())
                return q
            return hook

        for kind, mod, i in kv_modules(model):
            if kind in target:
                layer_arm = arm if shape_layers is None or i in shape_layers else "rtn"
                handles.append(mod.register_forward_hook(make_hook(layer_arm)))
    nll, kl, ntok, logps = 0.0, 0.0, 0, []
    try:
        for i in range(0, len(windows), bs):
            x = windows[i : i + bs].to(device)
            logits = model(x).logits[:, :-1].float()
            lp = torch.log_softmax(logits, -1)
            tgt = x[:, 1:]
            nll += -lp.gather(-1, tgt[..., None]).sum().item()
            ntok += tgt.numel()
            if ref_logp is None:
                logps.append(lp.cpu())
            else:
                r = ref_logp[i // bs].to(device)
                kl += (r.exp() * (r - lp)).sum().item()
    finally:
        for h in handles:
            h.remove()
    res = {"ppl": math.exp(nll / ntok)}
    if ref_logp is not None:
        res["kl_per_tok"] = kl / ntok
        res["rel_mse"] = sum(recon) / max(len(recon), 1)
    return res, logps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--bits", type=int, nargs="+", default=[3])
    ap.add_argument("--target", nargs="+", default=["v"], help="v, k, or kv")
    ap.add_argument("--arms", nargs="+", default=["rtn", "sr", "ef1", "ef2", "rtn+wiener", "ef1+wiener", "ef2+wiener"])
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--shape-layers", type=int, nargs="*", default=None,
                    help="layers that get the arm; all other layers get rtn. Omit for all layers.")
    ap.add_argument("--fp-sink", type=int, default=0, help="keep the first N tokens at full precision")
    ap.add_argument("--layer-sets", choices=["given", "both"], default="given",
                    help="both = run every non-rtn arm on all layers AND on --shape-layers")
    ap.add_argument("--out")
    a = ap.parse_args()

    if a.selftest:
        selftest()
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
    W = load_windows(tok, a.ctx, a.windows)
    print(f"{a.model} on {a.device}: {len(W)} windows x {a.ctx} tokens, G={a.group}")

    base, ref = evaluate(model, W, a.device)
    print(f"fp32 baseline PPL {base['ppl']:.3f}")
    rows = [{"arm": "fp32", **base}]
    print(f"fp_sink={a.fp_sink}")
    print(f"{'target':6s} {'bits':>4s} {'arm':14s} {'layers':8s} {'PPL':>9s} {'KL/tok':>9s} {'relMSE':>8s} {'sec':>6s}")
    sets = [a.shape_layers] if a.layer_sets == "given" else [None, a.shape_layers]
    for target in a.target:
        for bits in a.bits:
            for arm in a.arms:
                for sl in sets:
                    if arm == "rtn" and sl is not None:
                        continue  # rtn on a subset == rtn everywhere
                    tag = "all" if sl is None else "subset"
                    t0 = time.time()
                    r, _ = evaluate(model, W, a.device, (bits, a.group, arm, target, sl, a.fp_sink), ref)
                    dt = time.time() - t0
                    rows.append({"target": target, "bits": bits, "arm": arm, "layers": tag,
                                 "shape_layers": sl, "fp_sink": a.fp_sink, **r, "sec": dt})
                    print(f"{target:6s} {bits:4d} {arm:14s} {tag:8s} {r['ppl']:9.3f} {r['kl_per_tok']:9.5f} {r['rel_mse']:8.4f} {dt:6.1f}")
    if a.out:
        json.dump({"args": vars(a), "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
