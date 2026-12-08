# state-variables-llm

Testing whether ideas from classical state-space control and signal processing (noise shaping, Wiener filtering,
observers, frequency response) have unclaimed uses in LLM inference and training.

- [`docs/literature-scan.md`](docs/literature-scan.md): where the theory is already used in LLM research, and six
  candidate gaps after an adversarial prior-art search.
- [`RESULTS.md`](RESULTS.md): every measured number, generated from [`results/`](results/) by `kv_cache/report.py`.

## Experiment 1: control-theory tools on a quantized KV cache

The KV cache is a set of per-channel signals running along the token axis. Two classical ideas apply:

1. **Noise shaping (sigma-delta / error feedback).** Carry each channel's rounding error into the next token, so
   quantization noise is pushed to high sequence frequency. If attention averages over many tokens, it acts as a
   low-pass filter and rejects that noise.
2. **Wiener (MMSE) post-filter.** The noise of round-to-nearest quantization is known analytically (step^2/12,
   white). In a block DCT along the token axis, scale each frequency bin by S/(S+N). This is the soft, MMSE version of
   [FreqKV](https://arxiv.org/abs/2505.00570)'s hard truncation of high frequencies. It runs on the decoder side and
   needs no training.

### Findings

**Noise shaping does not work on real models (negative, two simulations).** On synthetic smooth signals read
through an averaging filter it does what theory predicts: first-order feedback plus a Wiener filter cut error 105x
against round-to-nearest. On Qwen2.5-0.5B, round-to-nearest won or tied in every configuration, including when
feedback was restricted to the only layers whose attention is diffuse. Measured cause: attention mostly does not
average. In middle layers the median head reads 3-17 tokens and 30-70% of attention mass sits on token 0 (the sink).
The layers that do average (0-2, 22-23) have the least smooth V. The doubled noise power that shaping costs
becomes plain error.

**A Wiener post-filter on 2-bit keys helps, on both models tested (positive, replicated).** Realistic cache
simulation (full-precision recent group and sink token), 32 x 1024 WikiText-2 tokens per model, paired bootstrap 95%
intervals:

| Model | 2-bit K, best placement | KL vs round-to-nearest | Sequences improved |
|---|---|---|---|
| Qwen2.5-0.5B | K quantized pre-RoPE | -19.7% [-27.8, -10.6] | 28/32 |
| SmolLM2-360M | K quantized post-RoPE | -30.5% [-39.4, -18.6] | 31/32 |
| SmolLM2-360M | 2-bit K **and** V (filter on both) | -37.6% [-45.0, -27.5] | 31/32 |

- A gain profile calibrated on separate training text and then frozen does as well as one estimated from the
  sequence itself (for example -18.8% vs -19.7%). So the gain does not depend on looking at future tokens.
- Larger when more of the cache is quantized: with no full-precision recent group, Qwen 2-bit K improves 25-36%.
- **Nothing at 3 bits.** Every 3-bit interval crosses zero or goes against the filter. This is the usable regime,
  so as it stands this is not a practical win.
- **It hurts V,** on both models at both bit widths. Value vectors carry high-frequency token-to-token content
  that the filter removes.
- Pre- vs post-RoPE does not generalize. On Qwen with the recent group at full precision, only pre-RoPE
  quantization benefits significantly (post-RoPE: -6.8% [-18.0, +8.5]). On SmolLM2, and on Qwen without the recent
  group, both do, and post-RoPE more.

### What this is not

- Not compared against state-of-the-art KV quantizers (KIVI, KVQuant, QuaRot-style rotations, and others). The
  baseline is per-channel round-to-nearest in 128-token groups. A stronger quantizer may leave less error for the
  filter to remove.
- Two small models (0.36B and 0.5B), one dataset (WikiText-2), simulation only (fake quantization in fp32, no
  packed kernels, no speed or memory measurements).
- About 20 comparisons per model. The 2-bit K result holds across both models and both cache settings, which is
  the evidence that matters. Single marginal intervals in RESULTS.md should not be trusted.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). The scripts carry inline dependencies and run on CPU; each verification
run takes about 1 hour on a laptop.

```bash
cd kv_cache
uv run kv_wiener_verify.py --selftest --model Qwen/Qwen2.5-0.5B       # 4 correctness checks
uv run kv_wiener_verify.py --model Qwen/Qwen2.5-0.5B --windows 32 --ctx 1024 --out ../results/verify-qwen.json
uv run kv_wiener_verify.py --model HuggingFaceTB/SmolLM2-360M --windows 32 --ctx 1024 --out ../results/verify-smol.json
uv run kv_noise_shaping.py --selftest                                   # synthetic noise-shaping check
uv run kv_noise_shaping.py --bits 2 3 --target v kv --windows 8          # projection-hook noise-shaping grid
uv run diag_v_spectrum.py                                               # V smoothness and attention spread per layer
cd .. && uv run kv_cache/report.py > RESULTS.md
```

The self-test checks four things. The custom attention with no quantization matches stock attention (max logit
difference 3e-4 on Qwen). Undoing RoPE recovers the `k_proj` output (relative error 2e-7). The cache mask is
correct. Quantization changes the output.

## Layout

```
kv_cache/
  kv_wiener_verify.py   realistic-cache simulation: quantize inside attention, Wiener arms, bootstrap CIs
  kv_noise_shaping.py   quantizers (RTN, stochastic, 1st/2nd-order error feedback) + projection-hook grid
  diag_v_spectrum.py    V spectrum and attention spread per layer
  report.py             results/*.json -> RESULTS.md
results/                raw outputs, per-sequence KL/NLL for the verification runs
docs/                   literature scan; raw/ = unedited multi-agent research output
```

## Next

- Compare the Wiener filter against KIVI-style 2-bit K and a rotation-based quantizer. This is the test that
  decides whether the filter matters.
- Per-head or per-channel gain profiles in place of one profile per layer.
- Gap 2 in the literature scan: a normalized-innovation (chi-squared) consistency monitor for Kalman-style
  linear-attention memory.
