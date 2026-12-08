# State variables meet LLMs: literature scan (2026-12-07)

Question: are the tools of a classical state-space / estimation course (observers, Kalman filters, Gramians,
pole placement, noise shaping, frequency response) under-used in LLM training and inference?

Short answer: partly. They are used heavily to *analyze* and *compress* models, and rarely as working parts of
the running system (estimation, consistency tests, closed-loop design). Every candidate gap below turned out to
be partly explored, but each kept a narrow open piece.

**How this was made, and how far to trust it.** A multi-agent search: five surveyors (one per concept cluster),
one synthesizer that cut 22 raw gaps to 6, and six prior-art hunters each told to *refute* novelty. Only three
arXiv pages were opened and checked by hand (2611.38968, 2609.07816, 2611.18274). Every other citation, and
every "nothing found", is agent-reported and rests on 6-13 searches, not exhaustive reading. The "open" claims are
the most likely place for this document to be wrong. Raw agent output is in [`raw/`](raw/).

## Where the theory is already in use

| Concept | How LLM research uses it | Example | Maturity |
|---|---|---|---|
| Pole placement | Eigenvalues of A kept inside the unit circle; negative eigenvalues let linear RNNs track state | [LRU](https://arxiv.org/abs/2303.06349), [Grazzi 2025](https://arxiv.org/abs/2411.12537) | mainstream |
| Semiseparable realization | Mamba-2: attention and recurrence as two factorizations of one matrix | [SSD](https://arxiv.org/abs/2405.21060) | mainstream |
| Gramians, balanced truncation | Shrinking SSM state during or after training | [CompreSSM](https://arxiv.org/abs/2510.02823), [GHOST](https://arxiv.org/abs/2602.11408), [Balanced subspaces](https://arxiv.org/abs/2610.36617) | emerging |
| Realization theory | Distilling long convolutions into small recurrences | [Laughing Hyena](https://arxiv.org/abs/2310.18780), [SpectraLDS](https://arxiv.org/abs/2505.17868) | niche |
| LMS / RLS | Delta-rule linear attention is an adaptive filter; test-time training is online regression | [Gated DeltaNet](https://arxiv.org/abs/2412.06464), [Test-time regression](https://arxiv.org/abs/2501.12352) | mainstream |
| Kalman filter | Memory layers that carry covariance and use a real Kalman gain | [Gated KalmaNet](https://arxiv.org/abs/2511.21016), [KLA](https://arxiv.org/abs/2602.10743), [KDN](https://arxiv.org/abs/2609.07816) | emerging |
| Lur'e systems / IQCs | Convergence analysis of optimizers | [Lessard, Recht, Packard](https://arxiv.org/abs/1408.3595) | mainstream |
| Stability boundary | Edge of stability: sharpness hovers at 2/eta | [Damian 2022](https://arxiv.org/abs/2209.15594) | mainstream |
| z-transform of momentum | Optimizers analyzed as filters on the gradient stream | [FSGDM](https://arxiv.org/abs/2411.19671), [Lee & Lee 2026](https://arxiv.org/abs/2608.18415) | emerging |
| PID / LQR | Activation steering over layers or tokens; PI control of RL entropy | [Activation-LQR](https://arxiv.org/abs/2604.19018), [CLABS](https://arxiv.org/abs/2611.18274), [EntroPIC](https://arxiv.org/abs/2511.15248) | emerging |
| Reachability | Which outputs a prompt can force | [What's the Magic Word?](https://arxiv.org/abs/2310.04444) | niche |
| Sampling / aliasing | RoPE frequencies and context extension | [YaRN](https://arxiv.org/abs/2309.00071), [RoPE phase modulation](https://arxiv.org/abs/2602.10959) | mainstream |
| Noise shaping | Sigma-delta and error-diffusion quantization of *weights* | [SDQ-LLM](https://arxiv.org/abs/2510.03275), [Qronos](https://arxiv.org/abs/2505.11695) | emerging |
| Transform coding | Token-axis DCT with hard truncation of the KV cache | [FreqKV](https://arxiv.org/abs/2505.00570) | emerging |

Entry point: the 2026 survey [When control meets large language models](https://arxiv.org/abs/2602.03433).

## Six candidate gaps, after a skeptic tried to kill each one

1. **Noise-shaped KV-cache quantization along the token axis** (partly explored). Carry each channel's rounding
   error into the next token so quantization noise lands at high sequence frequency, where attention's averaging
   should reject it; optional Wiener post-filter using the known noise spectrum. *Open:* no KV quantizer found that
   carries residuals across tokens; [Shin 2026](https://arxiv.org/abs/2611.38968) does it for recurrent state only.
   *Tested here:* see [RESULTS.md](../RESULTS.md) and the README. Error feedback is negative; a Wiener post-filter on
   pre-RoPE K is the surviving piece.
2. **Normalized innovation squared (NIS) as a failure detector for Kalman-style memory** (partly explored).
   Kalman-style linear-attention layers already compute an innovation and its covariance; normalize them into a
   per-head chi-squared statistic and test whether it predicts retrieval failure. *Open:* no paper tests
   calibration of these covariances or uses NIS as a detector ([Memory by Design](https://arxiv.org/abs/2605.31163)
   leaves calibration to future work). Prior art with heuristic triggers: [SR-TTT](https://arxiv.org/abs/2603.06642),
   [HOLA](https://huggingface.co/papers/2607.02303).
3. **An observer in front of closed-loop activation steering** (partly explored). Token-level steering feeds noisy
   per-token probe scores into a PI loop; insert a Kalman filter with Q/R fitted from measured probe variance (LQG
   structure). *Open:* [CLABS](https://arxiv.org/abs/2611.18274)'s leaky integral is a hand-tuned steady-state Kalman
   filter, but its proportional path runs on raw scores, and nobody has measured whether probe noise causes over-steering.
4. **Lock-in frequency response of the training loop** (partly explored). Dither the learning rate sinusoidally and
   demodulate the loss to get a running loop gain G(f, t); margins should shrink before loss spikes. *Open:* the
   mechanism itself. High bar: [critical sharpness](https://arxiv.org/abs/2601.16979) is already a cheap gain margin and
   [weight-update spectrum monitors](https://huggingface.co/papers/2606.28116) warn 9k-17k steps ahead;
   [2610.36778](https://arxiv.org/abs/2610.36778) finds linearized margins break down in LLM pretraining.
5. **Higher-order filters in Adam** (premise wrong). The pitch said a 2-pole low-pass at matched cutoff has less phase
   lag than Adam's 1-pole EMA; it has more (-90 deg vs -45 deg at cutoff). [AdEMAMix](https://arxiv.org/abs/2409.03137),
   [Grokfast](https://arxiv.org/abs/2405.20233), [AdamSSM](https://arxiv.org/abs/2206.02034) cover real-pole designs.
   *Open:* underdamped pole pairs, and a true lead-lag compensator designed to a phase-margin target.
6. **Kalman filter for speculative-decoding draft length** (mostly done). [AdaEDL](https://arxiv.org/abs/2410.18351),
   [GammaTune](https://arxiv.org/abs/2504.00030), [EESD](https://arxiv.org/abs/2406.03853) already filter accept/reject
   history. *Open:* a time-varying gain, which only helps if acceptance stays autocorrelated after conditioning on
   entropy, which nobody has measured.
