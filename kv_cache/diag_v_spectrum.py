# /// script
# requires-python = ">=3.10"
# dependencies = ["torch>=2.2", "transformers>=4.44", "datasets>=2.20", "numpy"]
# ///
"""Why noise shaping did not transfer: (1) is V low-pass along tokens? (2) how peaked is attention?"""
import torch, math
from transformers import AutoModelForCausalLM, AutoTokenizer
from kv_noise_shaping import load_windows, kv_modules
M = "Qwen/Qwen2.5-0.5B"
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32, attn_implementation="eager").eval()
W = load_windows(tok, 512, 4)
spec = []
def hook(_m, _i, out):
    x = out - out.mean(1, keepdim=True)
    P = torch.fft.rfft(x, dim=1).abs().pow(2).mean(dim=(0, 2)); F = P.numel()
    spec.append((P[F//2:].mean() / P[1:F//8].mean()).item())
hs = [m.register_forward_hook(hook) for k, m, _ in kv_modules(model) if k == "v"]
with torch.no_grad():
    out = model(W, output_attentions=True)
for h in hs: h.remove()
print("V signal HF/LF energy ratio per layer (white noise = 1, smooth << 1):")
print(" ".join(f"{s:.2f}" for s in spec))
print(f"median {sorted(spec)[len(spec)//2]:.2f}")
# attention: effective number of tokens read = exp(entropy), for query positions >= 256
eff, sink = [], []
for A in out.attentions:
    a = A[:, :, 256:, :].clamp_min(1e-12)
    eff.append(torch.exp(-(a * a.log()).sum(-1)).median().item())
    sink.append(A[:, :, 256:, 0].mean().item())
print("median effective tokens attended per layer:", " ".join(f"{e:.0f}" for e in eff))
print("mean attention mass on token 0 (sink) per layer:", " ".join(f"{s:.2f}" for s in sink))
