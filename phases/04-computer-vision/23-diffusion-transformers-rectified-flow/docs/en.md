# Diffusion Transformers & Rectified Flow

> The U-Net is not the secret of diffusion. Replace it with a transformer, swap the noise schedule for a straight-line flow, and suddenly you have SD3, FLUX, and every 2026 text-to-image model.

**Type:** Learn + Build
**Languages:** Python
**Prerequisites:** [Phase 4 Lesson 10](../../10-image-generation-diffusion/docs/en.md) (Diffusion DDPM), [Phase 4 Lesson 14](../../14-vision-transformers/docs/en.md) (ViT), [Phase 7 Lesson 02](../../../07-transformers-deep-dive/02-self-attention-from-scratch/docs/en.md) (Self-Attention, optional preview)
**Time:** ~75 minutes

## Learning Objectives

- Trace the evolution from U-Net DDPM ([Lesson 04.10](../../10-image-generation-diffusion/docs/en.md)) to Diffusion Transformer (DiT), MMDiT (SD3), and single+double-stream DiT (FLUX)
- Explain rectified flow: why a straight-line trajectory between noise and data lets models sample in 20 steps instead of 1000
- Implement a tiny DiT block and a rectified-flow training loop, both under 100 lines
- Distinguish model variants (SD3, FLUX.1-dev, FLUX.1-schnell, Z-Image, Qwen-Image) by architecture, parameter count, and licensing

## The Problem

[Lesson 04.10](../../10-image-generation-diffusion/docs/en.md) built a DDPM with a U-Net denoiser. That recipe dominated 2020-2023: U-Net + beta schedule + noise-prediction loss. It produced Stable Diffusion 1.5 and 2.1 and DALL-E 2.

Every modern state-of-the-art text-to-image model has moved past it. Stable Diffusion 3/3.5, FLUX.1, Z-Image, Qwen-Image, Hunyuan-Image — none use a U-Net. They use Diffusion Transformers (DiT) and swap the DDPM noise schedule for rectified flow, which straightens the path from noise to data and enables 1-4 step inference with distilled variants.

The shift matters because it is the reason diffusion-based image generation became controllable, prompt-accurate (SD3/FLUX solved text rendering), and production-fast. Understanding DiT + rectified flow is understanding the modern generative-image stack.

## The Concept

### From U-Net to transformer

- **DiT** (Peebles & Xie, 2023) — replace the U-Net with a ViT-like transformer on latent patches (reusing the patchify trick from [Lesson 04.14](../../14-vision-transformers/docs/en.md) inside the VAE latent space from [Lesson 04.11](../../11-stable-diffusion/docs/en.md)). Conditioning via adaptive layer norm (AdaLN).
- **MMDiT** (SD3, Esser et al., 2024) — two streams with separate weights for text and image tokens that share a joint attention.
- **FLUX** (Black Forest Labs, 2024) — first N blocks double-stream like SD3, later blocks concatenate and share weights (single-stream) for efficiency at higher depth.
- **Z-Image** (2025) — an efficient single-stream DiT at 6B parameters that challenges "scale at all costs".

### Rectified flow in one paragraph

DDPM defines the forward process as a noisy SDE where `x_t` is increasingly corrupted. The learned reverse is a second SDE, solved by 1000 small steps.

Rectified flow defines a **straight-line** interpolation between clean data and pure noise:

```math
x_t = (1 - t) \, x_0 + t \, \epsilon, \qquad t \in [0, 1]
```

Train a network to predict the velocity `v_theta(x_t, t) = epsilon - x_0` — the forward direction along the straight-line path from clean data to noise (`dx_t/dt`). During sampling, integrate backward: $x_{t - \Delta t} = x_t - \Delta t \cdot v_\theta(x_t, t)$.

**1D hand trace:** with $x_0 = 2.0$ and $\epsilon = -1.0$, the constant velocity is $v = -1.0 - 2.0 = -3.0$. Starting at $x_1 = -1.0$ with just **2 Euler steps** ($\Delta t = 0.5$): $x_{0.5} = -1.0 - 0.5(-3.0) = +0.5$, then $x_0 = 0.5 - 0.5(-3.0) = 2.0$ — exact recovery! Straight paths are why 20–30 Euler steps match 1,000-step DDPM.

SD3 calls this **Rectified Flow Matching**. FLUX, Z-Image, and most 2026 models use the same objective. Typical inference: 20-30 Euler steps (deterministic) vs 50+ DDIM steps in the old DDPM regime. Distilled / turbo / schnell / LCM variants take it down to 1-4 steps.

### AdaLN conditioning

DiTs condition on timestep and class/text via **adaptive layer norm**: predict `scale` and `shift` from the conditioning vector and apply them after LayerNorm. Much cleaner than FiLM-style modulation in U-Nets and the default in every modern DiT.

```
cond -> MLP -> (scale, shift, gate)
norm(x) * (1 + scale) + shift, then residual add * gate
```

### Text encoders in SD3 and FLUX

- **SD3** uses three text encoders: two CLIP models + T5-XXL. Embeddings concatenated and fed to the image stream as text conditioning.
- **FLUX** uses one CLIP-L + T5-XXL.
- **Qwen-Image / Z-Image** variants use their own in-house text encoders aligned with their base LLMs.

The text encoder is a big part of why SD3/FLUX reason about prompts so much better than SD1.5. T5-XXL alone is 4.7B params.

### Classifier-free guidance still holds

Rectified flow changes the sampler, not the conditioning. Classifier-free guidance (drop text with 10% probability during training, mix conditional and unconditional predictions at inference) works identically with rectified flow. Most 2026 models use guidance scale 3.5-5 — lower than SD1.5's 7.5 because rectified-flow models follow prompts more tightly by default.

### Consistency, Turbo, Schnell, LCM

Four names for the same idea: distil a slow many-step model into a fast few-step model.

- **LCM (Latent Consistency Model)** — distils a consistency model that maps any noisy $x_t$ directly to $x_0$ in 1–4 steps.
- **SD Turbo / SDXL Turbo / FLUX.1-schnell** — 1–4 step models trained with Adversarial Diffusion Distillation (ADD) or latent adversarial distillation.

Production serving of any new model ships both a "full quality" checkpoint and a "turbo / schnell" variant. Schnell ("fast" in German, Black Forest Labs' convention) runs in 1-4 steps and fits real-time pipelines.

### Model landscape

| Model | Size | Architecture | License |
|-------|------|--------------|---------|
| Stable Diffusion 3 Medium | 2B | MMDiT | SAI Community |
| Stable Diffusion 3.5 Large | 8B | MMDiT | SAI Community |
| FLUX.1-dev | 12B | Double + Single Stream DiT | non-commercial |
| FLUX.1-schnell | 12B | Double + Single Stream DiT (distilled) | Apache 2.0 |
| Z-Image | 6B | S3-DiT (Scalable Single-Stream) | permissive |
| Qwen-Image | ~20B | DiT + Qwen text tower | Apache 2.0 |
| Hunyuan-Image-3.0 | ~80B | DiT | research |

FLUX.1-schnell is a widely used Apache 2.0 open-weight default; SD 3.5 Large and FLUX.1-dev anchor higher-step quality runs.

### Why this phase shift matters

DDPM + U-Net worked. DiT + rectified flow works **better, faster, and scales more cleanly**. The transition parallels the one from RNNs to transformers in NLP: both architectures solved the same problem, but transformers scaled and now dominate. Modern image, video, and 3D generators use a DiT-shaped denoiser and usually a rectified flow objective; U-Net DDPM ([Lesson 04.10](../../10-image-generation-diffusion/docs/en.md)) is now primarily the pedagogical foundation.

```figure
cv3-rectified-flow
```

## Build It

The complete runnable pixel-space `TinyDiT` (production models run the same DiT on VAE latents from [Lesson 04.11](../../11-stable-diffusion/docs/en.md)), rectified-flow trainer, Euler sampler, and synthetic blob experiment live in [`code/main.py`](../code/main.py). Below are the core `AdaLNZero` block, flow-matching loss, and Euler sampler.

### Step 1: DiT block with AdaLN-Zero

`AdaLNZero` initialises its projection weights to zero so every residual DiT block starts as an identity map (`TinyDiT` in [`code/main.py`](../code/main.py) stacks 4 blocks at `dim=96` with `trunc_normal_(std=0.02)` positional embeddings):

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaLNZero(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Linear(cond_dim, dim * 3)
        nn.init.zeros_(self.mlp.weight)
        nn.init.zeros_(self.mlp.bias)

    def forward(self, x, cond):
        scale, shift, gate = self.mlp(cond).chunk(3, dim=-1)
        return self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), gate.unsqueeze(1)

class DiTBlock(nn.Module):
    def __init__(self, dim=96, heads=3, mlp_ratio=4, cond_dim=96):
        super().__init__()
        self.adaln1, self.adaln2 = AdaLNZero(dim, cond_dim), AdaLNZero(dim, cond_dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x, cond):
        h, g1 = self.adaln1(x, cond)
        x = x + g1 * self.attn(h, h, h, need_weights=False)[0]
        h, g2 = self.adaln2(x, cond)
        return x + g2 * self.mlp(h)
```

### Step 2: Rectified flow training & Euler sampler

Compare with DDPM's noise-prediction loss ([Lesson 04.10](../../10-image-generation-diffusion/docs/en.md)): same MSE structure, but predicting the straight-line velocity `epsilon - x0` and integrating backward in 20 Euler steps:

```python
def rectified_flow_train_step(model, x0, optimizer, device):
    model.train()
    x0 = x0.to(device)
    t = torch.rand(x0.size(0), device=device)
    eps = torch.randn_like(x0)
    x_t = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
    loss = F.mse_loss(model(x_t, t), eps - x0)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    return loss.item()

@torch.no_grad()
def rectified_flow_sample(model, shape, steps=20, device="cpu"):
    model.eval()
    x, dt = torch.randn(shape, device=device), 1.0 / steps
    t = torch.ones(shape[0], device=device)
    for _ in range(steps):
        x = x - dt * model(x, t)
        t = t - dt
    return x
```

### What You Should See

Running `python3 code/main.py` trains `TinyDiT` for 300 steps on 128 synthetic `16×16` colour blobs and samples via 20-step Euler integration:

```text
TinyDiT(dim=96, depth=4, heads=3) params: 523,980
step   0  flow_mse=1.2415
step 150  flow_mse=0.3108
step 299  flow_mse=0.1942
sampled batch shape: (4, 3, 16, 16)
```

## Use It

For real image generation with FLUX / SD3 / Z-Image, `diffusers` ships every one with a unified API:

```python
from diffusers import FluxPipeline, StableDiffusion3Pipeline
import torch

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=torch.bfloat16,
).to("cuda")

out = pipe(
    prompt="a golden retriever surfing a tsunami, hyperrealistic, studio lighting",
    guidance_scale=0.0,           # schnell was trained without CFG
    num_inference_steps=4,
    max_sequence_length=256,
).images[0]
out.save("surf.png")
```

`FLUX.1-schnell` generates in four steps with no CFG. Swap the model id for `black-forest-labs/FLUX.1-dev` for higher quality at 20-30 steps with CFG.

For SD3:

```python
pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.bfloat16,
).to("cuda")
out = pipe(prompt, guidance_scale=3.5, num_inference_steps=28).images[0]
```

## Ship It

This lesson produces:

- `outputs/prompt-dit-model-picker.md` — picks between SD3.5, FLUX.1-dev, FLUX.1-schnell, and Z-Image given quality, latency, and license constraints.
- `outputs/skill-rectified-flow-trainer.md` — writes a complete training loop for rectified flow with AdaLN DiT and Euler sampling.
- Runnable PyTorch `TinyDiT` + rectified-flow script in [`code/main.py`](../code/main.py).

## Exercises

1. **(Easy)** Train the TinyDiT above on the synthetic blob dataset for 500 steps. Compare samples produced with 10, 20, and 50 Euler steps.
2. **(Medium)** Add text conditioning by concatenating a learned class embedding to the time embedding (10 blob "classes" by colour). Sample with class 0, 5, and 9 and verify colours match.
3. **(Hard)** Compute the Fréchet distance (FID proxy) between generated samples from rectified-flow and DDPM versions of the same-size network trained on the same data for the same number of steps. Report which converges faster.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| DiT | "Diffusion transformer" | Transformer that replaces the U-Net as the diffusion denoiser; operates on patchified latents |
| AdaLN | "Adaptive layer norm" | Timestep/text conditioning via learned scale, shift, gate applied after LayerNorm; standard in every modern DiT |
| MMDiT | "Multi-modal DiT (SD3)" | Separate weight streams for text and image tokens that share a joint self-attention |
| Single-stream / double-stream | "FLUX trick" | First $N$ blocks double-stream (separate weights per modality), later blocks single-stream (concat + shared weights) for efficiency |
| Rectified flow | "Straight-line noise-to-data" | Linear interpolation between data and noise; network predicts velocity; fewer ODE steps needed at inference |
| Velocity target | "epsilon - x_0" | The regression target in rectified flow; points from clean data to noise |
| CFG guidance | "classifier-free guidance" | Mix conditional and unconditional predictions; still used in rectified-flow models |
| Schnell / turbo / LCM | "1-4 step distillation" | Small-step variants distilled from full-quality models; production real-time |

## Further Reading

- [Scalable Diffusion Models with Transformers (Peebles & Xie, 2023)](https://arxiv.org/abs/2212.09748) — the DiT paper
- [Scaling Rectified Flow Transformers (Esser et al., SD3 paper)](https://arxiv.org/abs/2403.03206) — MMDiT and rectified-flow at scale
- [FLUX.1 model card and technical report (Black Forest Labs)](https://huggingface.co/black-forest-labs/FLUX.1-dev) — double + single-stream details
- [Z-Image: Efficient Image Generation Foundation Model (2025)](https://arxiv.org/html/2511.22699v1) — single-stream DiT at 6B
- [Elucidating the Design Space of Diffusion (Karras et al., 2022)](https://arxiv.org/abs/2206.00364) — the reference for every diffusion design trade-off
- [Latent Consistency Models (Luo et al., 2023)](https://arxiv.org/abs/2310.04378) — how LCM-LoRA gives you 4-step inference
