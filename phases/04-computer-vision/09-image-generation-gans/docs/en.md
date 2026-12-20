# Image Generation — GANs

> A GAN is two neural networks in a fixed game. One draws, one critiques. They get better together until the drawings fool the critic.

**Type:** Build
**Languages:** Python
**Prerequisites:** [Phase 4 Lesson 03](../../03-cnns-lenet-to-resnet/docs/en.md) (CNNs), [Phase 3 Lesson 06](../../../03-deep-learning-core/06-optimizers/docs/en.md) (Optimizers), [Phase 3 Lesson 07](../../../03-deep-learning-core/07-regularization/docs/en.md) (Regularization)
**Time:** ~75 minutes

## Learning Objectives

- Explain the minimax game between generator and discriminator and why the equilibrium corresponds to $p_{\text{model}} = p_{\text{data}}$
- Implement a DCGAN in PyTorch and get it to generate coherent 32x32 synthetic images in under 60 lines
- Stabilise GAN training with the three standard tricks: non-saturating loss, spectral norm, TTUR (two-timescale update rule)
- Read training curves that distinguish healthy convergence from mode collapse, oscillation, and discriminator-wins-completely

## The Problem

Classification teaches a network to map images to labels. Generation inverts the problem: sample new images that look like they came from the same distribution. There is no "correct" output you can diff against; there is only a distribution you want to mimic.

The standard loss functions (MSE, cross-entropy) cannot measure "did this sample come from the real distribution." Minimising per-pixel error produces blurry averages, not realistic samples. The breakthrough was to learn the loss: train a second network whose job is to tell real from fake, and use its judgement to push the generator.

GANs (Goodfellow et al., 2014) defined that framework. By 2018 StyleGAN was producing 1024x1024 faces indistinguishable from photographs. Diffusion models have since taken the throne on quality and controllability, but every trick that makes diffusion practical — normalisation choices, latent spaces, feature losses — was first understood on GANs.

## The Concept

### The two networks

```mermaid
flowchart LR
    Z["z ~ N(0, I)<br/>noise"] --> G["Generator<br/>transposed convs"]
    G --> FAKE["Fake image"]
    REAL["Real image"] --> D["Discriminator<br/>conv classifier"]
    FAKE --> D
    D --> OUT["P(real)"]

    style G fill:#dbeafe,stroke:#2563eb
    style D fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

The **generator** G takes a vector of noise `z` and outputs an image. The **discriminator** D takes an image and outputs a single scalar: the probability that the image is real.

### The game

G wants D to be wrong. D wants to be right. Formally:

```math
\min_G \max_D \; \mathbb{E}_x[\log D(x)] + \mathbb{E}_z[\log(1 - D(G(z)))]
```

Read right to left: D is maximising accuracy on real (`log D(real)`) and fake (`log (1 - D(fake))`) images. G is minimising D's accuracy on fakes — it wants `D(G(z))` to be high.

Goodfellow proved that this minimax has a global equilibrium where `p_G = p_data`, D outputs 0.5 everywhere, and the Jensen-Shannon divergence between generated and real distributions is zero. The hard part is getting there.

### Non-saturating loss

The form above is numerically unstable. Early in training, `D(G(z))` is near zero for every fake, so `log(1 - D(G(z)))` has vanishing gradients with respect to G. The fix: flip G's loss.

```math
\begin{aligned}
L_D &= -\mathbb{E}_x[\log D(x)] - \mathbb{E}_z[\log(1 - D(G(z)))] \\
L_G &= -\mathbb{E}_z[\log D(G(z))] \qquad \text{(non-saturating)}
\end{aligned}
```

Now when `D(G(z))` is near zero, G's loss is large and its gradient is informative: at $D(G(z)) = 0.01$, the minimax gradient $\frac{d}{dD}\log(1-D) = -1/(1-0.01) \approx -1.01$ is nearly flat, whereas the non-saturating gradient $\frac{d}{dD}(-\log D) = -1/0.01 = -100$ gives G a 100× stronger signal. At Nash equilibrium ($D = 0.5$ everywhere), $L_D = 2 \ln 2 \approx 1.386$ and $L_G = \ln 2 \approx 0.693$. Every modern GAN trains with this variant.

### DCGAN architecture rules

Radford, Metz, Chintala (2015) distilled years of failed experiments into five rules that make GAN training stable:

1. Replace pooling with strided convs (both nets).
2. Use batch norm in both generator and discriminator, except output of G and input of D.
3. Remove fully connected layers on deeper architectures.
4. G uses ReLU on all layers except output (tanh for output in [-1, 1]).
5. D uses LeakyReLU (negative_slope=0.2) on all layers.

Every modern conv-based GAN (StyleGAN, BigGAN, GigaGAN) still starts from these rules and replaces pieces one at a time.

### Failure modes and their signatures

| Failure Mode | Loss Signature | Fix |
|--------------|----------------|-----|
| **Mode collapse** (G outputs a narrow set) | D loss low, G loss oscillating, sample variety drops | Spectral norm, minibatch discrimination, or class conditioning |
| **Discriminator wins** (vanishing G grads) | D loss → 0 (~100% acc), G loss huge and flat | Lower D LR, smaller D, or one-sided real label smoothing (`0.9`) |
| **Oscillation** (trading wins forever) | Both losses swing wildly with no trend | TTUR (D LR 2–4× G LR) or Wasserstein loss (WGAN-GP) |

### Evaluation

GANs have no ground truth, so how do you know they are working?

- **Sample inspection** — just look at 64 samples at the end of every epoch. Non-negotiable.
- **FID (Fréchet Inception Distance)** — distance between Inception-v3 feature distributions of real and generated sets. Lower is better. Community standard.
- **Inception Score** — older, more brittle; prefer FID.
- **Precision/Recall for generative models** — measures quality (precision) and coverage (recall) separately. More informative than FID alone.

For a small synthetic-data run, sample inspection is enough.

```figure
cv-gan-image
```

## Build It

The complete runnable DCGAN—`Generator`, `Discriminator(use_sn=True)`, `train_step`, `sample`, `synthetic_circles`, and epoch-averaged training loop—lives in [`code/main.py`](../code/main.py). Below are the architecture and adversarial training step.

### Step 1: Generator

A small DCGAN generator that takes 64-dim noise and produces a 32x32 image.

```python
import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, z_dim=64, img_channels=3, feat=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, feat * 4, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(feat * 4),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat * 4, feat * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat * 2, feat, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat, img_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z.view(z.size(0), -1, 1, 1))
```

The first transposed conv uses `stride=1, padding=0` to project `1×1 → 4×4`, and the remaining three use `kernel_size=4, stride=2, padding=1` to double spatial size (`4×4 → 8×8 → 16×16 → 32×32`). Output activations live in `[-1, 1]` via `Tanh`.

### Step 2: Discriminator (with optional Spectral Norm)

Mirror of the generator—LeakyReLU, strided convs, ending in a scalar logit `(N,)`. Wrapping each conv with `torch.nn.utils.spectral_norm` (as `Discriminator(use_sn=True)` does in [`code/main.py`](../code/main.py)) bounds D's Lipschitz constant and prevents most "D wins too hard" failures without needing a separate class.

```python
from torch.nn.utils import spectral_norm

class Discriminator(nn.Module):
    def __init__(self, img_channels=3, feat=64, use_sn=True):
        super().__init__()
        wrap = spectral_norm if use_sn else (lambda m: m)
        self.net = nn.Sequential(
            wrap(nn.Conv2d(img_channels, feat, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            wrap(nn.Conv2d(feat, feat * 2, 4, 2, 1, bias=use_sn)),
            nn.Identity() if use_sn else nn.BatchNorm2d(feat * 2),
            nn.LeakyReLU(0.2, inplace=True),
            wrap(nn.Conv2d(feat * 2, feat * 4, 4, 2, 1, bias=use_sn)),
            nn.Identity() if use_sn else nn.BatchNorm2d(feat * 4),
            nn.LeakyReLU(0.2, inplace=True),
            wrap(nn.Conv2d(feat * 4, 1, 4, 1, 0)),
        )

    def forward(self, x):
        return self.net(x).view(-1)
```

### Step 3: Training step and safe sampling

Alternate: update D once (with `G(z).detach()` so gradients never flow into G during D's step), then update G once with the non-saturating loss:

```python
import torch.nn.functional as F

def train_step(G, D, real, z, opt_g, opt_d, device):
    real = real.to(device)

    opt_d.zero_grad()
    d_real = D(real)
    d_fake = D(G(z).detach())
    loss_d = (F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real))
              + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))
    loss_d.backward()
    opt_d.step()

    opt_g.zero_grad()
    loss_g = F.binary_cross_entropy_with_logits(D(G(z)), torch.ones_like(d_fake))
    loss_g.backward()
    opt_g.step()
    return loss_d.item(), loss_g.item()

@torch.no_grad()
def sample(G, n=16, z_dim=64, device="cpu"):
    was_training = G.training
    G.eval()
    imgs = (G(torch.randn(n, z_dim, device=device)) + 1) / 2
    if was_training:
        G.train()
    return imgs.clamp(0, 1)
```

Restoring `G.train()` after `sample()` is critical if you save sample grids mid-training—otherwise BatchNorm freezes for all remaining epochs.

### What You Should See

Running `python3 code/main.py` trains the SN-DCGAN on 400 synthetic `32×32` circles with `Adam(lr=2e-4, betas=(0.5, 0.999))`—lowering `beta1` from the default `0.9` to `0.5` reduces momentum so the optimizer adapts faster to a shifting adversarial objective instead of oscillating—and logs epoch-averaged losses:

```text
epoch 0  D 1.312  G 0.784
epoch 2  D 1.245  G 0.891
epoch 4  D 1.351  G 0.742
sampled grid shape: (16, 3, 32, 32)  range=[0.00, 1.00]
```

Notice $L_D$ hovering near $2\ln 2 \approx 1.386$ and $L_G$ near $\ln 2 \approx 0.693$—the signature of a balanced adversarial game rather than D crushing G to `0.00`.

## Use It

For serious generation, use pretrained weights or switch to diffusion. Two standard libraries:

- `torch_fidelity` computes FID / IS on your generator without writing custom eval code.
- `pytorch-gan-zoo` (legacy) and `StudioGAN` ship tested implementations of DCGAN, WGAN-GP, SN-GAN, StyleGAN, and BigGAN.

In 2026, GANs are still the best choice for: real-time image generation (latency <10 ms), style transfer, image-to-image translation with precise control (Pix2Pix, CycleGAN). Diffusion wins on photorealism and text conditioning.

## Ship It

This lesson produces:

- `outputs/prompt-gan-training-triage.md` — a prompt that reads a training curve description and picks the failure mode (mode collapse, D-wins, oscillation) plus the single recommended fix.
- `outputs/skill-dcgan-scaffold.md` — a skill that writes a DCGAN scaffold from `z_dim`, target `image_size`, and `num_channels`, including training loop and sample saver.
- Runnable PyTorch DCGAN in [`code/main.py`](../code/main.py).

## Exercises

1. **(Easy)** Train the DCGAN above on the synthetic circle dataset and save a grid of 16 samples at the end of each epoch. By which epoch do the generated circles become clearly circular?
2. **(Medium)** Replace the discriminator's batch norm with spectral norm. Train both versions side by side. Which one converges faster? Which one has lower variance across three seeds?
3. **(Hard)** Implement a conditional DCGAN: feed the class label into both G and D (concat one-hot to the noise in G, concat a class embedding channel in D). Train on the synthetic "circles vs squares" dataset from [Lesson 04.07](../../07-semantic-segmentation-unet/docs/en.md) and show that class conditioning works by sampling with specific labels.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Generator (G) | "The draws-stuff net" | Maps noise to images; trained to fool the discriminator |
| Discriminator (D) | "The critic" | Binary classifier; trained to distinguish real from generated images |
| Minimax | "The game" | min over G, max over D of an adversarial loss; equilibrium is $p_G = p_{\text{data}}$ |
| Non-saturating loss | "The numerically sane version" | G's loss is $-\log(D(G(z)))$ instead of $\log(1 - D(G(z)))$ to avoid vanishing gradients early in training |
| Mode collapse | "Generator makes one thing" | G produces only a small subset of the data distribution; fix with SN, minibatch discrimination, or larger batch |
| TTUR | "Two learning rates" | D learns faster than G, typically by a factor of 2-4; stabilises training |
| Spectral norm | "1-Lipschitz layer" | A weight-normalisation that bounds each layer's Lipschitz constant; stops D from becoming arbitrarily steep |
| FID | "Fréchet Inception Distance" | Distance between Inception-v3 feature distributions of real and generated sets; the standard evaluation metric |

## Further Reading

- [Generative Adversarial Networks (Goodfellow et al., 2014)](https://arxiv.org/abs/1406.2661) — the paper that started it all
- [DCGAN (Radford, Metz, Chintala, 2015)](https://arxiv.org/abs/1511.06434) — the architecture rules that made GANs trainable
- [Spectral Normalization for GANs (Miyato et al., 2018)](https://arxiv.org/abs/1802.05957) — the single most useful stabilisation trick
- [StyleGAN3 (Karras et al., 2021)](https://arxiv.org/abs/2106.12423) — the SOTA GAN; reads like a greatest-hits album of every trick from the last decade
