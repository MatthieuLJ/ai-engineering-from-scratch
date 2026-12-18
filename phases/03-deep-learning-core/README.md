# Phase 3: Deep Learning Core

> Neural networks from first principles. No frameworks until you build one yourself.

## Start this phase on GitHub

**Prerequisites:** Phase 1 foundations—specifically Linear Algebra (01.02), Calculus & Chain Rule (01.05), Gradient Descent (01.08), and Autograd (01.13)—plus Phase 2 evaluation and regularization vocabulary (02.02, 02.03, 02.10).

## Phase 3 Roadmap

| Arc | Lessons | What you build |
|-----|---------|----------------|
| **1. Foundations** | [01 Perceptron](01-the-perceptron/) – [03 Backpropagation](03-backpropagation/) | Linear boundaries, multi-layer forward pass, and exact reverse-mode chain rule |
| **2. Training Mechanics** | [04 Activations](04-activation-functions/) – [07 Regularization](07-regularization/) | Non-linearities, loss functions, Adam/AdamW, dropout, and LayerNorm/RMSNorm |
| **3. Stability & Frameworks** | [08 Weight Init](08-weight-initialization/) – [13 Debugging](13-debugging-neural-networks/) | Xavier/Kaiming init, LR schedules, your own mini framework, PyTorch, JAX, and silent-bug diagnostics |

Lessons 01–10 are pure standard-library code (with Python, TypeScript, Julia, and Rust ports in each lesson's `code/` directory). Lessons 11–13 transition to PyTorch and JAX.

**First lesson:** [The Perceptron](01-the-perceptron/)

Run this command from the repository root:

```bash
python3 phases/03-deep-learning-core/01-the-perceptron/code/perceptron.py
```

Keep the command, exit code, converged gate results, XOR failure of a single
perceptron, and the final two-layer XOR predictions.

**Next action:** Explain why one linear boundary cannot solve XOR, then
continue to [Multi-Layer Networks and Forward Pass](02-multi-layer-networks/).

Browse the [full Phase 3 lesson list](../../README.md#phase-3) or the
[cross-phase roadmap](../../ROADMAP.md).
