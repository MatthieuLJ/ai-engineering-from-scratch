# Backpropagation from Scratch

> Backpropagation is the algorithm that makes learning possible. Without it, neural networks are just expensive random number generators.

**Type:** Build
**Languages:** Python, TypeScript, Julia, Rust
**Prerequisites:** [Phase 1 Lesson 5](../../../01-math-foundations/05-chain-rule-and-autodiff/docs/en.md) (Chain Rule & Autodiff), [Lesson 03.02](../../02-multi-layer-networks/docs/en.md) (Multi-Layer Networks)
**Time:** ~120 minutes

## Learning Objectives

- Implement a Value-based autograd engine that builds a computational graph and computes gradients via topological sort
- Derive the backward pass for addition, multiplication, and sigmoid using the chain rule
- Train a multi-layer network on XOR and circle classification using only your from-scratch backpropagation engine
- Identify the vanishing gradient problem in deep sigmoid networks and explain why gradients shrink exponentially

## The Problem

Your network has a single hidden layer with 768 inputs and 3072 outputs. That's 2,359,296 weights. It made a wrong prediction. Which weights caused the error? Testing each weight individually means 2.3 million forward passes. Backpropagation computes all 2.3 million gradients in a single backward pass. That's not an optimization. That's the difference between trainable and impossible.

The naive approach: take one weight, nudge it by a tiny amount, run the forward pass again, measure whether the loss went up or down. That gives you the gradient for that weight. Now do it for every weight in the network. Multiply by thousands of training steps and millions of data points. You'd need geological time to train anything useful.

Backpropagation solves this. One forward pass, one backward pass, all gradients computed. The trick is the chain rule from calculus, applied systematically to a computational graph. This is the algorithm that made deep learning practical. Without it, we'd still be stuck on toy problems.

## The Concept

### The Chain Rule, Applied to Networks

In [Phase 1 Lesson 5](../../../01-math-foundations/05-chain-rule-and-autodiff/docs/en.md) you built a scalar `Value` autograd engine using the chain rule ($\frac{dy}{dx} = f'(g(x)) \cdot g'(x)$). Here we connect that graph directly to the multi-layer matrices from [Lesson 02](../../02-multi-layer-networks/docs/en.md), derive the layer-level backward equations, and see why deep sigmoid networks suffer from vanishing gradients.

### Computational Graphs

Every forward pass builds a graph. Each node is an operation (multiply, add, sigmoid). Each edge carries a value forward and a gradient backward.

```mermaid
graph LR
    x["x"] --> mul["*"]
    w["w"] --> mul
    mul -- "z1 = w*x" --> add["+"]
    b["b"] --> add
    add -- "z2 = z1 + b" --> sig["sigmoid"]
    sig -- "a = sigmoid(z2)" --> loss["Loss"]
    y["target"] --> loss
```

Forward pass: values flow left to right. $x$ and $w$ produce $z_1 = w x$. Add $b$ to get $z_2$. Sigmoid gives activation $a$. Compare $a$ to target $y$ using the loss function.

Backward pass: gradients flow right to left. Start with $\partial L/\partial a$ (how loss changes with the activation). Multiply by $\partial a/\partial z_2$ (sigmoid derivative). That gives $\partial L/\partial z_2$. Split into $\partial L/\partial b$ (which equals $\partial L/\partial z_2$, since $z_2 = z_1 + b$) and $\partial L/\partial z_1$. Then $\partial L/\partial w = \partial L/\partial z_1 \cdot x$ and $\partial L/\partial x = \partial L/\partial z_1 \cdot w$.

Every node in the graph has one job during the backward pass: take the gradient coming from above, multiply by its local derivative, and pass it down. The forward pass stores every intermediate value ($z$ and $a$) so the backward pass can reuse them — trading memory for speed.

### Vanishing Gradients

At each sigmoid layer, the backward gradient is multiplied by $\sigma'(z) = a(1 - a)$, whose maximum value is `0.25` (at $a = 0.5$). Stack enough sigmoid layers and gradients shrink exponentially:

```text
sigmoid(z):     Output range (0, 1)
sigmoid'(z):    Max value 0.25 (at z = 0)

After 5 layers:   gradient * 0.25^5  = 0.00098x original
After 10 layers:  gradient * 0.25^10 = 0.000001x original
```

Early layers barely learn because they receive near-zero gradients. The fix — ReLU and modern activations — is [Lesson 04](../../04-activation-functions/docs/en.md). Backprop itself works; the problem is the saturating activation it multiplies through.

### Deriving Gradients for a 2-Layer Network

Concrete math for a network with input $x$, hidden layer with sigmoid, output layer with sigmoid, and MSE loss.

Forward pass:

```math
\begin{aligned}
z_1 &= W_1 x + b_1 \\
a_1 &= \text{sigmoid}(z_1) \\
z_2 &= W_2 a_1 + b_2 \\
a_2 &= \text{sigmoid}(z_2) \\
L &= (a_2 - y)^2
\end{aligned}
```

Backward pass in matrix form (note the transposes matching the `(out, in)` weight shapes from [Lesson 02](../../02-multi-layer-networks/docs/en.md)):

```math
\begin{aligned}
\frac{\partial L}{\partial a_2} &= 2(a_2 - y) \\
\frac{\partial L}{\partial z_2} &= \frac{\partial L}{\partial a_2} \odot a_2 (1 - a_2) \\[6pt]
\frac{\partial L}{\partial W_2} &= \frac{\partial L}{\partial z_2} \, a_1^\top, \qquad
\frac{\partial L}{\partial b_2} = \frac{\partial L}{\partial z_2} \\[6pt]
\frac{\partial L}{\partial a_1} &= W_2^\top \frac{\partial L}{\partial z_2} \\
\frac{\partial L}{\partial z_1} &= \frac{\partial L}{\partial a_1} \odot a_1 (1 - a_1) \\[6pt]
\frac{\partial L}{\partial W_1} &= \frac{\partial L}{\partial z_1} \, x^\top, \qquad
\frac{\partial L}{\partial b_1} = \frac{\partial L}{\partial z_1}
\end{aligned}
```

Trace a single neuron with $x = 2.0, w = 0.5, b = 0.0, y = 1.0$:
- **Forward:** $z = 0.5(2.0) + 0 = 1.0 \implies a = \sigma(1.0) = 0.731 \implies L = (0.731 - 1.0)^2 = 0.072$.
- **Backward:** $\frac{\partial L}{\partial a} = 2(0.731 - 1.0) = -0.538$, $\sigma'(1.0) = 0.731(0.269) = 0.197 \implies \frac{\partial L}{\partial z} = -0.106$.
- **Parameter gradients:** $\frac{\partial L}{\partial w} = -0.106 \cdot 2.0 = -0.212$, $\frac{\partial L}{\partial b} = -0.106$. Negative gradients tell SGD to *increase* $w$ and $b$, pushing $a$ closer to `1.0`.

```figure
backprop-vanishing
```

## Build It

The complete runnable autograd engine and demos live in `code/main.py`, with ports in `code/main.ts` (`npx tsx code/main.ts`), `code/main.jl`, and `code/main.rs`. Since you built `+`, `*`, and topological-sort `backward()` on `Value` in [Phase 1 Lesson 5](../../../01-math-foundations/05-chain-rule-and-autodiff/docs/en.md), we focus on the sigmoid node, network wrapper, and training loops.

### Step 1: Sigmoid Node and Topological Backward Pass

Each `Value` stores `data`, `grad`, `_children`, and `_backward`. Using `+=` accumulates gradients when a value feeds multiple branches:

```python
import math

class Value:
    # __add__ and __mul__ follow Phase 1 Lesson 5 (see code/main.py)
    def sigmoid(self):
        s = 1.0 / (1.0 + math.exp(-max(-500, min(500, self.data))))
        out = Value(s, (self,), "sigmoid")
        def _backward():
            self.grad += (s * (1 - s)) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        # Topological sort ensures each node's gradient is fully accumulated
        # from all downstream paths before propagating to its children.
        topo, visited = [], set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()
```

### Step 2: `Neuron`, `Layer`, and `Network`

`Network([2, 4, 1])` composes `Layer` objects whose `Neuron` weights are `Value` nodes (see `code/main.py` for the full classes; [Lesson 08](../../08-weight-initialization/docs/en.md) covers optimal Xavier/He initialization scales). Calling `net.zero_grad()` resets every parameter's `.grad` to `0.0` before each `loss.backward()` so gradients do not accumulate across steps.

### Step 3: Train on XOR and Circle Classification

In [Lesson 02](../../02-multi-layer-networks/docs/en.md), the 2-8-1 circle network ran with random weights and scored `17.5%`. With backpropagation and online SGD (updating after each shuffled sample to break symmetry faster), both XOR and the curved circle boundary converge cleanly:

```python
for epoch in range(2000):
    random.shuffle(circle_data)
    for inputs, target in circle_data:
        pred = circle_net([Value(i) for i in inputs])
        loss = (pred + Value(-target)) * (pred + Value(-target))
        circle_net.zero_grad()
        loss.backward()
        for p in circle_net.parameters():
            p.data -= learning_rate * p.grad
```

### Expected Output

Run `python3 code/main.py` to watch both tasks converge:

```text
XOR (Network [2, 4, 1], lr=1.0)
  Epoch    0 | Loss: 1.067385
  Epoch  400 | Loss: 0.015281
  Epoch  900 | Loss: 0.003385
  [0,0]->0.025 | [0,1]->0.968 | [1,0]->0.980 | [1,1]->0.029

Circle Classification (Network [2, 8, 1], 80 points, online SGD lr=0.5)
  Epoch    0 | Loss: 17.1256 | Accuracy:  70.0%
  Epoch  200 | Loss:  0.3585 | Accuracy: 100.0%
  Epoch 1200 | Loss:  0.0236 | Accuracy: 100.0%
```

No hand-tuning. The network discovers the circular decision boundary on its own. That is the power of backpropagation: you define the architecture, the loss function, and the data, and the chain rule computes every weight update.

## Use It

PyTorch does everything above in a few lines. The core idea is identical -- autograd builds a computational graph during the forward pass and traces it backward to compute gradients.

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(2, 4),
    nn.Sigmoid(),
    nn.Linear(4, 1),
    nn.Sigmoid(),
)
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
criterion = nn.MSELoss()

X = torch.tensor([[0,0],[0,1],[1,0],[1,1]], dtype=torch.float32)
y = torch.tensor([[0],[1],[1],[0]], dtype=torch.float32)

for epoch in range(1000):
    pred = model(X)
    loss = criterion(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("PyTorch XOR Results:")
with torch.no_grad():
    for i in range(4):
        pred = model(X[i])
        print(f"  {X[i].tolist()} -> {pred.item():.4f} (expected {y[i].item()})")
```

`loss.backward()` is your `total_loss.backward()` (from the XOR loop in `code/main.py`). `optimizer.step()` is your manual `p.data -= lr * p.grad`. `optimizer.zero_grad()` is your `net.zero_grad()`. Same algorithm, industrial-strength implementation. PyTorch handles GPU acceleration, mixed precision, gradient checkpointing, and hundreds of layer types. But the backward pass is the same chain rule applied to the same computational graph.

Training runs the forward pass, then the backward pass, then updates weights. Inference runs only the forward pass. No gradients, no updates. This distinction matters because inference is what happens in production. When you call an API like Claude or GPT, you're running inference -- your prompt flows forward through the network, and tokens come out the other end. No weights change. Understanding backprop matters because it shaped every weight in that network.

## Ship It

This lesson produces:
- `outputs/prompt-gradient-debugger.md` - a reusable prompt for diagnosing gradient problems (vanishing, exploding, NaN) in any neural network
- `code/main.py` (and ports `code/main.ts`, `code/main.jl`, `code/main.rs`) - scalar autograd engine, XOR, and circle classification from scratch

## Exercises

1. Add a `__sub__` method to the Value class $(a - b = a + (-1 \cdot b))$. Then implement a `__neg__` method. Verify that the gradients are correct by comparing with manual calculation for a simple expression like $(a - b)^2$.

2. Add a `relu` method to Value (output $\max(0, x)$, derivative is 1 if $x \gt 0$, else 0). Replace sigmoid with relu in the hidden layers and train on XOR again. Compare convergence speed. You should see faster training -- this previews [Lesson 04](../../04-activation-functions/docs/en.md).

3. Implement a `__pow__` method on Value for integer powers. Use it to replace `mse_loss` (in `code/main.py`) with a proper `(predicted - target) ** 2` expression. Verify gradients match the original implementation.

4. Add gradient clipping to the training loop: after calling `backward()`, clip all gradients to [-1, 1]. Train a deeper network (4+ layers with sigmoid) and compare loss curves with and without clipping. This is your first defense against exploding gradients.

5. Build a visualization: after training on XOR, print the gradient of every parameter in the network. Identify which layer has the smallest gradients. This demonstrates the vanishing gradient problem you read about in the Concept section.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Backpropagation | "The network learns" | An algorithm that computes $\partial L/\partial w$ for every weight by applying the chain rule backward through the computational graph |
| Computational graph | "The network structure" | A directed acyclic graph where nodes are operations and edges carry values (forward) and gradients (backward) |
| Chain rule | "Multiply the derivatives" | If $y = f(g(x))$, then $\frac{dy}{dx} = f'(g(x)) \cdot g'(x)$ -- the mathematical foundation of backpropagation |
| Gradient | "The direction of steepest ascent" | The partial derivative of the loss with respect to a parameter -- tells you how to change that parameter to reduce the loss |
| Vanishing gradient | "Deep networks don't learn" | Gradients shrink exponentially as they propagate through layers with saturating activations like sigmoid |
| Forward pass | "Running the network" | Computing the output from inputs by sequentially applying each layer's operations and storing intermediate values |
| Backward pass | "Computing gradients" | Traversing the computational graph in reverse, accumulating gradients at each node using the chain rule |
| Learning rate | "How fast it learns" | A scalar that controls the step size when updating weights: $w_{\text{new}} = w_{\text{old}} - \text{lr} \cdot \text{gradient}$ |
| Topological sort | "The right order" | An ordering of graph nodes where each node appears after all nodes it depends on -- ensures gradients are fully accumulated before propagation |
| Autograd | "Automatic differentiation" | A system that builds computational graphs during forward computation and automatically computes gradients -- what PyTorch's engine does |

## Further Reading

- Rumelhart, Hinton & Williams, "Learning representations by back-propagating errors" (1986) -- the paper that made backpropagation mainstream and unlocked multi-layer network training
- 3Blue1Brown, "Neural Networks" series (https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) -- the best visual explanation of backpropagation and gradient flow through networks
