# Activation Functions

> Without nonlinearity, your 100-layer network is a fancy matrix multiply. Activations are the gates that let neural networks think in curves.

**Type:** Build
**Languages:** Python, TypeScript, Julia
**Prerequisites:** [Lesson 03.03](../../03-backpropagation/docs/en.md) (Backpropagation)
**Time:** ~75 minutes

## Learning Objectives

- Implement sigmoid, tanh, ReLU, Leaky ReLU, GELU, Swish, and softmax with their derivatives from scratch
- Diagnose the vanishing gradient problem by measuring activation magnitudes through 10+ layers with different activations
- Detect dead neurons in a ReLU network and explain why GELU avoids this failure mode
- Select the correct activation function for a given architecture (transformer, CNN, RNN, output layer)

## The Problem

Stack two linear transformations: $y = W_2(W_1 x + b_1) + b_2$. Expand it: $y = W_2 W_1 x + W_2 b_1 + b_2$. That's just $y = Ax + c$ -- a single linear transformation. No matter how many linear layers you stack, the result collapses to one matrix multiply. Your 100-layer network has the same representational power as a single layer.

This is not a theoretical curiosity. It means a deep linear network literally cannot learn XOR, cannot classify a spiral dataset, cannot recognize a face. Without activation functions, depth is an illusion.

Activation functions break the linearity. They warp the output of each layer through a nonlinear function, giving the network the ability to bend decision boundaries, approximate arbitrary functions, and actually learn. But pick the wrong activation and your gradients vanish to zero (sigmoid in deep networks), explode to infinity (unbounded activations without careful initialization), or your neurons die permanently (ReLU with large negative biases). The choice of activation function directly determines whether your network learns at all.

## The Concept

### Why Nonlinearity Is Necessary

Matrix multiplication is composable. Multiplying a vector by matrix $A$ then matrix $B$ is identical to multiplying by $AB$. This means stacking ten linear layers is mathematically equivalent to one linear layer with one big matrix. All those parameters, all that depth -- wasted. You need something to break the chain. That's what activation functions do.

Here is the proof. A linear layer computes $f(x) = Wx + b$. Stack two:

```math
\begin{aligned}
\text{Layer 1:} \quad h &= W_1 x + b_1 \\
\text{Layer 2:} \quad y &= W_2 h + b_2
\end{aligned}
```

Substitute:

```math
\begin{aligned}
y &= W_2 (W_1 x + b_1) + b_2 \\
y &= (W_2 W_1) x + (W_2 b_1 + b_2) \\
y &= A x + c
\end{aligned}
```

One layer. Insert a nonlinear activation $g()$ between layers:

```math
\begin{aligned}
h &= g(W_1 x + b_1) \\
y &= W_2 h + b_2
\end{aligned}
```

Now the substitution breaks. $W_2 g(W_1 x + b_1) + b_2$ cannot be reduced to a single linear transformation. The network can represent nonlinear functions. Each additional layer with an activation adds representational capacity.

### Sigmoid

As you saw in [Lesson 03](../../03-backpropagation/docs/en.md), $\sigma(x) = 1 / (1 + e^{-x})$ maps values to $(0, 1)$ with derivative $\sigma'(x) = \sigma(x)(1 - \sigma(x)) \le 0.25$. Multiplying by at most `0.25` across 10 layers shrinks gradients below $0.25^{10} \approx 10^{-6}$, freezing early layers. Sigmoid outputs are also strictly positive, which forces weight gradients in a layer to share the same sign and zig-zag during SGD. Keep sigmoid for binary output probabilities, not deep hidden layers.

### Tanh

The centered version of sigmoid.

```math
\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
```

Output range: (-1, 1). Zero-centered, which eliminates the zig-zag problem.

The derivative:

```math
\tanh'(x) = 1 - \tanh(x)^2
```

Maximum derivative is 1.0 at $x = 0$ -- four times better than sigmoid. But the vanishing gradient problem still exists. For large positive or negative inputs, the derivative approaches zero. Ten layers still crush the gradient, just less aggressively.

### ReLU: The Breakthrough

Rectified Linear Unit. Popularized for deep learning by Nair and Hinton in 2010 (the function itself dates to Fukushima's 1969 work), it changed everything.

```math
\text{relu}(x) = \max(0, x)
```

Output range: $[0, \infty)$. The derivative is trivially simple:

```math
\text{relu}'(x) = \begin{cases} 1 & \text{if } x > 0 \\ 0 & \text{if } x \le 0 \end{cases}
```

No vanishing gradient for positive inputs. The gradient is exactly 1, passed straight through. This is why deep networks became trainable -- ReLU preserves gradient magnitude across layers.

But there is a failure mode: the dead neuron problem. If a neuron's weighted input is always negative (due to a large negative bias or unfortunate weight initialization), its output is always zero, its gradient is always zero, and it never updates. It is permanently dead. In practice, 10-40% of neurons in a ReLU network can die during training.

### Leaky ReLU

The simplest fix for dead neurons.

```math
\text{leaky\_relu}(x) = \begin{cases} x & \text{if } x > 0 \\ \alpha x & \text{if } x \le 0 \end{cases}
```

Where $\alpha$ is a small constant, typically 0.01. The negative side has a small slope instead of zero, so dead neurons still get a gradient signal and can recover.

### GELU: The Modern Default

Gaussian Error Linear Unit. Introduced by Hendrycks and Gimpel in 2016. Default activation in BERT, GPT, and most modern transformers.

```math
\text{gelu}(x) = x \cdot \Phi(x)
```

Where $\Phi(x)$ is the cumulative distribution function of the standard normal distribution. The approximation used in practice:

```math
\text{gelu}(x) \approx 0.5 \cdot x \cdot \left(1 + \tanh\left(\sqrt{2/\pi} \cdot (x + 0.044715 \cdot x^3)\right)\right)
```

GELU is smooth everywhere, allows small negative values (unlike ReLU which hard-clips to zero), and has a probabilistic interpretation: it weights each input by how likely it is to be positive under a Gaussian distribution. This smooth gating outperforms ReLU in transformer architectures because it provides better gradient flow and avoids the dead neuron problem entirely.

### Swish / SiLU

Discovered by Ramachandran et al. (2017) through automated search:

```math
\text{swish}(x) = x \cdot \text{sigmoid}(x)
```

Like GELU, it is smooth, non-monotonic, and allows small negative values, using sigmoid for gating instead of the Gaussian CDF. Performance is nearly identical to GELU; Swish is common in vision models (EfficientNet) while GELU dominates in transformers.

### Softmax: The Output Activation

Softmax converts raw logits into a probability distribution summing to 1 (covered with the max-shift numerical stability trick in Phase 1 Lessons [6](../../../01-math-foundations/06-probability-and-distributions/docs/en.md) & [13](../../../01-math-foundations/13-numerical-stability/docs/en.md) and [Phase 2 Lesson 3](../../../02-ml-fundamentals/03-logistic-regression/docs/en.md)). Scaling logits by a **temperature** $T$ (`softmax(x / T)`) controls sharpness: $T < 1$ concentrates mass on the top logit, while $T > 1$ flattens the distribution.

### Summary Comparison

| Activation | Range | Max Derivative | Main Failure Mode | Default Use |
|---|---|---|---|---|
| **Sigmoid** | `(0, 1)` | `0.25` | Severe vanishing gradients | Binary output layer |
| **Tanh** | `(-1, 1)` | `1.0` | Saturates at extremes | RNN/LSTM gates |
| **ReLU** | `[0, ∞)` | `1.0` | Dead neurons (`x <= 0`) | CNNs & MLPs |
| **Leaky ReLU** | `(-∞, ∞)` | `1.0` | Extra slope hyperparameter `α` | ReLU drop-in if neurons die |
| **GELU / Swish** | `~(-0.17, ∞)` | `~1.1` | Slightly more compute | Transformers / modern vision |

### Which Activation When

```mermaid
flowchart TD
    Start["What are you building?"] --> Hidden{"Hidden layers<br/>or output?"}

    Hidden -->|"Hidden layers"| Arch{"Architecture?"}
    Hidden -->|"Output layer"| Task{"Task type?"}

    Arch -->|"Transformer / NLP"| GELU["Use GELU"]
    Arch -->|"CNN / Vision"| ReLU["Use ReLU or Swish"]
    Arch -->|"RNN / LSTM"| Tanh["Use Tanh"]
    Arch -->|"Simple MLP"| ReLU2["Use ReLU"]

    Task -->|"Binary classification"| Sigmoid["Use Sigmoid"]
    Task -->|"Multi-class classification"| Softmax["Use Softmax"]
    Task -->|"Regression"| Linear["Use Linear (no activation)"]
```

```figure
softmax-temperature
```

## Build It

The complete runnable benchmark lives in `code/main.py`, with ports in `code/main.ts` (`npx tsx code/main.ts`) and `code/main.jl`.

### Step 1: Implement All Activation Functions with Derivatives

Each function takes a single float and returns a float. Each derivative function takes the same input and returns the gradient.

```python
import math

def sigmoid(x):
    x = max(-500, min(500, x))
    return 1.0 / (1.0 + math.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

def tanh_act(x):
    return math.tanh(x)

def tanh_derivative(x):
    t = math.tanh(x)
    return 1 - t * t

def relu(x):
    return max(0.0, x)

def relu_derivative(x):
    return 1.0 if x > 0 else 0.0

def leaky_relu(x, alpha=0.01):
    return x if x > 0 else alpha * x

def leaky_relu_derivative(x, alpha=0.01):
    return 1.0 if x > 0 else alpha

def gelu(x):
    return 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))

def gelu_derivative(x):
    phi = 0.5 * (1 + math.erf(x / math.sqrt(2)))
    pdf = math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    return phi + x * pdf

def swish(x):
    return x * sigmoid(x)

def swish_derivative(x):
    s = sigmoid(x)
    return s + x * s * (1 - s)

def softmax(xs):
    max_x = max(xs)
    exps = [math.exp(x - max_x) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]
```

### Step 2: Vanishing Gradient Experiment (Backward Multiplier)

Multiply local backward derivatives `abs(deriv_fn(z))` across 10 layers (averaged over 200 random passes) to measure how much gradient survives back to Layer 1:

```python
import random

def vanishing_gradient_experiment(deriv_fn, name, n_layers=10, n_trials=200):
    random.seed(42)
    grad_by_layer = [0.0] * n_layers
    for _ in range(n_trials):
        grad = 1.0
        for layer in range(n_layers):
            grad *= abs(deriv_fn(random.gauss(0.5, 1.0)))
            grad_by_layer[layer] += grad
    return [g / n_trials for g in grad_by_layer]
```

### Step 3: Dead Neuron Detector

With negative bias shifts (`gauss(-2.5, 2.0)` simulating a large learning-rate update), `dead_neuron_detector()` in `code/main.py` counts how many of 20 ReLU neurons never fire across 1,000 samples.

### Step 4: Training Comparison — Sigmoid vs ReLU vs GELU

`ActivationNetwork` in `code/main.py` trains the exact same 2-8-1 circle classifier for 200 epochs, swapping only `(act_fn, act_d_fn)` in the hidden layer:

```python
# Inside ActivationNetwork.backward (see code/main.py for the full class):
d_out = (self.out - target) * self.out * (1 - self.out)
for i in range(self.hidden_size):
    d_h = d_out * self.w2[i] * self.act_d(self.z1[i])
    self.w2[i] -= self.lr * d_out * self.h[i]
    for j in range(2):
        self.w1[i][j] -= self.lr * d_h * self.x[j]
    self.b1[i] -= self.lr * d_h
```

### Expected Output

Run `python3 code/main.py` to verify all three experiments:

```text
STEP 3: Backward Gradient Surviving to Depth 10 (mean over 200 trials)
  Sigmoid: 0.000000  (vanished by depth 8)
  Tanh:    0.003951
  ReLU:    0.025000
  GELU:    0.037274

STEP 4: Dead Neuron Report (20 ReLU neurons, 1000 samples)
  Dead (0 fires): 2 (10.0%) | Barely alive (<5%): 2 | Healthy: 16

STEP 5: Circle Dataset (200 epochs, lr=0.1)
  Sigmoid: loss 0.2222 -> 0.0319 (97.5% acc)
  ReLU:    loss 0.2232 -> 0.0102 (99.5% acc)
  GELU:    loss 0.2225 -> 0.0056 (99.5% acc)
```

GELU reaches `0.0056` loss (nearly 6x lower than Sigmoid and ~2x lower than ReLU) while preserving the strongest backward gradient through depth 10.

## Use It

PyTorch provides all of these as both functional and module forms:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

x = torch.randn(4, 10)

relu_out = F.relu(x)
gelu_out = F.gelu(x)
sigmoid_out = torch.sigmoid(x)
swish_out = F.silu(x)

logits = torch.randn(4, 5)
probs = F.softmax(logits, dim=1)

model = nn.Sequential(
    nn.Linear(10, 64),
    nn.GELU(),
    nn.Linear(64, 32),
    nn.GELU(),
    nn.Linear(32, 5),
)
```

Hidden layers in a transformer: GELU. Hidden layers in a CNN: ReLU. Output layer for classification: softmax. Output layer for regression: none (linear). Output layer for probabilities: sigmoid. That's it. Start with these defaults. Change them only when you have evidence.

RNNs and LSTMs use tanh for hidden state and sigmoid for gates, but if you're building from scratch today, you're probably not using RNNs. If neurons are dying in your ReLU network, switch to GELU. Don't reach for Leaky ReLU unless you have a specific reason -- GELU solves the dead neuron problem and gives better gradient flow.

## Ship It

This lesson produces:
- `outputs/prompt-activation-selector.md` - a reusable prompt that helps you pick the right activation function for any architecture
- `code/main.py` (and ports `code/main.ts`, `code/main.jl`) - activation functions, vanishing-gradient & dead-neuron diagnostics, and circle comparison

## Exercises

1. Implement Parametric ReLU (PReLU) where the negative slope $\alpha$ is a learnable parameter. Train it on the circle dataset and compare to fixed Leaky ReLU.

2. Run the vanishing gradient experiment with 50 layers instead of 10. Plot the magnitude at each layer for sigmoid, tanh, ReLU, and GELU. At which layer does each activation's signal effectively reach zero?

3. Implement the ELU (Exponential Linear Unit): $\text{elu}(x) = x$ if $x \gt 0$, $\alpha (e^x - 1)$ if $x \le 0$. Compare its dead neuron rate to ReLU on the same network.

4. Build a "gradient health monitor" that runs during training: at each epoch, compute the average gradient magnitude at each layer. Print a warning when any layer's gradient drops below 0.001 or exceeds 100.

5. Modify the training comparison to use the XOR dataset from [Lesson 01](../../01-the-perceptron/docs/en.md) instead of circles. Which activation converges fastest on XOR? Why does this differ from the circle results?

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Activation function | "The nonlinear part" | A function applied to each neuron's output that breaks linearity, enabling the network to learn nonlinear mappings |
| Vanishing gradient | "Gradients disappear in deep networks" | Gradients shrink exponentially through layers when the activation's derivative is less than 1, making early layers untrainable |
| Exploding gradient | "Gradients blow up" | Gradients grow exponentially through layers when the effective multiplier exceeds 1, causing unstable training |
| Dead neuron | "A neuron that stopped learning" | A ReLU neuron whose input is permanently negative, producing zero output and zero gradient |
| Sigmoid | "Squishes values to 0-1" | The logistic function $1/(1+e^{-x})$, historically important but causes vanishing gradients in deep networks |
| ReLU | "Clips negatives to zero" | $\max(0, x)$ -- the activation that made deep learning practical by preserving gradient magnitude |
| GELU | "The transformer activation" | Gaussian Error Linear Unit, a smooth activation that weights inputs by their probability of being positive |
| Swish/SiLU | "Self-gated ReLU" | $x \cdot \text{sigmoid}(x)$, discovered through automated search, used in EfficientNet |
| Softmax | "Turns scores into probabilities" | Normalizes a vector of logits into a probability distribution where all values are in (0,1) and sum to 1 |
| Leaky ReLU | "ReLU that doesn't die" | $\max(\alpha x, x)$ where $\alpha$ is small (0.01), preventing dead neurons by allowing small negative gradients |
| Saturation | "The flat part of sigmoid" | Regions where an activation's derivative approaches zero, blocking gradient flow |
| Logit | "The raw score before softmax" | The unnormalized output of the final layer before applying softmax or sigmoid |

## Further Reading

- Nair & Hinton, "Rectified Linear Units Improve Restricted Boltzmann Machines" (2010) -- the paper that introduced ReLU and enabled training of deep networks
- Hendrycks & Gimpel, "Gaussian Error Linear Units (GELUs)" (2016) -- introduced the activation function that became the default for transformers
- Ramachandran et al., "Searching for Activation Functions" (2017) -- used automated search to discover Swish, showing that activation design can be automated
- Glorot & Bengio, "Understanding the difficulty of training deep feedforward neural networks" (2010) -- the paper that diagnosed vanishing/exploding gradients and proposed Xavier initialization
- Goodfellow, Bengio, Courville, "Deep Learning" Chapter 6.3 (https://www.deeplearningbook.org/) -- rigorous treatment of hidden units and activation functions
