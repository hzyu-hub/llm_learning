---
tags:
  - llm
  - tutorial
  - activation-functions
  - relu
  - gelu
---

# ReLU and GELU: A Beginner-Friendly Tutorial

> **Series:** LLM Serials  
> **Previous:** [06_feed_forward_network](../06_feed_forward_network/README.md)  
> **Goal:** Understand the two activations and compare them inside our existing "I love China" Transformer example.

## 1. Why do we need an activation?

Our feed-forward network expands each token's four features into sixteen hidden features, applies an activation, and projects back to four:

```text
Context-aware token vector
    -> linear expansion: 4 features to 16
    -> ReLU or GELU: still 16 features
    -> linear projection: 16 features to 4
    -> residual addition and LayerNorm
```

An activation transforms each hidden feature value independently. It does not change tensor shape or directly mix different tokens.

Without an activation, two linear layers collapse into one affine transformation:

$$
(xW_1+b_1)W_2+b_2 = x(W_1W_2)+(b_1W_2+b_2).
$$

The nonlinear activation allows the FFN to learn more complex feature relationships. Attention already contains nonlinear operations; this is an additional nonlinear stage, not the Transformer's only one.

## 2. ReLU: a hard cutoff

ReLU stands for **Rectified Linear Unit**:

$$
\operatorname{ReLU}(x)=\max(0,x).
$$

1. A negative value becomes zero.
2. A positive value passes through unchanged.
3. Zero stays zero.

For example:

```text
Before: [-2, -1, 0, 1, 2]
After:  [ 0,  0, 0, 1, 2]
```

In PyTorch, use `F.relu(hidden)`.

ReLU has a sharp corner at zero. Its derivative is zero for negative inputs and one for positive inputs. At zero, the mathematical derivative is undefined; PyTorch uses zero for backpropagation there.

The zero-gradient region can cause a neuron to stop learning if its pre-activation remains negative across the training data. This is the "dying ReLU" problem. A single negative value does not necessarily mean a neuron is permanently inactive.

## 3. GELU: smooth weighting

GELU stands for **Gaussian Error Linear Unit**:

$$
\operatorname{GELU}(x)=x\Phi(x),
$$

where $\Phi(x)$ is the standard normal cumulative distribution function:

$$
\Phi(x)=\frac{1}{2}\left[1+\operatorname{erf}\left(\frac{x}{\sqrt{2}}\right)\right].
$$

For intuition, think of $\Phi(x)$ as a smooth multiplier between zero and one:

1. At $x=-1$, the multiplier is about $0.1587$, so the output is about $-0.1587$.
2. At $x=1$, the multiplier is about $0.8413$, so the output is about $0.8413$.
3. At large positive inputs, the multiplier approaches one, so the output approaches the input.
4. At large negative inputs, the output approaches zero from below.

In PyTorch, use `F.gelu(hidden)`. The default `approximate="none"` uses the definition based on the Gaussian CDF; `approximate="tanh"` selects a common approximation.

GELU is deterministic. The probability interpretation of $\Phi(x)$ does not mean that PyTorch randomly drops features.

The curve is smooth, but not monotonic everywhere: it dips below zero for negative inputs. Its negative-input gradients are not identically zero, although they can still be small or zero at particular points. GELU does not guarantee that vanishing gradients disappear.

## 4. Compare the same inputs

| Input | ReLU output | GELU output, approximately |
| ---: | ---: | ---: |
| -2 | 0.0000 | -0.0455 |
| -1 | 0.0000 | -0.1587 |
| 0 | 0.0000 | 0.0000 |
| 1 | 1.0000 | 0.8413 |
| 2 | 2.0000 | 1.9545 |

ReLU discards negative values completely. GELU can retain small negative values and also reduces positive values near zero. Outputs are feature values, not probabilities.

ReLU is simple and generally inexpensive to calculate. GELU is smooth and commonly used in Transformer FFNs. The original Transformer used ReLU; many later models use GELU, while others use gated activations. There is no rule that GELU always performs better.

For "love" in "I love China," attention has already gathered context. ReLU or GELU then transforms its sixteen hidden FFN features. Neither activation knows what "love" means by itself; useful behavior comes from the trained network.

## 5. Complete cumulative example

The previous program remains intact: tokenization, embeddings, attention, manual LayerNorm, and both residual connections. The only FFN change is an `activation` argument whose default remains GELU. The original call still works unchanged.

The new comparison reuses the same contextual input, FFN weights, biases, and normalization parameters, changing only the activation. This isolates the effect of ReLU versus GELU.

Run the code in an environment with PyTorch installed. No downloaded model or local helper module is required. All parameters are untrained. This is a simplified bidirectional Post-LayerNorm block, not a trained language model; masking, dropout, attention biases, and prediction/training stages are omitted.

```python
import math

import torch
from torch import nn
from torch.nn import functional as F


def multi_head_attention(x, w_q, w_k, w_v, w_o, num_heads):
    """Project, split heads, calculate attention, and merge."""
    batch_size, seq_length, d_model = x.shape

    # Calculate the projected feature dimension per head.
    head_dim = d_model // num_heads

    # Project all tokens into queries, keys, and values.
    q = x @ w_q
    k = x @ w_k
    v = x @ w_v

    # Separate head features and put the head axis before tokens.
    q = q.view(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
    k = k.view(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
    v = v.view(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)

    # Compute scaled query-key scores within each head.
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)

    # Normalize across key tokens for every query.
    attn_weights = torch.softmax(scores, dim=-1)

    # Gather information by combining value vectors.
    head_outputs = attn_weights @ v

    # Concatenate head features while preserving token order.
    combined = head_outputs.transpose(1, 2).contiguous().view(
        batch_size, seq_length, d_model
    )

    # Mix the concatenated head features.
    output = combined @ w_o

    return output, attn_weights


def layer_norm(x, gamma, beta, eps=1e-5):
    """Normalize each token's features, then scale and shift."""
    # Calculate each token's feature mean.
    mean = x.mean(dim=-1, keepdim=True)

    # Calculate population variance over the same features.
    variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)

    # Normalize using the square root of the variance.
    normalized = (x - mean) / torch.sqrt(variance + eps)

    # Apply trainable feature-wise scaling and shifting.
    return gamma * normalized + beta


def feed_forward(x, w_1, b_1, w_2, b_2, activation=F.gelu):
    """Transform each token: linear, selected activation, linear."""
    # Expand each token from d_model to d_ff features.
    hidden = x @ w_1 + b_1          # (batch, tokens, d_ff)

    # Apply the nonlinear activation to each hidden feature.
    hidden = activation(hidden)         # (batch, tokens, d_ff)

    # Project back to d_model features for residual addition.
    output = hidden @ w_2 + b_2     # (batch, tokens, d_model)

    return output


torch.manual_seed(0)

d_model, num_heads, d_ff = 4, 2, 16
max_seq_length = 16

# 1. Tokenize the sentence and look up vocabulary IDs.
sentence = "I love China"
tokens = sentence.split()
vocab = {"I": 0, "love": 1, "China": 2}
tokens_ids = torch.tensor([[vocab[token] for token in tokens]])
seq_length = tokens_ids.shape[-1]

# 2. Look up trainable token and positional embeddings.
token_embedding = nn.Embedding(len(vocab), d_model)
position_embedding = nn.Embedding(max_seq_length, d_model)

word_vectors = token_embedding(tokens_ids)
position_ids = torch.arange(seq_length).unsqueeze(0)
position_vectors = position_embedding(position_ids)

# Add token identity and position to construct the input.
x = word_vectors + position_vectors  # (1, 3, 4)

# 3. Initialize trainable attention projection matrices.
w_q = nn.Parameter(torch.randn(d_model, d_model))
w_k = nn.Parameter(torch.randn(d_model, d_model))
w_v = nn.Parameter(torch.randn(d_model, d_model))
w_o = nn.Parameter(torch.randn(d_model, d_model))

# 4. Give the two LayerNorm stages separate trainable parameters.
gamma1 = nn.Parameter(torch.ones(d_model))
beta1 = nn.Parameter(torch.zeros(d_model))
gamma2 = nn.Parameter(torch.ones(d_model))
beta2 = nn.Parameter(torch.zeros(d_model))

# 5. Initialize the FFN: 4 input features, 16 hidden features, 4 outputs.
w_1 = nn.Parameter(torch.randn(d_model, d_ff))  # (4, 16)
b_1 = nn.Parameter(torch.zeros(d_ff))          # (16,)
w_2 = nn.Parameter(torch.randn(d_ff, d_model)) # (16, 4)
b_2 = nn.Parameter(torch.zeros(d_model))       # (4,)

# 6. Apply attention, its residual addition, and the first LayerNorm.
attention_output, attn_weights = multi_head_attention(
    x, w_q, w_k, w_v, w_o, num_heads
)
residual_layernorm_output = layer_norm(
    x + attention_output, gamma1, beta1
)

# 7. Apply the FFN to the existing contextual representation.
ffn_output = feed_forward(
    residual_layernorm_output, w_1, b_1, w_2, b_2
)

# Add the FFN's own input, then apply the second LayerNorm.
output = layer_norm(
    residual_layernorm_output + ffn_output, gamma2, beta2
)

print("tokens:", tokens)
print("input shape:", tuple(x.shape))
print("attention output shape:", tuple(attention_output.shape))
print("first Add & Norm shape:", tuple(residual_layernorm_output.shape))
print("FFN hidden shape:", tuple(
    (residual_layernorm_output @ w_1 + b_1).shape
))
print("FFN output shape:", tuple(ffn_output.shape))
print("final output shape:", tuple(output.shape))


# 8. Compare activations on simple values using the exact GELU definition.
values = torch.tensor([-2., -1., 0., 1., 2.])
relu_values = F.relu(values)
gelu_values = F.gelu(values, approximate="none")
print("\nInput     ReLU      GELU")
for value, relu_value, gelu_value in zip(values, relu_values, gelu_values):
    print(f"{value.item():5.1f}  {relu_value.item():8.4f}  {gelu_value.item():8.4f}")

# 9. Change only the FFN activation; reuse its input and all weights.
ffn_output_relu = feed_forward(
    residual_layernorm_output, w_1, b_1, w_2, b_2, activation=F.relu
)
# Apply the same second residual connection and LayerNorm.
output_relu = layer_norm(
    residual_layernorm_output + ffn_output_relu, gamma2, beta2
)
print("ReLU final shape:", tuple(output_relu.shape))
print("GELU final shape:", tuple(output.shape))

# 10. Check formulas, shapes, and unchanged behavior of the default GELU path.
manual_relu = torch.clamp_min(values, 0)
manual_gelu = 0.5 * values * (1 + torch.erf(values / math.sqrt(2)))
torch.testing.assert_close(relu_values, manual_relu)
torch.testing.assert_close(gelu_values, manual_gelu, atol=1e-6, rtol=1e-5)
assert output.shape == output_relu.shape == (1, 3, 4)
assert attn_weights.shape == (1, 2, 3, 3)
torch.testing.assert_close(attn_weights.sum(dim=-1), torch.ones(1, 2, 3))
print("checks passed")
```

The activation comparison prints:

```text
Input     ReLU      GELU
 -2.0    0.0000   -0.0455
 -1.0    0.0000   -0.1587
  0.0    0.0000    0.0000
  1.0    1.0000    0.8413
  2.0    2.0000    1.9545
ReLU final shape: (1, 3, 4)
GELU final shape: (1, 3, 4)
checks passed
```

Both activation choices preserve the shape. Their output values generally differ, but a forward pass with random weights cannot tell us which activation will perform better after training.

The activation functions themselves have no trainable parameters here. The surrounding embeddings, projection matrices, biases, and LayerNorm scales/shifts are trainable. This script does not perform optimizer updates.

## 6. Remember these points

1. ReLU applies a hard cutoff; GELU applies smooth weighting.
2. Both transform values element-wise and preserve tensor shape.
3. GELU may produce negative outputs; neither activation is a probability distribution.
4. The activation belongs between the FFN's two linear layers.
5. Keep inputs and weights identical when comparing activation behavior.
6. Choose an activation as part of the model architecture and evaluate it through training, not just an isolated plot.

**Memory aid: ReLU cuts; GELU weights smoothly.**

References: [ReLU definition](https://docs.pytorch.org/docs/stable/generated/torch.nn.ReLU.html) and [GELU definition](https://docs.pytorch.org/docs/stable/generated/torch.nn.GELU.html).
