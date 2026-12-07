---
tags:
  - llm
  - tutorial
  - feed-forward-network
  - transformer
  - foundations
---

# LLM Fundamentals: Feed-Forward Networks (Stage 9)

> **Series:** LLM Serials  
> **Previous:** [05_residual_connections_and_layernorm](../05_residual_connections_and_layernorm/README.md)  
> **Goal:** Understand how an FFN transforms token features and extend our existing "I love China" program into a simplified Post-LayerNorm Transformer block.

## 1. What is the FFN?

A **feed-forward network (FFN)** transforms the features of each token independently.

In "I love China":

1. Attention lets "love" gather information from "I" and "China."
2. The FFN transforms the resulting context-aware vector into features useful for the model's task.

**Attention mixes information between tokens. The FFN processes information within each token.**

All tokens use the same FFN weights, but their calculations are separate. This is why it is also called a position-wise feed-forward network. Different Transformer blocks normally have their own FFN parameters.

Attention already includes nonlinear operations such as softmax. The FFN is not the Transformer's only source of nonlinearity; it adds a dedicated nonlinear feature-processing stage.

## 2. How does it work?

A common FFN contains two linear layers with an activation between them:

$$
\operatorname{FFN}(x) = \operatorname{GELU}(xW_1+b_1)W_2+b_2
$$

Our example uses:

```text
4 input features
    -> linear expansion to 16 features
    -> GELU activation
    -> linear projection back to 4 features
```

### First linear layer: expand the features

$$
h = xW_1+b_1
$$

Each of the 16 hidden neurons calculates a learned combination of the four input features. The numbers are not simply copied.

For an illustrative input `[1, 2, 3, 4]`, different neurons could calculate:

```text
Neuron 1: 1 + 2 = 3
Neuron 2: 1 - 2 = -1
Neuron 3: 3 + 4 = 7
...
Neuron 16: another learned combination
```

These are examples of possible combinations, not the particular outputs of the runnable program below. In general, a hidden neuron can use all four input features:

$$
h_j = \sum_{i=1}^{4} x_i(W_1)_{ij} + (b_1)_j
$$

The larger hidden dimension gives the network more capacity to represent different nonlinear feature combinations. It does not create information from nowhere.

### Activation: introduce nonlinearity

$$
a = \operatorname{GELU}(h)
$$

The activation lets the FFN learn nonlinear feature relationships. Without it, the two linear layers would be equivalent to one affine transformation:

$$
(xW_1+b_1)W_2+b_2 = x(W_1W_2)+(b_1W_2+b_2)
$$

GELU is a common choice; the original Transformer used ReLU. Other models use gated FFN designs, which are outside this example's scope.

### Second linear layer: return to the model dimension

$$
o = aW_2+b_2
$$

The 16 hidden features are combined into four output features. Returning to the original dimension makes residual addition possible.

For our row-vector multiplication convention, `x @ w`:

| Parameter | Shape | Purpose |
| :--- | :--- | :--- |
| $W_1$ | `(4, 16)` | Map input features to hidden features |
| $b_1$ | `(16,)` | One bias per hidden feature |
| $W_2$ | `(16, 4)` | Map hidden features back to model features |
| $b_2$ | `(4,)` | One bias per output feature |

PyTorch's `nn.Linear(in_features, out_features)` stores its weight as `(out_features, in_features)` and uses its transpose during the calculation. Our manually defined matrices use `(in_features, out_features)` because we multiply them directly with `@`.

## 3. Where does it fit in our program?

We keep the pipeline we already built rather than starting with a disconnected input:

```text
"I love China"
    -> token IDs
    -> token embeddings + positional embeddings
    -> multi-head attention
    -> residual addition + first LayerNorm
    -> FFN: 4 -> 16 -> activation -> 4
    -> residual addition + second LayerNorm
```

This is **Post-LayerNorm**. Mathematically:

$$
Z = \operatorname{LayerNorm}_1\bigl(X+\operatorname{Attention}(X)\bigr)
$$

$$
Y = \operatorname{LayerNorm}_2\bigl(Z+\operatorname{FFN}(Z)\bigr)
$$

The FFN receives `residual_layernorm_output`, not a new random input. Its residual connection adds **that same FFN input** back to `ffn_output`.

The shapes are:

```text
FFN input:  (1, 3, 4)
Hidden:     (1, 3, 16)
FFN output: (1, 3, 4)
Final:      (1, 3, 4)
```

The sentence still has three token positions. Only the feature dimension changes temporarily. The output remains a tensor of token representations, not decoded words or a probability distribution.

## 4. Complete cumulative PyTorch example

This retains our tokenization, embeddings, multi-head attention, and manual LayerNorm, then adds the FFN and its residual/normalization stage.

Run it in an environment with PyTorch installed. It requires no downloaded tokenizer or model and no local Python imports from earlier files.

This is a simplified, unmasked Post-LN Transformer block using GELU. All parameters are randomly initialized and untrained. It does not include dropout, attention biases, an output prediction head, or a training loop. The tokenizer recognizes only the three vocabulary words. A causal language model would additionally mask future positions.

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


def feed_forward(x, w_1, b_1, w_2, b_2):
    """Transform each token independently: linear, GELU, linear."""
    # Expand each token from d_model to d_ff features.
    hidden = x @ w_1 + b_1          # (batch, tokens, d_ff)

    # Apply the nonlinear activation to each hidden feature.
    hidden = F.gelu(hidden)         # (batch, tokens, d_ff)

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
```

Expected output:

```text
tokens: ['I', 'love', 'China']
input shape: (1, 3, 4)
attention output shape: (1, 3, 4)
first Add & Norm shape: (1, 3, 4)
FFN hidden shape: (1, 3, 16)
FFN output shape: (1, 3, 4)
final output shape: (1, 3, 4)
```

The shape printout follows the real computation. The hidden-shape print recalculates the first linear projection just to show its size; it does not replace or change the FFN result.

The FFN biases broadcast across batch and token positions. A `(16,)` bias adds one number to each of the 16 hidden features at every position.

For a trainable application, keep all parameters and embedding tables persistent and register them on an `nn.Module`, or explicitly provide them to an optimizer. This teaching script demonstrates the forward calculation without introducing that additional model structure.

## 5. Key takeaways

1. The FFN learns transformations of each token's features.
2. Expansion provides capacity; activation provides nonlinearity.
3. Tokens share FFN weights, but the FFN does not directly mix token positions.
4. The output returns to `d_model` for residual addition.
5. `d_ff = 4 * d_model` is a common choice, not a requirement.
6. The FFN's input is the contextual representation from the existing pipeline.
7. Each residual connection adds the input to its own sublayer.
8. The output is a feature vector, not a word or probability distribution.

**Memory aid: attention gathers context; the FFN transforms the gathered information.**
