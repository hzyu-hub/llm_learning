---
tags:
  - llm
  - tutorial
  - residual-connection
  - layernorm
  - foundations
---

# LLM Fundamentals: Residual Connections and LayerNorm (Stage 8)

> **Series:** LLM Serials  
> **Previous:** [04_multi_head_attention](../04_multi_head_attention/README.md)  
> **Goal:** Understand residual addition, per-token normalization, and how their order changes between Post-LN and Pre-LN Transformers.

Attention gathers information from other tokens. Residual connections and LayerNorm help that information move through a deep Transformer reliably.

## 1. Residual connection: add an update

A residual connection adds a sublayer's input to its output:

$$
Y = X + F(X)
$$

For attention:

```python
residual = x + attention_output
```

Imagine the token "love" in "I love China":

```text
Existing representation: [1.0, 2.0, 3.0, 4.0]
Attention update:         [0.1, 0.2, 0.3, 0.4]
After residual addition: [1.1, 2.2, 3.3, 4.4]
```

These are illustrative numbers, not trained word representations. Individual features do not necessarily have human-readable meanings.

The addition is **element-wise**, not concatenation. In a standard Transformer residual connection, both tensors have the same shape `(batch, tokens, d_model)`.

Why use it?

1. It provides a direct path for the existing representation.
2. The sublayer can learn an adjustment instead of rebuilding the representation.
3. It provides a direct gradient path, helping deep networks train.

Think: **keep the existing representation and add new information**. This is an intuition, not a guarantee that every part of the original information survives all later transformations.

## 2. LayerNorm: normalize each token's features

LayerNorm calculates statistics across the features of **one token at a time**.

For a token with $d$ features:

$$
\mu = \frac{1}{d}\sum_{j=1}^{d}x_j
$$

$$
\sigma^2 = \frac{1}{d}\sum_{j=1}^{d}(x_j-\mu)^2
$$

Then normalize and apply learned scaling and shifting:

$$
y_j = \gamma_j\frac{x_j-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_j
$$

| Symbol | Meaning |
| :--- | :--- |
| $\mu$ | The token's feature mean |
| $\sigma^2$ | Its feature variance, calculated by dividing by $d$ |
| $\epsilon$ | A small positive constant preventing division by zero |
| $\gamma_j$ | Trainable scale for feature $j$ |
| $\beta_j$ | Trainable shift for feature $j$ |

The mean and variance are calculated separately for each token in each input. Within a LayerNorm module, the learned scale and shift are shared across token positions and batches.

For the residual vector above:

```text
Input:      [1.1, 2.2, 3.3, 4.4]
Mean:       2.75
Variance:   1.5125
Normalized: [-1.3416, -0.4472, 0.4472, 1.3416]
```

This result assumes the initial scale $\gamma_j=1$ and shift $\beta_j=0$. The normalized values have approximately zero mean and unit variance before learned scaling and shifting. The variance is not exactly one because of $\epsilon$. Learned parameters can change the final output's mean and variance.

The same normalization process is applied independently to "I" and "China" using their own feature statistics.

### Which dimensions are normalized?

For shape `(batch, tokens, features)`:

```python
norm = nn.LayerNorm(d_model)
```

normalizes only the last feature dimension. It does not combine tokens or sentences, and it does not produce probabilities.

For an input shaped `(1, 3, 4)`, normalize each token's four features, not all twelve values together. Passing `x.shape[1:]`, which is `(3, 4)`, to functional LayerNorm would normalize across both token and feature dimensions. That is not the usual Transformer normalization.

### How do the parameters differ from the statistics?

The mean and variance are calculated from the current token vector. They are not learned parameters or running averages across batches.

The scale and shift are learned parameters. With `nn.LayerNorm(4)`, each has shape `(4,)`.

A call to `torch.nn.functional.layer_norm(x, (4,))` without explicit `weight` and `bias` performs normalization without trainable scaling and shifting. A persistent `nn.LayerNorm(4)` includes those parameters by default.

## 3. Their order: Post-LN versus Pre-LN

Both arrangements normally have one residual connection around attention and another around the feed-forward network.

### Post-LayerNorm

The original Transformer applies normalization **after residual addition**:

$$
Z = \operatorname{LayerNorm}_1\bigl(X+\operatorname{Attention}(X)\bigr)
$$

$$
Y = \operatorname{LayerNorm}_2\bigl(Z+\operatorname{FFN}(Z)\bigr)
$$

The following is structural pseudocode: `attention` returns its output tensor, not an output-and-weights tuple. Dropout is omitted.

```python
x = norm1(x + attention(x))
x = norm2(x + feed_forward(x))
```

Read the attention sublayer as: attention calculation, residual addition, then normalization.

### Pre-LayerNorm

Many modern Transformers normalize **before each sublayer**:

$$
Z = X+\operatorname{Attention}\bigl(\operatorname{LayerNorm}_1(X)\bigr)
$$

$$
Y = Z+\operatorname{FFN}\bigl(\operatorname{LayerNorm}_2(Z)\bigr)
$$

Again, this is structural pseudocode, with dropout omitted:

```python
x = x + attention(norm1(x))
x = x + feed_forward(norm2(x))
```

In Pre-LN, the residual path carries the unnormalized input to that sublayer. Only the branch going into attention or the feed-forward network is normalized. Pre-LN architectures often also apply a final normalization after the stack of blocks.

Memory aid: **Post-LN normalizes after adding; Pre-LN normalizes before processing.** The choice depends on the architecture.

### What is the difference between norm1 and norm2?

They perform the same operation but have separate learned parameters:

```python
norm1 = nn.LayerNorm(d_model)  # Associated with attention.
norm2 = nn.LayerNorm(d_model)  # Associated with the feed-forward network.
```

Their names mean first and second normalization modules, not dimensions 1 and 2. Both normalize the last `d_model` features. Create these modules once and reuse them; do not recreate them on every forward pass.

## 4. Runnable example using the formula

This demonstrates residual addition followed by manual LayerNorm for one token. The same calculation runs independently for every token. It does not require the earlier attention code, a tokenizer, or downloaded weights.

The vectors are illustrative and untrained. Run this in an environment with PyTorch installed.

```python
import torch
from torch import nn


def layer_norm(x, gamma, beta, eps=1e-5):
    """Normalize the features of each token independently."""
    # Calculate each token's mean across its features.
    mean = x.mean(dim=-1, keepdim=True)

    # Calculate population variance across the same features.
    variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)

    # Center and scale the feature values.
    normalized = (x - mean) / torch.sqrt(variance + eps)

    # Apply trainable scaling and shifting.
    return gamma * normalized + beta


# Illustrative vectors for "love", not pretrained model outputs.
x = torch.tensor([[[1., 2., 3., 4.]]])
attention_output = torch.tensor([[[0.1, 0.2, 0.3, 0.4]]])

# Initialize trainable parameters once, outside the function.
gamma = nn.Parameter(torch.ones(4))
beta = nn.Parameter(torch.zeros(4))

# Add the contextual update to the existing representation.
residual = x + attention_output

# Apply Post-LayerNorm.
output = layer_norm(residual, gamma, beta)

print("output:", output)
print("output shape:", tuple(output.shape))

# Verify against PyTorch's default scaling and shifting.
torch.testing.assert_close(
    output, nn.LayerNorm(4)(residual), atol=1e-6, rtol=1e-5
)
print("checks passed")
```

Expected numerical output, approximately:

```text
output: [[[-1.3416, -0.4472, 0.4472, 1.3416]]]
output shape: (1, 1, 4)
checks passed
```

PyTorch prints the result as a tensor, potentially including gradient metadata. The display above lists its approximate values rather than reproducing that metadata.

The shape `(1, 1, 4)` means one batch, one token, and four features. With all three tokens, the shape would be `(1, 3, 4)`.

### Why keepdim=True?

For an input shaped `(1, 3, 4)`:

```text
Input shape:              (1, 3, 4)
Mean and variance shapes: (1, 3, 1)
Output shape:             (1, 3, 4)
```

`dim=-1` selects features. `keepdim=True` retains a size-one feature dimension, allowing each token's mean and variance to broadcast across its features.

### How would you use the built-in module?

The equivalent Post-LN operation is:

```python
norm1 = nn.LayerNorm(x.shape[-1])  # Create once, outside the forward pass.
output = norm1(x + attention_output)
```

The manual function makes the formula visible. The built-in module is the usual implementation choice. In a complete model, modules and parameters are registered on an `nn.Module` so an optimizer can discover them. This example shows the calculation only; it does not perform training.

## 5. Review checklist

1. Residual connections add corresponding features, not concatenate them.
2. Each residual connection uses the input to its own sublayer, not always the original sentence embedding.
3. Standard Transformer LayerNorm normalizes features within each token independently.
4. Mean and variance are calculated from input values; scale and shift are learned.
5. Post-LN normalizes after residual addition; Pre-LN normalizes before the sublayer.
6. `norm1` and `norm2` have separate learned parameters, not different normalization axes.
7. These operations preserve the `(batch, tokens, d_model)` shape.
8. LayerNorm is not softmax: outputs can be negative and do not need to sum to one.

**Remember:** attention gathers context; residual connections add updates through a direct path; LayerNorm controls feature scale.
