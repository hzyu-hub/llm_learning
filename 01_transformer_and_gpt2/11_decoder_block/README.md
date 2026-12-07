# Decoder Block in the Original Transformer

## 1. Concepts

A **decoder block** updates one vector per target token. The first block receives target embeddings with positional information. Each later block receives the previous block's output. All six blocks in the original Transformer can read the same final encoder output. After the sixth block, a linear projection and softmax turn each target vector into next-token probabilities.

Suppose the source sentence is in Chinese and the target is `I love China`. Follow the decoder position for `love` through one block.

| Sublayer | What happens at `love` |
| --- | --- |
| **Masked self-attention** | It can read target positions `<BOS>`, `I`, and `love`. The causal mask blocks the later position `China`. |
| **Cross-attention** | It uses its updated vector to look up information in the encoder's representation of the whole source sentence. |
| **Feed-forward network** | It transforms the `love` vector using the same two-layer network applied independently at every target position. |

In attention, a **query** describes what a position is looking for, a **key** is what it compares against, and a **value** is the information it reads. Each head learns its own projections into query, key, and value features. The outputs from the heads are then combined.

After each sublayer, **Add & Norm** adds the sublayer input back to its output, then normalizes each token across its features. The residual addition gives the original vector a direct path into the next step. Each of the three normalization steps has its own learned scale and shift.

During training, the decoder input and next-token labels are shifted by one position.

```text
Decoder input   <BOS>   I      love    China
Training label  I       love   China   <EOS>
```

The vector at `love` is used to predict `China`. All four positions can be processed in one training pass because the mask keeps future tokens hidden from each position. During generation, the decoder starts with `<BOS>` and predicts the next token from the last position of the current prefix.

## 2. From the formulas to the code

### Attention

Start by multiplying the input vectors by learned projection matrices. Here $X$ is the current decoder state and $E$ is the encoder output.

| Sublayer | Query | Key and value |
| --- | --- | --- |
| Masked self-attention | $Q = XW_{Q}$ | $K = XW_{K}$, $V = XW_{V}$ |
| Cross-attention | $Q = XW_{Q}$ | $K = EW_{K}$, $V = EW_{V}$ |

Each sublayer learns its own matrices. In the code, the projections are reshaped into `(batch, heads, tokens, head_dim)`, where $`d_{\text{head}} = d_{\text{model}} / \text{num\_heads}`$. For each head, the query at position $i$ scores the key at position $j$ with a dot product. Dividing by $\sqrt{d_{\text{head}}}$ helps keep scores from growing as the head gets wider.

$$
s_{ij} = \dfrac{q_{i}\cdot k_{j}}{\sqrt{d_{\text{head}}}} + M_{ij},
\qquad
M_{ij} = \begin{cases}
-\infty & \text{if } j > i \text{ in masked self-attention}, \\
0 & \text{otherwise}.
\end{cases}
$$

Convert those scores into weights with softmax over the keys, then take a weighted sum of their values.

$$
a_{ij} = \dfrac{\exp(s_{ij})}{\sum_{j'} \exp(s_{ij'})},
\qquad
h_{i} = \sum_{j} a_{ij}v_{j}
$$

Because $\exp(-\infty) = 0$, the `love` query gives exactly zero weight to the `China` key in self-attention. In the code, `masked_fill` applies this mask before `softmax`. Cross-attention has no causal mask because all source tokens are available. Finally, concatenate the heads and multiply by $W_{O}$ to return to the model width.

### Feed-forward network

For each token vector $x$, the first projection expands the feature dimension from $d_{\text{model}}$ to $d_{\text{ff}}$. ReLU replaces negative values with zero, and the second projection brings the vector back to $d_{\text{model}}$.

$$
\operatorname{FFN}(x) = \operatorname{ReLU}(xW_{1} + b_{1})W_{2} + b_{2}
$$

### Add & Norm

For one token, add the sublayer update to its input vector to get $z$. Then compute the mean and population variance across its $d = d_{\text{model}}$ features.

$$
z = x + \operatorname{Sublayer}(x),
\qquad
\mu = \dfrac{1}{d}\sum_{k=1}^{d} z_{k},
\qquad
\sigma^{2} = \dfrac{1}{d}\sum_{k=1}^{d}(z_{k}-\mu)^{2}
$$

Center each feature, divide by the standard deviation with a small $\epsilon$ inside the square root, then apply the learned scale $\gamma$ and shift $\beta$.

$$
y_{k} = \gamma_{k}\dfrac{z_{k}-\mu}{\sqrt{\sigma^{2}+\epsilon}}+\beta_{k}
$$

This is the order used by `residual_connection_and_layer_norm`. For cross-attention, the sublayer also takes the encoder output as an input.

## 3. Decoder block diagram

```mermaid
flowchart TD
    input[Target vectors] --> self[Masked self-attention]
    self --> norm1[Add and norm]
    input -->|Residual| norm1
    norm1 --> cross[Cross-attention]
    encoder[Final encoder output] -->|Keys and values| cross
    norm1 -->|Residual| norm2[Add and norm]
    cross --> norm2
    norm2 --> ff[Feed-forward network]
    norm2 -->|Residual| norm3[Add and norm]
    ff --> norm3
    norm3 --> output[Updated target vectors]
```

Each residual arrow carries the input of its own sublayer. Follow the main path in `DecoderBlock.forward()`, where each sublayer is immediately followed by `residual_connection_and_layer_norm`.

## 4. Runnable PyTorch example

Copy the Python block into one file and run it with PyTorch installed. The example keeps the separate attention helpers and the custom Add & Norm function. It uses random vectors to stand in for the four target tokens and three encoder states, so the example checks the decoder mechanics before training.

```python
import math

import torch
from torch import nn


def masked_multi_head_attention(x, w_q, w_k, w_v, w_o, num_heads):
    """Run causal multi-head self-attention on decoder token vectors."""
    batch_size, seq_length, d_model = x.shape
    head_dim = d_model // num_heads

    # Project the target vectors into queries, keys, and values.
    q = x @ w_q
    k = x @ w_k
    v = x @ w_v

    # Put the heads before the token dimension.
    q = q.reshape(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
    k = k.reshape(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
    v = v.reshape(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)

    # Score each query against each key and mask future target positions.
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
    future_mask = torch.triu(
        torch.ones(seq_length, seq_length, dtype=torch.bool, device=x.device),
        diagonal=1,
    )
    scores = scores.masked_fill(future_mask, float("-inf"))

    # Normalize over keys and use the weights to combine values.
    attn_weights = torch.softmax(scores, dim=-1)
    head_output = attn_weights @ v

    # Join the heads and project back to the model width.
    combined = head_output.transpose(1, 2).reshape(batch_size, seq_length, d_model)
    output = combined @ w_o
    return output, attn_weights


def residual_connection_and_layer_norm(x, sublayer_output, gamma, beta, eps=1e-6):
    """Apply a residual connection followed by layer normalization."""
    x = x + sublayer_output  # Residual connection
    mean = x.mean(dim=-1, keepdim=True)
    variance = (x - mean).pow(2).mean(dim=-1, keepdim=True)
    normalized = (x - mean) / torch.sqrt(variance + eps)
    normalized = gamma * normalized + beta  # Scale and shift
    return normalized


def cross_attention(x, encoder_output, w_q, w_k, w_v, w_o, num_heads):
    """Use decoder queries to read the encoder states."""
    batch_size, seq_length, d_model = x.shape
    encoder_seq_length = encoder_output.size(1)
    head_dim = d_model // num_heads

    # Project decoder queries and encoder keys and values.
    q = x @ w_q
    k = encoder_output @ w_k
    v = encoder_output @ w_v

    # The queries span target positions and the keys and values span source positions.
    q = q.reshape(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
    k = k.reshape(batch_size, encoder_seq_length, num_heads, head_dim).transpose(1, 2)
    v = v.reshape(batch_size, encoder_seq_length, num_heads, head_dim).transpose(1, 2)

    # Compute a weighted sum over source positions for each target query.
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
    attn_weights = torch.softmax(scores, dim=-1)
    head_output = attn_weights @ v

    # Join the heads and project back to the model width.
    combined = head_output.transpose(1, 2).reshape(batch_size, seq_length, d_model)
    output = combined @ w_o
    return output, attn_weights


def feed_forward_network(x, w1, b1, w2, b2):
    """Apply two linear transformations with ReLU between them."""
    x = x @ w1 + b1  # Expand the feature dimension.
    x = torch.relu(x)
    x = x @ w2 + b2  # Return to the model width.
    return x


class DecoderBlock(nn.Module):
    """Run one block of the original Transformer decoder."""

    def __init__(self, encoder_output, d_model, num_heads, d_ff):
        super().__init__()
        self.encoder_output = encoder_output
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff

        # Initialize separate projections for the two attention sublayers.
        self.w_q = nn.Parameter(torch.randn(d_model, d_model))
        self.w_k = nn.Parameter(torch.randn(d_model, d_model))
        self.w_v = nn.Parameter(torch.randn(d_model, d_model))
        self.w_o = nn.Parameter(torch.randn(d_model, d_model))
        self.w_q_cross = nn.Parameter(torch.randn(d_model, d_model))
        self.w_k_cross = nn.Parameter(torch.randn(d_model, d_model))
        self.w_v_cross = nn.Parameter(torch.randn(d_model, d_model))
        self.w_o_cross = nn.Parameter(torch.randn(d_model, d_model))

        # Give each normalization step its own scale and shift.
        self.self_attn_gamma = nn.Parameter(torch.ones(d_model))
        self.self_attn_beta = nn.Parameter(torch.zeros(d_model))
        self.cross_attn_gamma = nn.Parameter(torch.ones(d_model))
        self.cross_attn_beta = nn.Parameter(torch.zeros(d_model))
        self.ff_gamma = nn.Parameter(torch.ones(d_model))
        self.ff_beta = nn.Parameter(torch.zeros(d_model))

        # Initialize the feed-forward layers and their biases.
        self.w1 = nn.Parameter(torch.randn(d_model, d_ff))
        self.b1 = nn.Parameter(torch.zeros(d_ff))
        self.w2 = nn.Parameter(torch.randn(d_ff, d_model))
        self.b2 = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        """Return the updated target vectors and cross-attention weights."""
        # Read the target prefix.
        attn_output, _ = masked_multi_head_attention(
            x, self.w_q, self.w_k, self.w_v, self.w_o, self.num_heads
        )
        x = residual_connection_and_layer_norm(
            x, attn_output, self.self_attn_gamma, self.self_attn_beta
        )

        # Read the source sentence.
        output, attn_weights = cross_attention(
            x, self.encoder_output, self.w_q_cross, self.w_k_cross,
            self.w_v_cross, self.w_o_cross, self.num_heads,
        )
        x = residual_connection_and_layer_norm(
            x, output, self.cross_attn_gamma, self.cross_attn_beta
        )

        # Transform each target vector independently.
        ff_output = feed_forward_network(x, self.w1, self.b1, self.w2, self.b2)
        x = residual_connection_and_layer_norm(x, ff_output, self.ff_gamma, self.ff_beta)
        return x, attn_weights


torch.manual_seed(7)
tokens = ["<BOS>", "I", "love", "China"]
d_model, num_heads, d_ff = 16, 4, 32

# Make one batch with four target vectors and three encoder vectors.
target = torch.randn(1, len(tokens), d_model)
encoder_output = torch.randn(1, 3, d_model)
block = DecoderBlock(encoder_output, d_model, num_heads, d_ff)

with torch.no_grad():
    states, cross_weights = block(target)
    _, self_weights = masked_multi_head_attention(
        target, block.w_q, block.w_k, block.w_v, block.w_o, num_heads
    )

    # Index the query row for love and the key column for China.
    love = tokens.index("love")
    china = tokens.index("China")
    blocked_weights = self_weights[0, :, love, china]
    print("Decoder states:", tuple(states.shape))
    print("Cross-attention weights:", tuple(cross_weights.shape))
    print("Self-attention from love to China:", blocked_weights.tolist())
    assert torch.all(blocked_weights == 0)
```

Expected output

```text
Decoder states: (1, 4, 16)
Cross-attention weights: (1, 4, 4, 3)
Self-attention from love to China: [0.0, 0.0, 0.0, 0.0]
```

The output states have shape `(batch, target positions, features)`. The weights from `block(target)` have shape `(batch, heads, target queries, source keys)`. The final line prints one zero per head from the separate call to masked self-attention.

This example uses one block, a fixed source batch, and unpadded input. It leaves out dropout, the embedding layers, and the vocabulary projection to focus on the decoder block.

[Original Transformer paper, sections 3.1 to 3.3](https://arxiv.org/abs/1706.03762)
