---
tags:
  - llm
  - tutorial
  - multi-head-attention
  - foundations
---

# LLM Fundamentals: Multi-Head Self-Attention (Stage 7)

> **Series:** LLM Serials  
> **Previous:** [03_self_attention](../03_self_attention/README.md)  
> **Goal:** Follow "I love China" from text to output vectors, and understand exactly how attention heads are split and merged.

## 1. The idea in one sentence

Multi-head self-attention gives each token several ways to gather information from the same sequence, then combines the results.

Single-head attention creates one attention distribution for each query token. Multi-head attention creates one distribution per query token **in each head**.

For "love" in "I love China," two heads might produce these distributions:

| Head | Weight on I | Weight on love | Weight on China |
| :--- | ---: | ---: | ---: |
| Head 1 | 0.60 | 0.20 | 0.20 |
| Head 2 | 0.10 | 0.20 | 0.70 |

One head gathers more information from "I"; the other gathers more from "China." These are hypothetical teaching numbers, not the output of the script below. Heads are not assigned fixed jobs such as "find the subject." Useful behavior must be learned during training.

**Every head receives the entire sequence. We do not give one word to each head.**

The pipeline is:

```text
+------------------------------------------------------+
| Sentence: "I love China"                             |
+------------------------------------------------------+
                            |
                            v
+------------------------------------------------------+
| Tokenize: ["I", "love", "China"]                     |
+------------------------------------------------------+
                            |
                            v
+------------------------------------------------------+
| Token IDs: [[0, 1, 2]]                               |
| Shape: (1, 3)                                        |
+------------------------------------------------------+
                            |
                            v
+------------------------------------------------------+
| Look up token and positional embeddings              |
| Add: X = word_vectors + position_vectors             |
| Shape: (1, 3, 4)                                     |
+------------------------------------------------------+
                            |
                            v
+------------------------------------------------------+
| Project: Q = X @ W_Q                                 |
|          K = X @ W_K                                 |
|          V = X @ W_V                                 |
| Each shape: (1, 3, 4)                                |
+------------------------------------------------------+
                            |
                            v
+------------------------------------------------------+
| Split projected features into heads                  |
| view(1, 3, 2, 2).transpose(1, 2)                     |
| Each Q/K/V shape: (1, 2, 3, 2)                       |
+------------------------------------------------------+
                            |
             +--------------+--------------+
             |                             |
             v                             v
+------------------------+    +------------------------+
| Head 1 attention       |    | Head 2 attention       |
| Q1 @ K1^T              |    | Q2 @ K2^T              |
| Divide by sqrt(2)      |    | Divide by sqrt(2)      |
| Softmax over keys      |    | Softmax over keys      |
| Weights @ V1           |    | Weights @ V2           |
| Output: (1, 3, 2)      |    | Output: (1, 3, 2)      |
+------------------------+    +------------------------+
             |                             |
             +--------------+--------------+
                            |
                            v
+------------------------------------------------------+
| Concatenate head outputs per token                   |
| transpose(1, 2).contiguous().view(1, 3, 4)           |
| Shape: (1, 3, 4)                                     |
+------------------------------------------------------+
                            |
                            v
+------------------------------------------------------+
| Output projection: Y = combined @ W_O                |
| Final shape: (1, 3, 4)                               |
+------------------------------------------------------+
```

## 2. Build the input from the sentence

### Tokens and token IDs

Our teaching tokenizer splits at whitespace:

```python
sentence = "I love China"
tokens = sentence.split()  # ["I", "love", "China"]
vocab = {"I": 0, "love": 1, "China": 2}
tokens_ids = torch.tensor([[vocab[token] for token in tokens]])
```

The list comprehension looks up the ID of each token. Its result is wrapped in another list to represent a batch containing one sentence.

```text
Tokens:    ["I", "love", "China"]
Token IDs: [[0, 1, 2]]
Shape:     (1, 3)
```

Real model tokenizers often use subwords, not whitespace-separated words. This tiny vocabulary recognizes only the three words in our example.

### Token embeddings

`nn.Embedding(3, 4)` creates a trainable table with three rows and four numbers per row. ID 0 selects the vector for "I," ID 1 selects "love," and ID 2 selects "China."

Creating the table and looking up its rows are different operations:

```python
token_embedding = nn.Embedding(len(vocab), d_model)  # Create the table.
word_vectors = token_embedding(tokens_ids)          # Look up the rows.
```

An embedding lookup preserves the ID tensor's dimensions and adds the embedding dimension:

| Token ID shape | Embedding dimension | Vector shape |
| :--- | :--- | :--- |
| `(3,)` | `4` | `(3, 4)` |
| `(1, 3)` | `4` | `(1, 3, 4)` |

`(3,)` means a one-dimensional tensor containing three elements. The comma denotes a one-item tuple; it does not mean a dimension is missing.

### Positional embeddings

Token embeddings identify tokens. Positional embeddings identify where those tokens occur.

For the example, positions are `[[0, 1, 2]]`. These position IDs happen to equal the token IDs, but they have different meanings. In "China love I," the token IDs would be `[[2, 1, 0]]`, while the position IDs would still be `[[0, 1, 2]]`.

We use a separate trainable table for positions:

```python
position_embedding = nn.Embedding(max_seq_length, d_model)
position_ids = torch.arange(seq_length).unsqueeze(0)
position_vectors = position_embedding(position_ids)
x = word_vectors + position_vectors
```

`unsqueeze(0)` adds a leading dimension: `(3,)` becomes `(1, 3)`.

Both vector tensors have shape `(1, 3, 4)`, so their addition is explicit and does not need implicit batch broadcasting.

For token position $i$:

```math
x_i = E_{\mathrm{token}}[\mathrm{token\_id}_i] + E_{\mathrm{position}}[i]
```

Important distinctions:

1. Vocabulary size counts available token types.
2. Sequence length counts token occurrences in the current sequence.
3. Maximum sequence length determines the capacity of this position table.

"I love China I love China" has six token positions but still uses only three vocabulary entries. Therefore, do not size the position table using `len(vocab)`.

For token IDs shaped `(T,)` or `(B, T)`, use `tokens_ids.shape[-1]` to get sequence length. `len(tokens_ids)` returns the first dimension, which is batch size for a batched tensor.

Learned position embeddings are one valid design. Other Transformers use sinusoidal encodings, rotary position embeddings, or other position mechanisms.

## 3. Define the projections and their dimensions

We choose:

| Setting | Value | Meaning |
| :--- | :--- | :--- |
| `batch_size` | `1` | One sentence |
| `seq_length` | `3` | Three tokens |
| `d_model` | `4` | Four input features per token |
| `num_heads` | `2` | Two attention heads |
| `head_dim` | `2` | Two projected features per head |

The example uses:

$$d_{\mathrm{head}} = \frac{d_{\mathrm{model}}}{H} = \frac{4}{2} = 2$$

The head count must be a positive divisor of `d_model` in this implementation.

With the convention `y = x @ w`, a weight matrix has shape `(input_features, output_features)`.

Each head's query projection maps four input features to two query features, so it has shape `(4, 2)`. Packing two such matrices side by side creates a `(4, 4)` matrix:

```math
W_Q = [W_{Q,1}\;W_{Q,2}]
```

The code projects all heads together:

$$Q = XW_Q,\qquad K = XW_K,\qquad V = XW_V$$

```text
X:                       (1, 3, 4)
Packed W_Q, W_K, W_V:     (4, 4)
Projected Q, K, V:        (1, 3, 4)
```

Each head can use all four input features. We split the **projected features**, not the original input vector.

Square weight matrices are a choice, not a universal requirement. More generally, packed query/key projections have shape $(d_{\mathrm{model}}, H d_k)$, value projections have shape $(d_{\mathrm{model}}, H d_v)$, and the output projection has shape $(H d_v, d_{\mathrm{model}})$. Our code assumes $d_k = d_v = d_{\mathrm{head}}$.

`torch.randn(...)` initializes numbers. `nn.Parameter(...)` marks a tensor as a learnable parameter. Training updates the numbers, not the chosen matrix shapes.

## 4. Split features, then arrange the heads

Start with projected queries shaped `(batch, tokens, features)`.

```python
q = q.view(batch_size, seq_length, num_heads, head_dim)
q = q.transpose(1, 2)
```

The shape changes are:

```text
(1, 3, 4)     batch, tokens, features
(1, 3, 2, 2)  batch, tokens, heads, features_per_head
(1, 2, 3, 2)  batch, heads, tokens, features_per_head
```

### Why this order in view?

`view` changes the grouping of existing values; it does not swap dimension order. We keep batch and tokens in place and split only the last dimension.

Use these illustrative projected vectors to see the grouping:

```text
Before splitting:
I:     [1, 2, 3, 4]
love:  [5, 6, 7, 8]
China: [9, 10, 11, 12]

After view(1, 3, 2, 2):
         Head 1    Head 2
I:       [1, 2]    [3, 4]
love:    [5, 6]    [7, 8]
China:   [9, 10]   [11, 12]
```

Calling `view(1, 2, 3, 2)` directly would group Head 1 as `[1, 2]`, `[3, 4]`, `[5, 6]`. That mixes the intended token/head assignments. The shape has the right element count, but the wrong meaning.

### What does transpose(1, 2) do?

Dimension numbering starts at zero. After the first `view`, dimension 1 is tokens and dimension 2 is heads. Swapping them groups all token vectors under each head:

```text
Head 1: I [1, 2], love [5, 6], China [9, 10]
Head 2: I [3, 4], love [7, 8], China [11, 12]
```

The same value is now indexed differently:

```python
# Before transpose: q[batch, token, head, feature]
# After transpose:  q[batch, head, token, feature]
```

Neither operation changes the numbers or computes attention. Keys and values follow the same steps.

## 5. Calculate attention within each head

For head $h$:

$$
A_h = \operatorname{softmax}\left(\frac{Q_hK_h^\top}{\sqrt{d_{\mathrm{head}}}}\right),
\qquad O_h = A_hV_h
$$

### Scores: queries meet keys

```python
scores = q @ k.transpose(-2, -1)
scores = scores / math.sqrt(head_dim)
```

`@` means matrix multiplication. Each query-key pair produces a dot product, not an element-wise product.

`transpose(-2, -1)` swaps the last two dimensions of the keys. The token and feature axes change places; batch and heads stay unchanged.

```text
Q:                (1, 2, 3, 2)
K transposed:     (1, 2, 2, 3)
Scores:           (1, 2, 3, 3)
```

Each query row meets every key column, separately in each head. Division by the square root of the per-head dimension controls score magnitude before softmax.

### Weights: normalize over keys

```python
attn_weights = torch.softmax(scores, dim=-1)
```

The score axes are `(batch, heads, query_tokens, key_tokens)`. Therefore, `dim=-1` normalizes over key tokens, giving each query its own distribution that sums to one.

Negative indexing counts from the end:

1. `-1` means the last dimension.
2. `-2` means the second-to-last dimension.
3. `shape[-1]` returns the size of the last dimension.
4. `dim=-1` tells an operation which dimension to use.

For example, `attn_weights[0, 0, 1, 2]` is the weight from "love" to "China" in the first head of the first batch.

### Values: gather information

```python
head_outputs = attn_weights @ v
```

For "love" in head $h$:

```math
o_{h,\mathrm{love}} =
a_{h,\mathrm{love},I}v_{h,I}
+ a_{h,\mathrm{love},\mathrm{love}}v_{h,\mathrm{love}}
+ a_{h,\mathrm{love},\mathrm{China}}v_{h,\mathrm{China}}
```

Each head has its own value vectors because it has its own value projection. Output shape: `(1, 2, 3, 2)`.

Attention weights are not the output features. Weights describe how values are mixed; output features are the result of that mixing.

## 6. Merge the heads and apply the output projection

```python
combined = head_outputs.transpose(1, 2).contiguous().view(
    batch_size, seq_length, num_heads * head_dim
)
output = combined @ w_o
```

1. `transpose(1, 2)` restores `(batch, tokens, heads, features_per_head)`.
2. `contiguous()` makes the memory layout compatible with the following `view`, copying if necessary. Shape and logical values stay unchanged.
3. `view(...)` combines head and feature dimensions into one feature dimension.
4. `@ w_o` mixes the concatenated features.

For one token, if the head outputs are `[0.8, 0.4]` and `[1.6, 0.8]`, concatenation produces `[0.8, 0.4, 1.6, 0.8]`. It does not add or average them.

$$
Y = \operatorname{Concat}(O_1,\ldots,O_H)W_O
$$

```text
Head outputs:     (1, 2, 3, 2)
After transpose:  (1, 3, 2, 2)
After merging:    (1, 3, 4)
Output W_O:       (4, 4)
Final output:     (1, 3, 4)
```

The sequence still has three positions. Each position receives a new four-feature vector, not a new token ID or a decoded word.

## 7. Complete runnable PyTorch example

Run this in an environment with PyTorch installed. It requires no downloaded model or tokenizer.

All parameters are randomly initialized and untrained. The code demonstrates data flow and tensor mechanics, not language understanding. It uses learned absolute position embeddings and unmasked, bidirectional self-attention. In a trained model, the tables and weights are retained and updated, not recreated for every sentence.

```python
import math

import torch
from torch import nn


def multi_head_attention(x, w_q, w_k, w_v, w_o, num_heads):
    """Project, split heads, calculate attention, and merge.

    Args:
        x: Input vectors, shape (batch, tokens, d_model).
        w_q, w_k, w_v: Packed projections, each (d_model, d_model).
        w_o: Output projection, shape (d_model, d_model).
        num_heads: A positive divisor of d_model.

    Returns:
        Output vectors (batch, tokens, d_model) and
        attention weights (batch, heads, query_tokens, key_tokens).
    """
    batch_size, seq_length, d_model = x.shape
    # Calculate the number of projected features per head.
    head_dim = d_model // num_heads

    # Project all tokens and all heads together.
    q = x @ w_q
    k = x @ w_k
    v = x @ w_v

    # Split projected features, then put heads before tokens.
    q = q.view(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
    k = k.view(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
    v = v.view(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)

    # Compare every query with every key inside each head.
    scores = q @ k.transpose(-2, -1)
    # Scale using the per-head dimension.
    scores = scores / math.sqrt(head_dim)
    # Normalize each query's scores over the key tokens.
    attn_weights = torch.softmax(scores, dim=-1)
    # Calculate weighted sums of the value vectors.
    head_outputs = attn_weights @ v

    # Restore token order and concatenate each token's head features.
    combined = head_outputs.transpose(1, 2).contiguous().view(
        batch_size, seq_length, num_heads * head_dim
    )
    # Mix the concatenated features with the output projection.
    output = combined @ w_o
    return output, attn_weights


torch.manual_seed(0)
d_model, num_heads = 4, 2
max_seq_length = 16

# 1. Tokenize the sentence with a simple word-level tokenizer.
sentence = "I love China"
tokens = sentence.split()

# 2. Look up token IDs and explicitly include the batch dimension.
vocab = {"I": 0, "love": 1, "China": 2}
tokens_ids = torch.tensor([[vocab[token] for token in tokens]])
seq_length = tokens_ids.shape[-1]

# 3. Look up token vectors from a trainable vocabulary table.
token_embedding = nn.Embedding(len(vocab), d_model)
word_vectors = token_embedding(tokens_ids)

# 4. Look up position vectors from a separate trainable table.
position_embedding = nn.Embedding(max_seq_length, d_model)
position_ids = torch.arange(seq_length).unsqueeze(0)
position_vectors = position_embedding(position_ids)

# 5. Combine token and position information; both shapes are (1, 3, 4).
x = word_vectors + position_vectors

# 6. Initialize packed, trainable projection matrices.
w_q = nn.Parameter(torch.randn(d_model, d_model))
w_k = nn.Parameter(torch.randn(d_model, d_model))
w_v = nn.Parameter(torch.randn(d_model, d_model))
w_o = nn.Parameter(torch.randn(d_model, d_model))

# 7. Apply attention to the input built from the sentence.
output, attn_weights = multi_head_attention(
    x, w_q, w_k, w_v, w_o, num_heads
)

print("tokens:", tokens)
print("token IDs:", tokens_ids.tolist())
print("position IDs:", position_ids.tolist())
print("word vectors shape:", tuple(word_vectors.shape))
print("position vectors shape:", tuple(position_vectors.shape))
print("output shape:", tuple(output.shape))
print("weights shape:", tuple(attn_weights.shape))
print("row sums:", attn_weights.sum(dim=-1).round(decimals=6).tolist())

# 8. Verify dimensions and normalization.
assert output.shape == (1, 3, 4)
assert attn_weights.shape == (1, 2, 3, 3)
torch.testing.assert_close(
    attn_weights.sum(dim=-1), torch.ones(1, 2, 3)
)
print("checks passed")
```

Expected output:

```text
tokens: ['I', 'love', 'China']
token IDs: [[0, 1, 2]]
position IDs: [[0, 1, 2]]
word vectors shape: (1, 3, 4)
position vectors shape: (1, 3, 4)
output shape: (1, 3, 4)
weights shape: (1, 2, 3, 3)
row sums: [[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]]
checks passed
```

This is an attention teaching example, not a full Transformer block. It omits masking, dropout, biases, residual connections, normalization, feed-forward layers, and training. A causal language model would mask future tokens. A full block combines attention with residual connections, normalization, and a feed-forward sublayer.

## 8. Review checklist

1. `tokens` is used to create token IDs; IDs select embedding rows.
2. Token embeddings describe token identity; positional embeddings describe position.
3. Every head sees all tokens and uses its own learned projections.
4. Packed projections are equivalent to separate per-head projections.
5. `view` splits the projected feature dimension; `transpose` changes axis order.
6. Queries and keys determine weights; values supply the information being mixed.
7. Softmax normalizes over keys for each query, separately in each head.
8. Head outputs are concatenated, then mixed by the output projection.
9. Sequence length stays unchanged; output vectors remain associated with their original token positions.
10. Model dimensions are design choices. Parameter values are learned during training.

Further reading: [Multi-head attention reference](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html).
