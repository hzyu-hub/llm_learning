---
tags:
  - llm
  - tutorial
  - transformer
  - decoder
  - masked-attention
---

# Masked Multi-Head Attention: A Beginner-Friendly Tutorial

> **Series:** LLM Serials  
> **Previous:** [09_encoder_stack](../09_encoder_stack/README.md)  
> **Goal:** Understand the original Transformer decoder's masked self-attention and how a causal mask prevents future-token access.

## 1. What is it?

**Masked multi-head attention is self-attention that prevents each position from reading future positions.**

It combines three ideas:

| Term | Meaning |
| --- | --- |
| Self-attention | Queries, keys, and values come from the same sequence |
| Multi-head | Several attention heads calculate different learned combinations |
| Masked | Future positions are blocked before softmax |

In the original encoder-decoder Transformer, it is the **first attention sublayer in each decoder block**. The encoder uses unmasked self-attention over source positions, excluding padding. The decoder's later cross-attention reads encoder output and is a separate sublayer.

Our earlier block and stack examples were encoder-style. This tutorial begins the original Transformer's decoder, rather than switching to a decoder-only language model.

## 2. Why do we need the mask?

Suppose the target sentence is "I love China". During training, we shift the target sequence right:

| Decoder input at this position | Correct next-token target |
| --- | --- |
| `<BOS>` | I |
| I | love |
| love | China |
| China | `<EOS>` |

`<BOS>` marks the beginning, and `<EOS>` marks the end. The prediction targets are used by the loss function, not supplied as arguments to the attention function.

At the "love" position, the decoder should predict "China". If it could read the following "China" input, it would already have access to the answer.

The causal mask prevents that:

| Query / Key | `<BOS>` | I | love | China |
| --- | --- | --- | --- | --- |
| `<BOS>` | Allowed | Blocked | Blocked | Blocked |
| I | Allowed | Allowed | Blocked | Blocked |
| love | Allowed | Allowed | Allowed | Blocked |
| China | Allowed | Allowed | Allowed | Allowed |

**The current position remains visible because its representation predicts the next token.** The attention sublayer produces the representation; the rest of the decoder and the vocabulary output head produce the prediction.

## 3. How does the calculation work?

The calculation is the same as ordinary multi-head attention, with one additional masking step:

```text
Input vectors
    → Project into Q, K, V
    → Split into heads
    → Calculate scaled attention scores
    → Block future positions
    → Apply softmax
    → Calculate weighted sums of V
    → Concatenate heads
    → Apply output projection
```

Within each head:

$$
S=\frac{QK^T}{\sqrt{d_{\text{head}}}}.
$$

Rows represent **query positions**, and columns represent **key positions**.

We add a mask that leaves current and earlier positions unchanged and replaces finite future scores with negative infinity:

$$
M=
\begin{bmatrix}
0 & -\infty & -\infty & -\infty\\
0 & 0 & -\infty & -\infty\\
0 & 0 & 0 & -\infty\\
0 & 0 & 0 & 0
\end{bmatrix}.
$$

Then:

$$
A=\operatorname{softmax}(S+M),
\qquad O=AV.
$$

Because $e^{-\infty}=0$, blocked positions receive zero attention weight. The allowed weights in each row sum to one.

For example, the "love" row might become:

```text
Position:  <BOS>    I    love   China
Weight:     0.2   0.3    0.5    0.0
```

Its head output is therefore:

$$
o_{\text{love}}
=0.2v_{\text{BOS}}+0.3v_{\text{I}}+0.5v_{\text{love}}.
$$

These weights are illustrative. Actual weights depend on the input and learned parameters. Each head applies the same causal restriction, while using its own projected features.

## 4. What does the masking code mean?

Insert this after calculating `scores` and before softmax in our existing attention function:

```python
# True marks positions strictly above the main diagonal.
future_mask = torch.triu(
    torch.ones(
        seq_length,
        seq_length,
        dtype=torch.bool,
        device=x.device,
    ),
    diagonal=1,
)

# Replace future-position scores with negative infinity.
scores = scores.masked_fill(future_mask, float("-inf"))

# Normalize across keys; future positions get zero weight.
attn_weights = F.softmax(scores, dim=-1)
```

This is a code excerpt, not a standalone script. It uses `torch`, `F`, `x`, `seq_length`, and `scores` from our previously implemented `masked_multi_head_attention` example.

1. `torch.ones(..., dtype=torch.bool)` creates a matrix of `True` values.
2. `diagonal=1` keeps only the region strictly above the main diagonal, keeping self-attention allowed.
3. `masked_fill` replaces scores wherever the mask is `True`.
4. `dim=-1` normalizes across key positions.
5. The same two-dimensional mask broadcasts across all batches and heads.
6. `device=x.device` places the mask on the same CPU or GPU as the input.

Setting blocked scores to **zero before softmax would not work**, because $e^0=1$ and those positions could still receive attention. Masking scores also does not delete tokens or zero their embeddings.

This example handles causal masking for an unpadded sequence. Padding masks are an additional concern when batching sequences of different lengths. Our square mask assumes a full self-attention sequence without a KV cache.

## 5. What shapes should we expect?

For our example, `batch_size = 1`, `seq_length = 4`, `d_model = 4`, and `num_heads = 2`:

| Tensor | Shape |
| --- | --- |
| Input `x` | `(1, 4, 4)` |
| Q, K, V before splitting heads | `(1, 4, 4)` |
| Q, K, V after splitting heads | `(1, 2, 4, 2)` |
| Scores and attention weights | `(1, 2, 4, 4)` |
| Future mask | `(4, 4)` |
| Output from each head | `(1, 2, 4, 2)` |
| Final attention output | `(1, 4, 4)` |

The output contains updated feature vectors. The attention weights describe **which positions to read**, not probabilities of the next vocabulary token.

In our function's returned tensors:

```python
# Updated feature vector at the "love" position.
output[0, 2]

# Head 0's attention weights for the "love" query.
attn_weights[0, 0, 2]
```

The latter contains four weights corresponding to `<BOS>`, "I", "love", and "China". Its final entry is zero.

## 6. Where does it fit in the original decoder?

```text
Shifted target embeddings + positional information
    → Masked self-attention → Add & Norm
    → Cross-attention to encoder output → Add & Norm
    → FFN → Add & Norm
```

In masked self-attention, Q, K, and V come from the decoder input to that sublayer. In cross-attention, queries come from the decoder's current representations, while keys and values come from encoder output.

Apply causal masking in every decoder block. Cross-attention can read the available source sequence through the encoder's representations, excluding source padding; it does not use this target-position triangular mask.

During training, all target positions can still be calculated in parallel. The mask controls information flow, allowing each position to use only itself and earlier target positions.

During generation, causal attention is still required. With one new query token and a KV cache containing only past and current positions, there are no future keys to block for that single-token step.

## 7. How can we check the implementation?

Our runnable example used four decoder input positions and two heads. Useful tests check the actual output behavior:

1. The output shape is `(1, 4, 4)` and attention weights have shape `(1, 2, 4, 4)`.
2. Every weight strictly above the diagonal is zero, in every head.
3. Each attention row sums to approximately one.
4. Changing the last input token leaves all earlier attention outputs unchanged when parameters and positions stay fixed.

The fourth test checks what masking is meant to accomplish: future information cannot affect earlier representations.

The example uses randomly initialized, untrained weights. It demonstrates the mechanism rather than learned language understanding. It implements masked attention, not a complete decoder or training loop.

**Memory aid: causal self-attention can look backward and at itself, but never forward.**
