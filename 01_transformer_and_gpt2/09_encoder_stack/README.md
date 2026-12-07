---
tags:
  - llm
  - tutorial
  - transformer
  - foundations
---

# Encoder Stack: A Beginner-Friendly Tutorial

> **Series:** LLM Serials  
> **Previous:** [08_encoder_block](../08_encoder_block/README.md)  
> **Goal:** Understand how multiple encoder blocks connect and follow our "I love China" example through a two-block encoder stack.

## 1. What is an encoder stack?

An **encoder stack** is a sequence of encoder blocks. Each block receives the previous block's output and updates the token representations again. Every token can read every other token, including later ones.

Think of a document passing through several editors: each editor receives the current version and revises it. Similarly, each encoder block receives the current token vectors and transforms them. In a trained network, these transformations are learned together; we do not manually assign a language task to each encoder block.

| Term | Meaning |
| --- | --- |
| Encoder block | One stage containing unmasked self-attention, an FFN, residual connections, and normalization |
| Encoder stack | Several encoder blocks connected in sequence |
| Complete model | Embeddings, the stack, and the additional components needed for a task |

Stacking means passing information through encoder blocks sequentially. It does not mean concatenating their output tensors or calling `torch.stack`.

## 2. Follow "I love China" through the encoder stack

Our example starts with three tokens and four features per token:

```text
"I love China"
    ↓
Token IDs: [0, 1, 2]
    ↓
Token embeddings + positional embeddings
    ↓
x: (1, 3, 4)
    ↓
Encoder block 1: Attention → Add & Norm → FFN → Add & Norm
    ↓
output1: (1, 3, 4)
    ↓
Encoder block 2: Attention → Add & Norm → FFN → Add & Norm
    ↓
output2: (1, 3, 4)
```

For "love":

1. Encoder block 1 gathers information from the three token positions and transforms the resulting features.
2. Encoder block 2 receives the updated vectors for all three tokens, calculates new attention, and transforms the features again.
3. The final vector for "love" remains at the same token position, but its feature values have changed.

Every encoder block processes the whole sequence, not just one token. The attention weights are recalculated in each encoder block using that block's input and parameters.

These operations become useful through training. Randomly initialized encoder blocks perform calculations, but they have not learned language.

## 3. Connect the encoder blocks in our existing code

The following excerpt uses the `EncoderBlock` class and embedding setup from our earlier program. It is not a standalone script; keep those definitions and replace the single encoder block execution section with this two encoder block version.

```python
# Create two encoder blocks with separate trainable parameters.
encoder_block1 = EncoderBlock(d_model, num_heads, d_ff)
encoder_block2 = EncoderBlock(d_model, num_heads, d_ff)

# Process the embedded token vectors with the first encoder block.
output1, weights1 = encoder_block1(x)

# Pass the updated token vectors into the second encoder block.
output2, weights2 = encoder_block2(output1)

print("input shape:", tuple(x.shape))
print("encoder block 1 output:", tuple(output1.shape))
print("encoder block 2 output:", tuple(output2.shape))
print("encoder block 1 weights:", tuple(weights1.shape))
print("encoder block 2 weights:", tuple(weights2.shape))
```

With `d_model = 4`, `num_heads = 2`, and the sentence "I love China", the shapes are:

```text
input shape: (1, 3, 4)
encoder block 1 output: (1, 3, 4)
encoder block 2 output: (1, 3, 4)
encoder block 1 weights: (1, 2, 3, 3)
encoder block 2 weights: (1, 2, 3, 3)
```

The encoder block output has dimensions `(batch, tokens, features)`. The attention weights have dimensions `(batch, heads, query_tokens, key_tokens)`.

Only `output1` becomes the next encoder block's input. `weights1` is returned separately for inspection; we do not pass it into encoder block 2.

### Why do the encoder blocks have separate parameters?

Calling the `EncoderBlock` constructor twice creates two distinct encoder blocks. Each has its own query, key, value, output, FFN, and LayerNorm parameters. They share the same structure, but their learned transformations can differ.

Calling the same encoder block instance twice would reuse its parameters. That is parameter sharing, which is a different design from our independently parameterized encoder stack.

## 4. Why do the tensor shapes stay the same?

Each encoder block accepts and returns `(batch, tokens, d_model)`, so its output fits directly into the next encoder block.

| Quantity | Our example | What it controls |
| --- | --- | --- |
| Number of encoder blocks | 2 | Encoder stack depth |
| Number of heads per encoder block | 2 | Parallel attention heads within each encoder block |
| Model dimension | 4 | Features per token between encoder blocks |
| FFN hidden dimension | 16 | Temporary feature expansion inside each encoder block |

Adding encoder blocks increases depth. It does not automatically increase the number of tokens or features per token. Inside each FFN, the shape temporarily becomes `(1, 3, 16)` before returning to `(1, 3, 4)`.

Two heads and two encoder blocks describe different things: the heads calculate attention in parallel inside an encoder block, while the encoder blocks process representations one after another.

## 5. The mathematical view

Let $H_0=X$ be the embedded input. An encoder stack of $N$ encoder blocks computes:

$$
H_{\ell}=\operatorname{EncoderBlock}_{\ell}(H_{\ell-1}),
\qquad \ell=1,\ldots,N.
$$

For two blocks:

$$
H_1=\operatorname{EncoderBlock}_1(X),
$$

$$
H_2=\operatorname{EncoderBlock}_2(H_1).
$$

In our code, $H_1$ is `output1` and $H_2$ is `output2`. Each encoder block uses the Post-LayerNorm calculation explained in [08_encoder_block](../08_encoder_block/README.md).

More encoder blocks provide more stages of learned computation. They also require more compute and memory. More depth does not automatically guarantee better results; architecture, data, and training all matter.

## 6. What happens after the encoder stack?

The encoder stack returns token feature vectors. A task-specific head can convert those features into predictions.

For a language model with vocabulary size $V$, a vocabulary projection can map the final representations to logits:

$$
\text{logits}=H_NW_{\text{vocab}}+b_{\text{vocab}}.
$$

The shape changes from `(batch, tokens, d_model)` to `(batch, tokens, vocabulary_size)`. A softmax across vocabulary entries converts logits into probabilities when needed. The vocabulary head is not included in our current example.

Our simplified encoder stack uses bidirectional attention: every token may attend to every token. A causal next-token language model must apply a causal mask in every encoder block to prevent access to future positions. Adding a vocabulary head alone does not make our unmasked example a valid causal language model.

Our learned positional embeddings are added once before the encoder stack. Other architectures can inject positional information inside attention instead. Many Pre-LayerNorm models also apply a final normalization after the encoder stack; our existing code uses Post-LayerNorm encoder blocks.

## 7. Key takeaways

1. An encoder stack chains several encoder blocks in sequence.
2. Each encoder block receives the previous encoder block's token representations.
3. Encoder blocks normally have separate parameters and calculate their own attention weights.
4. The overall `(batch, tokens, d_model)` shape stays the same across our encoder stack.
5. Attention heads describe parallel work inside an encoder block; encoder stack depth counts sequential encoder blocks.
6. Training teaches the transformations across the encoder stack together, usually through a loss computed from the model's output.
7. The final representations need a task-specific head to become predictions.

**Memory aid: one encoder block updates the representations once; an encoder stack updates them through several learned stages.**
