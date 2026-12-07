---
tags:
  - llm
  - tutorial
  - transformer
  - foundations
---

# Encoder Block: A Beginner-Friendly Tutorial

> **Series:** LLM Serials  
> **Previous:** [07_relu_and_gelu](../07_relu_and_gelu/README.md)  
> **Goal:** Understand how unmasked self-attention, the FFN, residual connections, and LayerNorm work together in the encoder block we built for "I love China".

## 1. What is an encoder block?

An **encoder block** updates the feature vector of every token in a sequence. Every token can read every other token, including later ones. It combines the components you have already learned:

1. **Multi-head self-attention:** gathers information from other tokens.
2. **Feed-forward network (FFN):** transforms each token's features.
3. **Residual connections:** add each sublayer's input back to its output.
4. **LayerNorm:** normalizes each token's features and applies learned scaling and shifting.

In our "I love China" example, the block receives three vectors and returns three updated vectors:

```text
Input:  (1, 3, 4)
         ↓
Encoder block
         ↓
Output: (1, 3, 4)

Dimensions: (batch size, number of tokens, features per token)
```

The shape stays the same, while the feature values change. In our example, `d_model = 4`, `num_heads = 2`, and `d_ff = 16`.

## 2. Follow the information through one encoder block

Our implementation uses **Post-LayerNorm**, meaning normalization happens after each residual addition.

### First: gather context with attention

The attention function in our program returns updated features and attention weights:

```python
attention_output, attention_weights = multi_head_attention(
    x, self.w_q, self.w_k, self.w_v, self.w_o, self.num_heads
)
```

For "love", attention calculates how much information to gather from "I", "love", and "China". Different heads can learn different patterns.

Then we add the original input and normalize:

```python
residual_layernorm_output = layer_norm(
    x + attention_output, self.gamma1, self.beta1
)
```

Mathematically, call this intermediate result $Z$:

$$
Z=\operatorname{LayerNorm}_1\left(X+\operatorname{Attention}(X)\right).
$$

The residual addition provides a direct path for the input information and helps gradients flow during training.

### Second: transform features with the FFN

```python
ffn_output = feed_forward(
    residual_layernorm_output, self.w1, self.b1, self.w2, self.b2
)
```

Our FFN follows this path for each token:

```text
4 features → Linear → 16 features → GELU → Linear → 4 features
```

Mathematically:

$$
\operatorname{FFN}(Z)
=\operatorname{GELU}(ZW_1+b_1)W_2+b_2.
$$

Every token uses the same FFN parameters, but the FFN processes each token independently. It does not directly mix token positions.

Finally, add the FFN's input and normalize:

```python
output = layer_norm(
    residual_layernorm_output + ffn_output, self.gamma2, self.beta2
)
```

$$
Y=\operatorname{LayerNorm}_2\left(Z+\operatorname{FFN}(Z)\right).
$$

Notice the two residual inputs: attention adds back $X$, and the FFN adds back $Z$. Each sublayer adds its own input, rather than both adding the original $X$.

These snippets show the operations inside the `EncoderBlock.forward` method from our existing program. They are excerpts, not a standalone script. In the equations, $X$ corresponds to `x`, $Z$ to `residual_layernorm_output`, and $Y$ to `output`.

### Track the shapes

| Step | Shape | Meaning |
| --- | --- | --- |
| Block input | `(1, 3, 4)` | Four features for each of three tokens |
| Attention weights | `(1, 2, 3, 3)` | Two heads, each comparing three queries with three keys |
| Attention output | `(1, 3, 4)` | Combined context features |
| First residual addition and LayerNorm | `(1, 3, 4)` | Contextual representation passed to the FFN |
| FFN hidden representation | `(1, 3, 16)` | Expanded features before and after GELU |
| FFN output | `(1, 3, 4)` | Projected features ready for residual addition |
| Block output | `(1, 3, 4)` | Updated token representations |

The FFN expands the feature dimension temporarily. The number of token positions stays three throughout.

## 3. What does the output mean?

For "I love China":

| Token | Input | Output |
| --- | --- | --- |
| "I" | Token and positional features | Updated features incorporating context |
| "love" | Token and positional features | Updated features incorporating context |
| "China" | Token and positional features | Updated features incorporating context |

The output is still a collection of vectors. It is not a sentence, predicted word, or probability distribution.

Useful representations emerge through training. Our randomly initialized example demonstrates the calculation but has not learned language.

Attention weights are a separate result. For example, `attention_weights[0, 0, 1]` contains the first head's weights for how "love" gathers information from all three token positions. Those three weights sum to approximately one.

## 4. How do encoder blocks form a model?

```text
Token embeddings + positional information
    → Encoder block 1
    → Encoder block 2
    → ...
    → Task-specific output layer
```

Each encoder block usually has its own parameters and receives the previous encoder block's output. Embeddings are created before the encoder stack, rather than added again inside every encoder block in our implementation.

For example, the existing class can be used as follows:

```python
encoder_block1 = EncoderBlock(d_model, num_heads, d_ff)
encoder_block2 = EncoderBlock(d_model, num_heads, d_ff)

output1, weights1 = encoder_block1(x)
output2, weights2 = encoder_block2(output1)
```

These two block instances have separate parameters. Both preserve the `(batch, tokens, d_model)` shape, allowing them to connect directly.

Our encoder block allows every token to attend to every other token. GPT-style models use a **causal mask** to prevent attention to future tokens. Many modern models also use **Pre-LayerNorm**, placing normalization before each sublayer. The formulas in this tutorial describe our Post-LayerNorm implementation specifically.

Our example is a simplified bidirectional encoder block. It omits dropout, attention projection biases, an output prediction head, and a training loop. The output head belongs to the surrounding model rather than the block itself.

## 5. Key takeaways

1. An encoder block combines attention, an FFN, residual connections, and normalization.
2. Attention gathers context across tokens; the FFN transforms each token's features.
3. Each residual connection adds the input to its own sublayer.
4. An encoder block preserves the overall token representation shape.
5. Stacked blocks usually have separate learned parameters.
6. An encoder block produces feature vectors; a task-specific output layer interprets them.

**Memory aid: attention gathers context, the FFN transforms features, and residual connections plus normalization support the computation through stacked blocks.**
