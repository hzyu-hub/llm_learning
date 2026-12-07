---
tags:
  - llm
  - tutorial
  - self-attention
  - foundations
---

# LLM Fundamentals: How Self-Attention Works (Stage 6)

> **Series:** LLM Serials  
> **Topic:** Self-Attention  
> **Goal:** Understand how every token builds a new vector by mixing information from the other tokens in the same sequence.  
> **Previous:** [02_embeddings](../02_embeddings/README.md)

---

## 1. The Big Picture: Where Does Stage 6 Fit?

Stages 4 and 5 hand the model a tensor of shape `(seq_len, d_model)`. Each row is one token, and it still knows only its own meaning plus its position. The word `"sat"` does not yet know whether a cat or a dog did the sitting.

Stage 6 fixes that. Self-attention lets every token look at every other token and rewrite itself as a mixture of what it found:

```text
Token vectors, shape (seq_len, d_model)
   |
   v
+---------------------------------------------------------+
|  STAGE 6: SELF-ATTENTION                                |
|  1. Project each token into Query, Key, and Value       |
|  2. Match every Query against every Key                 |
|  3. Turn the matches into weights that sum to 1         |
|  4. Mix the Values with those weights                   |
+---------------------------------------------------------+
   |
   v  Same length, one new vector per token
Add the result back to the input, then the feed-forward layer
```

The sequence does not get shorter or longer. Position $i$ goes in, and position $i$ comes out.

---

## 2. The Idea in One Sentence

Each token asks "which other tokens matter to me?", gets a weight for every token, and replaces its own vector with a weighted sum of their content.

Three learned projections split that job:

| Vector | Question it answers | What it is used for |
| :--- | :--- | :--- |
| **Query** $Q$ | What am I looking for? | Compared with every key |
| **Key** $K$ | What do I contain? | Compared with every query |
| **Value** $V$ | What information can I pass on? | Mixed into the output |

$Q$ and $K$ decide the weights. Only $V$ carries the content that gets mixed.

---

## 3. The Formula

For an input matrix $X$ with $T$ tokens and width $d$:

$$Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V$$

```math
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
```

| Symbol | Shape | Meaning |
| :--- | :--- | :--- |
| $X$ | $T \times d$ | input token vectors from Stages 4 and 5 |
| $W_Q, W_K$ | $d \times d_k$ | learned projections for queries and keys |
| $W_V$ | $d \times d_v$ | learned projection for values |
| $QK^{\top}$ | $T \times T$ | every query dotted with every key |
| $\sqrt{d_k}$ | scalar | keeps the dots from growing with dimension |
| softmax output $\alpha$ | $T \times T$ | one row per token, and each row sums to $1$ |
| result $Y$ | $T \times d_v$ | one new vector per token |

Writing two matrices next to each other already means matrix multiplication, so $QK^{\top}$ and $Q \cdot K^{\top}$ are the same operation. The dot is written in this note to make the operation visible. The $\times$ sign is avoided because it also means the cross product of vectors.

One output row is the weighted sum hidden inside that matrix product:

$$y_i = \sum_{j=1}^{T} \alpha_{ij} V_j$$

---

## 4. Worked Example: cat, sat, mat

Use three tokens and $d_k = 2$, so the scale is $\sqrt{2} \approx 1.414$. These are the vectors after the projections. The learned matrices only decide which vectors you start with.

| Token | Query $Q$     | Key $K$       | Value $V$     |
| :---- | :------------ | :------------ | :------------ |
| cat   | $(1.0,\ 0.0)$ | $(1.0,\ 0.2)$ | $(1.0,\ 0.0)$ |
| sat   | $(0.8,\ 0.6)$ | $(0.9,\ 0.4)$ | $(0.0,\ 1.0)$ |
| mat   | $(0.0,\ 1.0)$ | $(0.1,\ 1.0)$ | $(0.5,\ 0.5)$ |

### 4.1 Score the query for cat

Dot $Q_{\text{cat}} = (1.0, 0.0)$ with each key:

$$1.0, \qquad 0.9, \qquad 0.1$$

Divide by $\sqrt{2}$:

$$0.707, \qquad 0.636, \qquad 0.071$$

### 4.2 Turn the scores into weights

Softmax makes the row positive and forces it to sum to $1$:

$$\alpha_{\text{cat}} = (0.406,\ 0.379,\ 0.215)$$

### 4.3 Mix the values

$$y_{\text{cat}} = 0.406(1,0) + 0.379(0,1) + 0.215(0.5,0.5) = (0.514,\ 0.486)$$

Read $(0.514, 0.486)$ as "cat, after reading this sentence." It is still mostly cat, pulled toward sat, with a smaller share of mat. It is not a probability and it is not the attention map. The map is $\alpha$. This vector is the content produced by applying the map.

The same calculation for the other two queries gives:

| Query | Weights over cat, sat, mat | Output |
| :--- | :--- | :--- |
| cat | $0.406,\ 0.379,\ 0.215$ | $(0.514,\ 0.486)$ |
| sat | $0.348,\ 0.358,\ 0.294$ | $(0.495,\ 0.505)$ |
| mat | $0.256,\ 0.294,\ 0.450$ | $(0.481,\ 0.519)$ |

Only mat puts its largest weight on itself, because its query $(0.0, 1.0)$ lines up with its own key.

---

## 5. The Flow

![Self-Attention Flowchart](./self_attention_flowchart.png)

The blue arrow labeled **values** carries $V$. The blue arrow labeled **sum** carries $\alpha$. They meet in the output:

$$y_i = \sum_{j=1}^{T} \alpha_{ij} \cdot V_j$$

---

## 6. What the Output Represents

$V_{\text{cat}} = (1, 0)$ is the content cat offers to other tokens. $y_{\text{cat}} = (0.514, 0.486)$ is the content cat receives. The next layer treats that received vector as cat and builds a fresh query, key, and value from it.

Inside a real Transformer block, attention does not overwrite the input. The output is added back to it:

$$x'_i = x_i + y_i$$

The next layer receives $x'$, not $y$ alone. The addition is called a residual connection. It keeps the original token available while the attention result supplies the new context.

---

## 7. Hands-On: Test It Yourself in PyTorch

These four lines follow the formula: project, score, normalize, and mix.

```python
import math

import torch
import torch.nn.functional as F


def self_attention(x, w_q, w_k, w_v):
    """Run single-head self-attention.

    Args:
        x: Input token vectors, shape (batch, seq_len, d_model).
        w_q: Query projection, shape (d_model, d_k).
        w_k: Key projection, shape (d_model, d_k).
        w_v: Value projection, shape (d_model, d_v).

    Returns:
        The output vectors and the attention weights.
    """
    q = x @ w_q                                             # Q = X Wq
    k = x @ w_k                                             # K = X Wk
    v = x @ w_v                                             # V = X Wv
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])  # Q K^T / sqrt(d_k)
    alpha = F.softmax(scores, dim=-1)                       # each row sums to 1
    return alpha @ v, alpha                                 # weighted sum, then weights


torch.manual_seed(0)
x = torch.randn(1, 3, 4)
output, weights = self_attention(
    x,
    torch.randn(4, 2),
    torch.randn(4, 2),
    torch.randn(4, 2),
)

print("output shape:", tuple(output.shape))    # (1, 3, 2)
print("weights shape:", tuple(weights.shape))  # (1, 3, 3)
print("row sums:", weights.sum(dim=-1).round(decimals=6).tolist())
```

Each row of `weights` sums to $1$. Each row of `output` is the weighted sum of the value rows.

---

## 8. Why Self-Attention, Not the Obvious Alternative

A convolution only sees a fixed window. A recurrent network only sees the past through one hidden state, and that state has to carry everything. Self-attention spends a $T \times T$ score matrix so every position can read every other position directly. That cost is why later variants use a sliding window, sparse patterns, or linear attention.

---

## 9. Key Takeaways for Review

1. **Queries and keys make the weights. Values carry the content.** $QK^{\top}$ never enters the output directly. It only decides $\alpha$.
2. **One output row is a weighted sum.** $y_i = \sum_j \alpha_{ij} V_j$, and the weights in row $i$ sum to $1$.
3. **The position stays put.** Self-attention changes the vector at position $i$. It does not move that token to another position.
4. **A Transformer block adds the result back.** The next layer receives $x_i + y_i$, then the feed-forward layer runs.
5. **What happens next:** several attention heads run this operation in parallel with different projections, their outputs are concatenated, and one more projection mixes the heads.
