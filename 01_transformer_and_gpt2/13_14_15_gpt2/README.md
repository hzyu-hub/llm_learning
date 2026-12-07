# GPT-2 (Generative Pre-trained Transformer 2)

## 1. Concepts

**GPT-2** (Radford et al., 2019) is a **decoder-only** Transformer language model trained on one simple objective: given all previous tokens in a sequence, predict the very next token. Compared with the original encoder-decoder Transformer (`12_original_transformer.md`), GPT-2 removes the encoder and cross-attention completely, leaving a clean stack of identical causal blocks.

Trace the running example `"I love China, and I love Canada.\n"` through the full GPT-2 pipeline:

| Stage                                                       | Input                                                  | What happens                                                                                                                                                  | Output                                                     |
| ----------------------------------------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| **Tokenization (`prepare_data`)**                           | Raw text `"I love China, and I love Canada.\n"`        | Maps each unique character to an integer ID (`vocab_size = 15`) and splits the stream 90/10 into `train` and `val`                                            | Integer ID stream of shape `(T,)`                          |
| **Token and learned position embeddings (`GPT2.forward`)**  | Token IDs of shape `(batch, length)`                   | Looks up each token vector in `token_embeddings` and adds its learned vector from `positional_embeddings`                                                     | Input vectors of shape `(batch, length, d_model)`          |
| **Pre-LN causal block stack (`TransformerBlock`)**          | Hidden states of shape `(batch, length, d_model)`      | Repeats `num_layers` blocks, each running `LayerNorm` before `masked_causal_attention` and `feed_forward`, adding both back to the residual stream            | Contextualized vectors of shape `(batch, length, d_model)` |
| **Final LayerNorm and weight-tied logits (`GPT2.forward`)** | Final block output of shape `(batch, length, d_model)` | Normalizes the accumulated residual stream with `gamma_final`/`beta_final`, then multiplies by `token_embeddings.T`                                           | Vocabulary `logits` of shape `(batch, length, vocab_size)` |
| **Training (`batch_loss`) or generation (`generate`)**      | `logits` and shifted targets `y` (or a prompt)         | Training scores every position in parallel with cross-entropy; generation scales the last-position logits by `temperature`, samples one next token, and loops | Loss scalar (train) or generated text (eval)               |
|                                                             |                                                        |                                                                                                                                                               |                                                            |

### What changed from the original Transformer to GPT-2

1. **Decoder-only architecture.** There is no source sentence to translate, so the encoder stack and decoder cross-attention are removed. Every block has only two sublayers: masked causal self-attention and a feed-forward network.
2. **Pre-LN blocks plus a final LayerNorm.** The original Transformer used Post-LN (`LayerNorm(x + sublayer(x))`), which places normalization directly on the residual path. GPT-2 moves normalization **before** each sublayer (`x + sublayer(LayerNorm(x))`), keeping a clean residual highway for gradients to flow through deep stacks. Because the residual stream accumulates unnormalized additions across all layers, GPT-2 adds one final `LayerNorm` right before computing vocabulary logits.
3. **Learned positional embeddings.** Instead of fixed sine and cosine waves, GPT-2 learns a lookup table `positional_embeddings` of size `(context_length, d_model)` directly by backpropagation.
4. **GELU activation.** The feed-forward layer uses smooth **GELU** (with the tanh approximation) instead of ReLU.
5. **Weight tying.** The same matrix `token_embeddings` converts token IDs into vectors at the bottom and projects hidden vectors back into vocabulary scores at the top.

### Three ideas beginners often find confusing

1. **Why the running example tests self-attention.** The phrase `"I love"` appears twice in `"I love China, and I love Canada.\n"`. After `"\nI love"`, the model must look back to the line start and predict `" China"`. After `"and I love"`, causal attention sees `"and "` in the history and switches its prediction to `" Canada"`.
2. **Why real GPT-2 prints word by word while our script prints character by character.** A Transformer never sees words or characters; it only predicts one integer token ID per step. Our small tutorial uses a character tokenizer (`vocab_size = 15`), so each step prints one character. Real GPT-2 uses **Byte-Pair Encoding (BPE)** (`vocab_size = 50257`), where common English words such as `" love"` or `" Canada"` are single tokens, so streaming one token per step looks like word-by-word output while keeping sequences 3 to 4 times shorter.
3. **Why generation needs a stop condition.** During training, every position in a window is trained in parallel by shifting targets by one token (`y` is `x` shifted left by 1). During generation, `generate()` runs one token at a time in a loop. Without a stop condition (like breaking on `"\n"` here, or a special `<EOS>` token in real LLMs), the loop crosses the sentence boundary and keeps predicting until `max_new_tokens` is reached.

---

## 2. From the formulas to the code

### Token and learned positional embeddings (`GPT2.forward`)

Each token ID $`w_{t} \in \{0, \dots, V - 1\}`$ at position $`t \in \{0, \dots, T - 1\}`$ is mapped to a $d_{\text{model}}$-dimensional vector by adding its token embedding and its learned position embedding:

$$
X^{(0)}_{t} = E_{\text{tok}}[w_{t}] + E_{\text{pos}}[t]
$$

In `GPT2.__init__` and `GPT2.forward`:
- $E_{\text{tok}}$ is `self.token_embeddings`, initialized with standard deviation $0.02$ and shape `(vocab_size, d_model)`.
- $E_{\text{pos}}$ is `self.positional_embeddings`, initialized with standard deviation $0.02$ and shape `(context_length, d_model)`.
- `positions = torch.arange(length, device=tokens.device)` builds $t = 0, \dots, T - 1$, and `x = self.token_embeddings[tokens] + self.positional_embeddings[positions]` computes $X^{(0)}$.

### Layer Normalization (`LayerNorm`)

For each token vector $x \in \mathbb{R}^{d_{\text{model}}}$, `LayerNorm` computes the mean and variance across the feature axis (`dim=-1`), standardizes the vector, and applies learnable scale $\gamma$ and shift $\beta$:

$$
\mu = \dfrac{1}{d_{\text{model}}} \sum_{k=1}^{d_{\text{model}}} x_{k},
\qquad
\sigma^{2} = \dfrac{1}{d_{\text{model}}} \sum_{k=1}^{d_{\text{model}}} (x_{k} - \mu)^{2}
$$

$$
\text{LayerNorm}(x) = \gamma \odot \dfrac{x - \mu}{\sqrt{\sigma^{2} + \epsilon}} + \beta
$$

In `LayerNorm(x, gamma, beta, eps=1e-5)`:
- $\mu$ is `mean = x.mean(dim=-1, keepdim=True)`.
- $\sigma^{2}$ is `variance = (x - mean).square().mean(dim=-1, keepdim=True)`.
- $1 / \sqrt{\sigma^{2} + \epsilon}$ is `torch.rsqrt(variance + eps)`.
- $\gamma$ and $\beta$ are `gamma1`/`beta1`, `gamma2`/`beta2` in each `TransformerBlock`, and `gamma_final`/`beta_final` in `GPT2`.

### Pre-LN Transformer block (`TransformerBlock.forward`)

Each GPT-2 layer updates the residual stream $x$ in two Pre-LN residual steps:

$$
h = x + \text{CausalMHA}(\text{LayerNorm}_{1}(x))
$$

$$
x_{\text{out}} = h + \text{FFN}(\text{LayerNorm}_{2}(h))
$$

In `TransformerBlock.forward(x, mask)`:
- `norm_attn = LayerNorm(x, self.gamma1, self.beta1)` computes $\text{LayerNorm}_{1}(x)$.
- `x = x + masked_causal_attention(...)` produces $h$ while keeping the residual shortcut unnormalized.
- `norm_ffn = LayerNorm(x, self.gamma2, self.beta2)` computes $`\text{LayerNorm}_{2}(h)`$, and `x + feed_forward(...)` produces $`x_{\text{out}}`$.

### Masked causal multi-head self-attention (`masked_causal_attention`)

Given normalized inputs $X \in \mathbb{R}^{T \times d_{\text{model}}}$, the layer computes queries, keys, and values $Q = X W_{Q} + b_{Q}$, $K = X W_{K} + b_{K}$, $V = X W_{V} + b_{V}$, splits them into $`H = \text{num\_heads}`$ heads of width $d_{\text{head}} = d_{\text{model}} / H$ (`32 / 4 = 8` in the script), and computes masked scaled dot-product attention:

```math
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\dfrac{Q K^{T}}{\sqrt{d_{\text{head}}}} + M\right) V
```

where the causal mask $M \in \mathbb{R}^{T \times T}$ enforces left-to-right reading:

```math
M_{ij} = \begin{cases} 0 & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases}
```

Because $e^{-\infty} = 0$, every token at row $i$ assigns exact probability $0$ to all future columns $j > i$. After weighting $V$, the heads are concatenated back to $d_{\text{model}}$, multiplied by $W_{O}$, and shifted by the output bias $b_{O}$. These four biases are what bring each block to the official GPT-2 count $12C^{2} + 13C$.

In `masked_causal_attention`:
- `q = (x @ w_q + b_q)` (and the same for $K$ and $V$) adds the official GPT-2 attention biases, which start at zero.
- `mask = torch.ones(length, length, dtype=torch.bool, device=tokens.device).tril()` creates the lower-triangular allowed mask ($j \le i$ is `True`).
- `scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)` computes $Q K^{T} / \sqrt{d_{\text{head}}}$.
- `masked_scores = scores.masked_fill(~mask, float("-inf"))` adds $M$.
- `weights = masked_scores.softmax(dim=-1)` turns allowed scores into attention weights, and `attended @ w_o + b_o` merges all heads.

### Feed-forward network with tanh GELU (`feed_forward`)

Each token vector passes independently through a two-layer MLP expanding from $d_{\text{model}}$ to $d_{\text{ff}} = 4 d_{\text{model}}$ (`32` to `128`) and projecting back:

$$
\text{FFN}(x) = \text{GELU}(x W_{1} + b_{1}) W_{2} + b_{2}
$$

GPT-2 uses the tanh approximation of GELU:

```math
\text{GELU}(z) \approx 0.5 z \left(1 + \tanh\!\left(\sqrt{\dfrac{2}{\pi}}\left(z + 0.044715 z^{3}\right)\right)\right)
```

In `feed_forward(x, w1, b1, w2, b2)`, `F.gelu(x @ w1 + b1, approximate="tanh")` evaluates the hidden layer and `hidden @ w2 + b2` projects back to `d_model`.

### Final LayerNorm, weight-tied logits, and cross-entropy loss (`batch_loss`)

After the final block outputs $X^{(L)}$, GPT-2 applies `LayerNorm` one last time and multiplies by the transposed token embedding matrix to score every vocabulary token:

$$
Z = \text{LayerNorm}_{\text{final}}(X^{(L)}) E_{\text{tok}}^{T} \in \mathbb{R}^{B \times T \times V}
$$

For each batch window $x_{b, 1..T}$ and its 1-step shifted target $y_{b, 1..T}$ (where $y_{b,t} = x_{b, t+1}$), training minimizes the average negative log-likelihood (cross-entropy loss) across all $B \cdot T$ positions in parallel:

$$
\mathcal{L} = -\dfrac{1}{B \cdot T} \sum_{b=1}^{B} \sum_{t=1}^{T} \log \dfrac{\exp(Z_{b, t, y_{b,t}})}{\sum_{v=1}^{V} \exp(Z_{b, t, v})}
$$

**Sanity check before training:** When weights are random, the model guesses nearly uniformly across all $V = 15$ characters, so each target gets probability $P \approx 1 / 15$ and the starting loss should sit close to:

```math
\mathcal{L}_{\text{random}} = -\log\!\left(\dfrac{1}{V}\right) = \ln(15) \approx 2.7081
```

In `batch_loss(model, x, y)`, `logits.reshape(-1, logits.size(-1))` flattens $(B, T, V)$ into $(B \cdot T, V)$ and `F.cross_entropy(..., y.reshape(-1))` computes $\mathcal{L}$.

### Parameter count

Each `TransformerBlock` stores two LayerNorms, causal attention, and the feed-forward network. With $C = d_{\text{model}} = 32$ in the script:

- $`\text{LayerNorm}_{1} + \text{LayerNorm}_{2}`$: a scale $\gamma$ and a shift $\beta$ for each, so $2 \times 2C = 4C = 128$
- Attention $W_{Q}, W_{K}, W_{V}$ and their biases: $3C^{2} + 3C = 3168$
- Output projection $W_{O}, b_{O}$: $C^{2} + C = 1056$
- FFN $W_{1}, b_{1}, W_{2}, b_{2}$ with $d_{\text{ff}} = 4C$: $(C \cdot 4C + 4C) + (4C \cdot C + C) = 8C^{2} + 5C = 8352$
- Block total: $12C^{2} + 13C = 12288 + 416 = 12704$

The full tiny model adds the token embedding $VC$, the learned position table $T_{\text{ctx}}C$, $N$ blocks, and the final LayerNorm $2C$. Weight tying reuses $E_{\text{tok}}$ as the output head, so that matrix is counted once:

```math
\#\text{params} = VC + T_{\text{ctx}}C + N(12C^{2} + 13C) + 2C
```

In the script, $V = 15$, $T_{\text{ctx}} = 32$, $N = 2$, so $15 \times 32 + 32 \times 32 + 2 \times 12704 + 64 = 480 + 1024 + 25408 + 64 = 26976$. The assert `sum(p.numel() for p in model.parameters()) == 26976` checks this count.

Official GPT-2 124M uses $V = 50257$, $C = 768$, $T_{\text{ctx}} = 1024$, $N = 12$. The same formula gives $124{,}439{,}808$ parameters with tying. Without tying, a separate `lm_head` would add $VC = 50257 \times 768 = 38{,}597{,}376$ parameters.

### Autoregressive sampling and temperature scaling (`generate`)

At generation time, the model feeds the most recent `context_length` tokens (`window = tokens[:, -model.context_length :]`), takes only the last position's logits $z \in \mathbb{R}^{V}$, divides by temperature $T_{\text{temp}} > 0$, applies softmax, and samples the next token ID from the resulting categorical distribution:

$$
P(w_{i}) = \dfrac{\exp(z_{i} / T_{\text{temp}})}{\sum_{j=1}^{V} \exp(z_{j} / T_{\text{temp}})}
$$

Dividing by $T_{\text{temp}}$ stretches or shrinks the gaps between logits without ever changing which token has the highest score (`argmax`). Consider three candidate characters with raw scores $z = [4.0, 2.0, 0.0]$:

| Temperature ($T_{\text{temp}}$) | Scaled logits ($z / T_{\text{temp}}$) | Softmax probabilities | Sampling effect |
| --- | --- | --- | --- |
| $0.5$ | `[8.0, 4.0, 0.0]` | `[98.2%, 1.8%, 0.03%]` | Gaps double: top choice dominates, cleaner and more repetitive |
| $1.0$ | `[4.0, 2.0, 0.0]` | `[86.7%, 11.7%, 1.6%]` | Raw learned probabilities unchanged |
| $2.0$ | `[2.0, 1.0, 0.0]` | `[66.5%, 24.5%, 9.0%]` | Gaps shrink: lower-ranked tokens get sampled more often |

In `generate()`, `probs = (logits / temperature).softmax(dim=-1)` computes $P$, `torch.multinomial(probs, num_samples=1)` rolls the dice, and `if stop_char is not None and next_char == stop_char: break` stops cleanly at the end of a line.

**Top-k sampling** keeps only the $k$ highest logits and sets the rest to $-\infty$ before softmax, so the probability mass is renormalized over those $k$ tokens. Using the same scores $z = [4.0, 2.0, 0.0]$ and $k = 2$, the third candidate is dropped and the first two become:

$$
P = \left[\dfrac{e^{4}}{e^{4}+e^{2}},\ \dfrac{e^{2}}{e^{4}+e^{2}},\ 0\right] \approx [0.881,\ 0.119,\ 0]
$$

`top_k=1` leaves a single finite logit, so sampling is identical to greedy `argmax`. In `generate()`, `greedy=True` selects `logits.argmax`, and a `top_k` argument runs `top_k_filter` before the softmax.

Each generation step currently feeds the whole growing prefix back through the model and keeps only the last position's logits. That recomputes attention over tokens that have already been processed. A later KV cache stores the previous keys and values so those prefixes are not rebuilt from scratch.

---

## 3. Architecture diagram

### Post-LN versus Pre-LN

The original Transformer uses Post-LN: it normalizes after adding the sublayer back onto $x$. GPT-2 uses Pre-LN: it normalizes before the sublayer and leaves the residual highway itself unnormalized. Because those unnormalized additions accumulate across layers, GPT-2 applies one final LayerNorm after the stack, just before the vocabulary logits.

```mermaid
flowchart LR
    subgraph PostLN["Post-LN (original Transformer)"]
        p_x["x"] --> p_sub["sublayer(x)"]
        p_x --> p_add["Residual add"]
        p_sub --> p_add
        p_add --> p_ln["LayerNorm(x + sublayer(x))"]
    end

    subgraph PreLN["Pre-LN (GPT-2)"]
        r_x["x"] --> r_ln["LayerNorm(x)"]
        r_ln --> r_sub["sublayer"]
        r_x --> r_add["Residual add: x + sublayer"]
        r_sub --> r_add
    end
```

Memory aid: Post-LN normalizes after adding; Pre-LN normalizes before processing.

### Full GPT-2 data flow

```mermaid
flowchart TD
    raw["Raw text: I love China, and I love Canada."] --> prep["prepare_data: char vocab (V=15) and 90/10 split"]
    prep --> ids["tokens: shape (batch, length)"]
    ids --> emb["token_embeddings[tokens] + positional_embeddings[positions]"]
    emb --> stack["transformer_blocks: N x TransformerBlock"]

    subgraph Block["Inside each TransformerBlock (Pre-LN)"]
        b_in["x"] --> ln1["LayerNorm (gamma1, beta1)"]
        ln1 --> attn["masked_causal_attention (lower-triangular mask)"]
        b_in --> add1["Residual add: x + attn_out"]
        attn --> add1
        add1 --> ln2["LayerNorm (gamma2, beta2)"]
        ln2 --> ffn["feed_forward (w1, tanh GELU, w2)"]
        add1 --> add2["Residual add: h + ffn_out"]
        ffn --> add2
    end

    stack --> lnf["Final LayerNorm (gamma_final, beta_final)"]
    lnf --> tied["Weight-tied output: x @ token_embeddings.T"]
    tied --> logits["logits: shape (batch, length, 15)"]
    logits --> train["Train: batch_loss with 1-step shifted targets y"]
    logits --> gen["Generate: last-step logits / temperature -> softmax -> multinomial -> append"]
```

---

## 4. Runnable PyTorch example

Copy this standalone script into a Python file and run it with PyTorch installed. It implements the GPT-2 architecture from scratch (Pre-LN blocks, learned positions, weight tying, and attention biases). Dropout and the residual-projection scaled init ($0.02 / \sqrt{2N}$) are left for the training-tricks note (17). The script trains on the running example `"I love China, and I love Canada.\n"` for 300 steps on CPU in a few seconds, verifies the random-init loss baseline ($\ln(15) \approx 2.71$), verifies zero causal leakage when editing the last token, checks that causal attention disambiguates `"\nI love"` versus `"and I love"`, confirms that temperature sharpens or flattens probabilities without flipping the top token, and checks that `top_k=1` sampling matches greedy `argmax`. After training, `estimate_loss` reports average train and val loss. The val split is the same repeated sentence, so a low val loss shows that the wiring works, not that the model generalizes. A real train/val setup on tiny Shakespeare is left for note 16.

```python
import math

import torch
from torch import nn
from torch.nn import functional as F


def LayerNorm(x, gamma, beta, eps=1e-5):
    """Normalize each token vector across its feature dimension."""
    mean = x.mean(dim=-1, keepdim=True)  # Per-token mean across d_model
    variance = (x - mean).square().mean(dim=-1, keepdim=True)  # Per-token variance
    normalized = (x - mean) * torch.rsqrt(variance + eps)  # Standardize to zero mean and unit variance
    return gamma * normalized + beta  # Apply learnable scale and shift


def masked_causal_attention(x, w_q, b_q, w_k, b_k, w_v, b_v, w_o, b_o, num_heads, mask):
    """Run causal multi-head self-attention where each token sees only past and self."""
    batch, length, d_model = x.shape  # Unpack tensor dimensions
    head_dim = d_model // num_heads  # Width of each attention head

    # Project x into Q, K, V and reshape to (batch, num_heads, length, head_dim)
    q = (x @ w_q + b_q).view(batch, length, num_heads, head_dim).transpose(1, 2)  # Queries
    k = (x @ w_k + b_k).view(batch, length, num_heads, head_dim).transpose(1, 2)  # Keys
    v = (x @ w_v + b_v).view(batch, length, num_heads, head_dim).transpose(1, 2)  # Values

    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)  # Scaled dot-product scores
    masked_scores = scores.masked_fill(~mask, float("-inf"))  # Block future columns (j > i)
    weights = masked_scores.softmax(dim=-1)  # Convert allowed scores into attention weights
    attended = (weights @ v).transpose(1, 2).contiguous().view(batch, length, d_model)  # Merge heads
    return attended @ w_o + b_o  # Project merged heads back to d_model


def feed_forward(x, w1, b1, w2, b2):
    """Expand each token vector to d_ff, apply GPT-2 tanh GELU, and project back."""
    hidden = F.gelu(x @ w1 + b1, approximate="tanh")  # Non-linear expansion to d_ff
    return hidden @ w2 + b2  # Linear projection back to d_model


class TransformerBlock(nn.Module):
    """Single GPT-2 decoder block using Pre-LN and residual connections."""

    def __init__(self, d_model, num_heads, d_ff):
        """Initialize attention, feed-forward, and Pre-LN parameters."""
        super().__init__()
        self.num_heads = num_heads  # Store head count for attention reshape
        self.w_q = nn.Parameter(torch.randn(d_model, d_model) * 0.02)  # Query projection
        self.b_q = nn.Parameter(torch.zeros(d_model))  # Query bias
        self.w_k = nn.Parameter(torch.randn(d_model, d_model) * 0.02)  # Key projection
        self.b_k = nn.Parameter(torch.zeros(d_model))  # Key bias
        self.w_v = nn.Parameter(torch.randn(d_model, d_model) * 0.02)  # Value projection
        self.b_v = nn.Parameter(torch.zeros(d_model))  # Value bias
        self.w_o = nn.Parameter(torch.randn(d_model, d_model) * 0.02)  # Output projection
        self.b_o = nn.Parameter(torch.zeros(d_model))  # Output bias
        self.w1 = nn.Parameter(torch.randn(d_model, d_ff) * 0.02)  # FFN first weight
        self.b1 = nn.Parameter(torch.zeros(d_ff))  # FFN first bias
        self.w2 = nn.Parameter(torch.randn(d_ff, d_model) * 0.02)  # FFN second weight
        self.b2 = nn.Parameter(torch.zeros(d_model))  # FFN second bias
        self.gamma1 = nn.Parameter(torch.ones(d_model))  # Pre-LN 1 scale
        self.beta1 = nn.Parameter(torch.zeros(d_model))  # Pre-LN 1 shift
        self.gamma2 = nn.Parameter(torch.ones(d_model))  # Pre-LN 2 scale
        self.beta2 = nn.Parameter(torch.zeros(d_model))  # Pre-LN 2 shift

    def forward(self, x, mask):
        """Apply Pre-LN causal attention and Pre-LN feed-forward with residuals."""
        norm_attn = LayerNorm(x, self.gamma1, self.beta1)  # Normalize before attention
        x = x + masked_causal_attention(
            norm_attn,
            self.w_q, self.b_q, self.w_k, self.b_k, self.w_v, self.b_v, self.w_o, self.b_o,
            self.num_heads,
            mask,
        )  # Add attention output to the unnormalized residual highway
        norm_ffn = LayerNorm(x, self.gamma2, self.beta2)  # Normalize before FFN
        return x + feed_forward(norm_ffn, self.w1, self.b1, self.w2, self.b2)  # Residual add


class GPT2(nn.Module):
    """Decoder-only Transformer with learned positions, final LayerNorm, and weight tying."""

    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, context_length):
        """Build token/position tables, stacked Pre-LN blocks, and final LayerNorm."""
        super().__init__()
        self.context_length = context_length  # Maximum tokens the model can read at once
        self.token_embeddings = nn.Parameter(
            torch.randn(vocab_size, d_model) * 0.02
        )  # Shared lookup table and output projection weights
        self.positional_embeddings = nn.Parameter(
            torch.randn(context_length, d_model) * 0.02
        )  # Learned position vectors for indices 0..context_length-1
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff) for _ in range(num_layers)]
        )  # Stack of identical decoder-only blocks
        self.gamma_final = nn.Parameter(torch.ones(d_model))  # Final LayerNorm scale
        self.beta_final = nn.Parameter(torch.zeros(d_model))  # Final LayerNorm shift

    def forward(self, tokens):
        """Map token IDs of shape (batch, length) to next-token logits (batch, length, vocab)."""
        length = tokens.size(1)  # Current sequence length T
        positions = torch.arange(length, device=tokens.device)  # Position indices [0, ..., T-1]
        x = self.token_embeddings[tokens] + self.positional_embeddings[positions]  # Input vectors
        mask = torch.ones(length, length, dtype=torch.bool, device=tokens.device).tril()  # Causal mask
        for block in self.transformer_blocks:
            x = block(x, mask)  # Refine token representations through each layer
        x = LayerNorm(x, self.gamma_final, self.beta_final)  # Normalize accumulated residual stream
        return x @ self.token_embeddings.T  # Weight-tied projection to vocabulary logits


def prepare_data(text, context_length):
    """Encode characters into integer IDs and create a 90/10 train/val split."""
    chars = sorted(set(text))  # Sorted list of unique characters (vocabulary)
    stoi = {char: index for index, char in enumerate(chars)}  # Character -> token ID map
    data = torch.tensor([stoi[char] for char in text], dtype=torch.long)  # Full token stream
    boundary = int(0.9 * len(data))  # 90% split boundary
    train, val = data[:boundary], data[boundary:]  # Contiguous train and validation streams
    if min(len(train), len(val)) < context_length + 1:
        raise ValueError("Each split needs at least context_length + 1 characters")
    return chars, stoi, train, val


def get_batch(data, batch_size, context_length, generator):
    """Sample random windows x and 1-step shifted next-character targets y."""
    starts = torch.randint(len(data) - context_length, (batch_size,), generator=generator)  # Window starts
    offsets = torch.arange(context_length)  # Offsets 0..context_length-1
    indices = starts[:, None] + offsets  # Matrix of token indices (batch_size, context_length)
    return data[indices], data[indices + 1]  # Inputs x and 1-step shifted targets y


def batch_loss(model, x, y):
    """Compute cross-entropy loss across every position in the batch."""
    logits = model(x)  # Shape (batch_size, context_length, vocab_size)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))  # Flatten to 2D/1D


@torch.no_grad()
def estimate_loss(model, data, batch_size, context_length, generator, eval_iters=20):
    """Average train or val loss over a few batches in eval mode, without gradients."""
    was_training = model.training  # Save original train/eval mode
    model.eval()  # Disable training-time behavior
    try:
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, context_length, generator)  # Fresh windows
            losses.append(batch_loss(model, x, y).item())  # Scalar cross-entropy
        return sum(losses) / len(losses)  # Mean over the evaluation batches
    finally:
        model.train(was_training)  # Restore original mode


def top_k_filter(logits, k):
    """Keep the k largest logits and set the rest to -inf so softmax ignores them."""
    values, _ = torch.topk(logits, k, dim=-1)  # k-th largest value along the vocab axis
    return logits.masked_fill(logits < values[..., [-1]], float("-inf"))  # Drop the long tail


@torch.no_grad()
def generate(
    model,
    prompt_text,
    stoi,
    chars,
    max_new_tokens,
    temperature=0.5,
    top_k=None,
    greedy=False,
    stop_char="\n",
):
    """Autoregressively sample next characters using greedy decoding or temperature and top-k."""
    was_training = model.training  # Save original train/eval mode
    model.eval()  # Switch to evaluation mode
    try:
        tokens = torch.tensor([[stoi[char] for char in prompt_text]], dtype=torch.long)  # Shape (1, T_prompt)
        for _ in range(max_new_tokens):
            window = tokens[:, -model.context_length :]  # Keep at most context_length recent tokens
            logits = model(window)[:, -1, :]  # Take logits for the last position only
            if greedy:
                next_token = logits.argmax(dim=-1, keepdim=True)  # Always pick the highest-scoring token
            else:
                logits = logits / temperature  # Apply temperature scaling
                if top_k is not None:
                    logits = top_k_filter(logits, top_k)  # Keep only the top-k logits
                probs = logits.softmax(dim=-1)  # Convert filtered logits into probabilities
                next_token = torch.multinomial(probs, num_samples=1)  # Sample one token ID
            next_char = chars[next_token[0, 0].item()]  # Decode token ID back to a character
            if stop_char is not None and next_char == stop_char:
                break  # Stop cleanly at the sentence boundary
            tokens = torch.cat((tokens, next_token), dim=1)  # Append token for the next step
        return "".join(chars[index] for index in tokens[0].tolist())
    finally:
        model.train(was_training)  # Restore original mode


def main():
    """Train a tiny GPT-2 on a repeated sentence and verify causal attention and generation."""
    torch.manual_seed(42)  # Fix random seed for reproducible weights and sampling
    corpus = "I love China, and I love Canada.\n" * 20  # 660 chars total (15 unique chars)
    context_length, batch_size = 32, 8  # Small window and batch for fast CPU demo

    chars, stoi, train, val = prepare_data(corpus, context_length)  # Build vocab and splits
    d_model, num_layers = 32, 2  # C and N used in the parameter-count formulas
    model = GPT2(
        vocab_size=len(chars),
        d_model=d_model,
        num_heads=4,
        d_ff=4 * d_model,
        num_layers=num_layers,
        context_length=context_length,
    )
    n_params = sum(p.numel() for p in model.parameters())  # Tied output head is counted once
    block_params = 12 * d_model * d_model + 13 * d_model  # Official GPT-2 block: 12C^2 + 13C
    expected_params = (
        len(chars) * d_model
        + context_length * d_model
        + num_layers * block_params
        + 2 * d_model
    )  # VC + T_ctx C + N(12C^2 + 13C) + 2C
    assert block_params == 12704
    assert n_params == expected_params == 26976
    gpt2_tied = 50257 * 768 + 1024 * 768 + 12 * (12 * 768 * 768 + 13 * 768) + 2 * 768
    assert gpt2_tied == 124_439_808  # Official 124M count with weight tying
    assert 50257 * 768 == 38_597_376  # Parameters saved by tying wte and lm_head

    # Hand-calc check: top-k=2 on z = [4, 2, 0] renormalizes to about [0.881, 0.119, 0]
    z = torch.tensor([[4.0, 2.0, 0.0]])
    p_top2 = top_k_filter(z, 2).softmax(dim=-1)
    assert torch.allclose(p_top2, torch.tensor([[0.881, 0.119, 0.0]]), atol=1e-3)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)  # Optimizer for weight updates
    train_rng = torch.Generator().manual_seed(42)  # Deterministic batch sampler

    # Check 1: Untrained loss should start near ln(vocab_size) = ln(15) ~ 2.71
    x0, y0 = get_batch(train, batch_size, context_length, train_rng)  # Initial batch
    initial_loss = batch_loss(model, x0, y0).item()  # Untrained cross-entropy loss
    expected_random_loss = math.log(len(chars))  # Theoretical uniform-guess loss ln(V)
    assert abs(initial_loss - expected_random_loss) < 0.1, (
        f"Initial loss {initial_loss:.4f} is far from ln(V)={expected_random_loss:.4f}"
    )

    # Check 2: Causal masking guarantees editing the last token never changes earlier logits
    probe_a = torch.tensor([[stoi[c] for c in "I love C"]], dtype=torch.long)  # Ends with 'C'
    probe_b = torch.tensor([[stoi[c] for c in "I love ."]], dtype=torch.long)  # Ends with '.'
    with torch.no_grad():
        logits_a = model(probe_a)  # Logits for probe A
        logits_b = model(probe_b)  # Logits for probe B
    max_prefix_diff = (logits_a[:, :-1, :] - logits_b[:, :-1, :]).abs().max().item()  # Compare prefix only
    assert max_prefix_diff < 1e-6, f"Causal leak detected: {max_prefix_diff}"

    # Train for 300 steps on shifted next-character windows
    for step in range(1, 301):
        x, y = get_batch(train, batch_size, context_length, train_rng)  # Sample shifted pairs
        optimizer.zero_grad(set_to_none=True)  # Clear old gradients
        loss = batch_loss(model, x, y)  # Forward pass and cross-entropy loss
        loss.backward()  # Backpropagate gradients through all blocks
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # Clip gradient norm for stability
        optimizer.step()  # Update parameters

    final_loss = loss.item()  # Final training loss after 300 steps
    assert final_loss < 0.05, f"Expected near-zero loss, got {final_loss:.4f}"

    # Average train/val loss. Val is the same repeated sentence, so this checks wiring, not generalization.
    train_eval_rng = torch.Generator().manual_seed(0)
    val_eval_rng = torch.Generator().manual_seed(1)
    train_loss = estimate_loss(model, train, batch_size, context_length, train_eval_rng)
    val_loss = estimate_loss(model, val, batch_size, context_length, val_eval_rng)

    # Check 3: Prompt disambiguation via causal self-attention
    out_china = generate(model, "\nI love", stoi, chars, max_new_tokens=40, temperature=0.5).lstrip("\n")
    out_canada = generate(model, "and I love", stoi, chars, max_new_tokens=40, temperature=0.5)
    assert out_china == "I love China, and I love Canada.", f"Unexpected output: {out_china}"
    assert out_canada == "and I love Canada.", f"Unexpected output: {out_canada}"

    # Check 3b: top-k=1 sampling is identical to greedy argmax
    out_greedy = generate(model, "\nI love", stoi, chars, max_new_tokens=40, greedy=True).lstrip("\n")
    out_top1 = generate(model, "\nI love", stoi, chars, max_new_tokens=40, top_k=1).lstrip("\n")
    assert out_greedy == out_top1 == "I love China, and I love Canada."

    # Check 4: Temperature changes probability sharpness without changing the top token
    with torch.no_grad():
        sample_logits = model(torch.tensor([[stoi[c] for c in "and I love C"]], dtype=torch.long))[:, -1, :]
    probs_low = (sample_logits / 0.5).softmax(dim=-1)[0]  # Sharper distribution (T=0.5)
    probs_high = (sample_logits / 2.0).softmax(dim=-1)[0]  # Flatter distribution (T=2.0)
    assert probs_low.argmax() == probs_high.argmax() == stoi["a"]
    assert probs_low[stoi["a"]] > probs_high[stoi["a"]]

    print(f"Vocab size: {len(chars)} (ln(V) = {expected_random_loss:.4f})")
    print(f"Initial loss: {initial_loss:.4f}")
    print(f"Parameters: {n_params} (block = {block_params})")
    print(f"Max prefix diff after editing last token: {max_prefix_diff:.1e}")
    print(f"Final loss (step 300): {final_loss:.4f}")
    print(f"Train loss: {train_loss:.4f}, val loss: {val_loss:.4f}")
    print(f"Prompt '\\nI love'   -> {out_china}")
    print(f"Prompt 'and I love' -> {out_canada}")
    print(f"Greedy matches top-k=1: {out_greedy}")
    print(
        f"P('a' | 'and I love C'): T=0.5 -> {probs_low[stoi['a']]:.4f}, "
        f"T=2.0 -> {probs_high[stoi['a']]:.4f}"
    )
    print(f"top-k=2 on z=[4, 2, 0]: {p_top2[0, 0].item():.3f}, {p_top2[0, 1].item():.3f}, {p_top2[0, 2].item():.3f}")


if __name__ == "__main__":
    main()
```

Expected output (the exact loss and the T=2.0 probability can vary slightly across hardware):

```text
Vocab size: 15 (ln(V) = 2.7081)
Initial loss: 2.7261
Parameters: 26976 (block = 12704)
Max prefix diff after editing last token: 0.0e+00
Final loss (step 300): 0.0351
Train loss: 0.0385, val loss: 0.0363
Prompt '\nI love'   -> I love China, and I love Canada.
Prompt 'and I love' -> and I love Canada.
Greedy matches top-k=1: I love China, and I love Canada.
P('a' | 'and I love C'): T=0.5 -> 1.0000, T=2.0 -> 0.8231
top-k=2 on z=[4, 2, 0]: 0.881, 0.119, 0.000
```

---

## 5. Review checklist

1. GPT-2 is a decoder-only stack: there is no encoder and no cross-attention.
2. Each block is Pre-LN: $x + \text{sublayer}(\text{LayerNorm}(x))$. The residual highway itself is not normalized.
3. Because that highway accumulates unnormalized additions, a final LayerNorm (`ln_f`) is applied before the vocabulary logits.
4. Positional embeddings are a learned lookup table, not fixed sine and cosine waves.
5. The feed-forward layer uses the tanh approximation of GELU, not ReLU.
6. Weight tying reuses `token_embeddings` as the output head, so that matrix is counted once.
7. Official GPT-2 attention has biases $b_Q, b_K, b_V, b_O$, which makes one block $12C^{2} + 13C$ parameters (12704 when $C = 32$).
8. An untrained model should have loss close to $\ln(V)$. A large gap usually means the initialization or the logit path is wrong.
9. Training uses 1-step shifted targets ($y_t = x_{t+1}$) and scores every position in the window in parallel.
10. Greedy decoding always picks $\arg\max$; temperature rescales logits before softmax; top-k keeps only $k$ tokens and renormalizes. `top_k=1` matches greedy.
11. Recomputing the whole prefix at every generation step is the cost a later KV cache avoids.
12. Dropout and the residual-projection scaled init ($0.02 / \sqrt{2N}$) are official GPT-2 details left for note 17.

**Remember:** Pre-LN keeps a clean residual path; `ln_f` and the tied output head turn the last hidden states into next-token probabilities.
