# Original Transformer (Attention Is All You Need)

## 1. Concepts

The **original Transformer** (Vaswani et al., 2017) is an **encoder-decoder** sequence-to-sequence architecture built entirely from attention and feed-forward layers, without recurrence or convolution.

Trace the translation example `"wo ai Zhongguo"` to `"I love China"` across the four main stages of the model:

| Stage | Input | What happens | Output |
| --- | --- | --- | --- |
| **Input and positional embedding (`embed`)** | Token IDs for `"wo ai Zhongguo"` or `"<BOS> I love China"` | Looks up each token vector, scales it by $\sqrt{d_{\text{model}}}$, adds sinusoidal position waves, and applies dropout | Vector sequence of shape `(batch, seq_len, d_model)` |
| **Encoder stack (`encode`)** | Source vectors of shape `(1, 3, 32)` | Passes through 6 `EncoderBlock` layers where every source word reads all source words via bidirectional self-attention and a feed-forward network | Contextualized source `memory` of shape `(1, 3, 32)` |
| **Decoder stack (`decode`)** | Target prefix vectors of shape `(1, seq_len, 32)` and `memory` | Passes through 6 `DecoderBlock` layers: masked self-attention reads past target tokens, cross-attention reads encoder `memory`, and a feed-forward network transforms each position | Contextualized target vectors of shape `(1, seq_len, 32)` |
| **Output projection and softmax** | Final decoder vectors of shape `(1, seq_len, 32)` | Multiplies by the transposed shared embedding matrix `self.embedding.weight.T` to score every vocabulary token | Vocabulary `logits` of shape `(1, seq_len, 9)` |

Two design choices make the full architecture work smoothly during training and generation:

1. **Teacher forcing with shifted targets during training.** All four target positions (`<BOS>`, `I`, `love`, `China`) enter the decoder together in one forward pass, while `labels` (`I`, `love`, `China`, `<EOS>`) shift left by one step. Because `masked_multi_head_attention` hides future columns, position `love` can attend to `<BOS>`, `I`, and `love` when predicting `China`, without ever peeking at `China`.
2. **Autoregressive loop during inference.** At generation time, the decoder has no ground-truth target sentence. The encoder runs **once** on `source_ids` to produce `memory`, and the decoder starts from `prefix = [<BOS>]`, predicts the highest-scoring next token at the last position `[:, -1]`, appends it to `prefix`, and repeats until `<EOS>`.

Two important notes apply to the toy training run in this note:
- `weight(in_dim, out_dim)` creates a learnable parameter matrix initialized from a normal distribution scaled by $`1 / \sqrt{\text{in\_dim}}`$.
- `nn.init.normal_(self.embedding.weight, mean=0.0, std=d_model ** -0.5)` starts the shared embedding matrix small so the tied output logits stay well scaled. Multiplying by $\sqrt{d_{\text{model}}}$ in `embed` then brings token vectors back to roughly unit scale, comparable to PE in $[-1, 1]$.
- Training on a single `"wo ai Zhongguo"` to `"I love China"` pair tests pipeline wiring, causal masking, and memorization; real translation requires a large corpus and separate validation data to measure generalization. A quick way to check generalization is to train the reverse-sequence task from the 12 plan (`Study_Plan/2026-11-29_12_Encoder_Decoder.md`) and evaluate it on sequences the model never saw.

---

## 2. From the formulas to the code

### Scaled embeddings and sinusoidal positional encoding (`embed`)

A token embedding lookup returns vectors of dimension $d_{\text{model}}$ (set to $32$ in the example). With weight tying, the same matrix is also used as the output projection, so `Transformer.__init__` initializes `self.embedding.weight` from $\mathcal{N}(0, d_{\text{model}}^{-0.5})$. That small standard deviation keeps the tied output logits well scaled. The default `nn.Embedding` init is $\mathcal{N}(0, 1)$; multiplying those unscaled vectors by $\sqrt{d_{\text{model}}} \approx 5.7$ would make token embeddings much larger than the positional waves, which never go outside $[-1, 1]$. Starting small and then multiplying by $\sqrt{d_{\text{model}}}$ brings token vectors back to roughly unit scale, comparable to $PE$:

```math
X_{0} = \text{Dropout}\!\left(E_{\text{tok}}(\text{ids})\sqrt{d_{\text{model}}} + PE\right)
```

For token position $p$ and feature index $2k$ or $2k+1$, the deterministic sinusoidal positional encoding $PE$ uses paired sine and cosine frequencies:

```math
PE(p, 2k) = \sin\!\left(\dfrac{p}{10000^{2k / d_{\text{model}}}}\right),
\qquad
PE(p, 2k+1) = \cos\!\left(\dfrac{p}{10000^{2k / d_{\text{model}}}}\right)
```

In `Transformer.embed(ids)`, `i = torch.arange(0, self.d_model, 2)` supplies the $2k$ exponents, `pe[:, 0::2]` stores sine values, and `pe[:, 1::2]` stores cosine values.

### Multi-head attention (`attention`)

Every attention call projects inputs into queries $Q$, keys $K$, and values $V$, splits the $d_{\text{model}}$ width across $`H = \text{num\_heads}`$ heads of width $d_{\text{head}} = d_{\text{model}} / H$ (`32 / 4 = 8`), and runs scaled dot-product attention per head:

```math
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\dfrac{QK^{T}}{\sqrt{d_{\text{head}}}} + M\right)V
```

Each of the three attention wrappers in the model differs only in where $Q$, $K$, $V$ come from and whether $M$ masks future positions or padded keys:

| Helper function | Queries ($Q$) | Keys and values ($K, V$) | Mask $M_{ij}$ |
| --- | --- | --- | --- |
| `multi_head_attention` | Encoder state $X W_{Q}$ | Encoder state $X W_{K}, X W_{V}$ | $-\infty$ on padded source keys, else $0$ (bidirectional) |
| `masked_multi_head_attention` | Decoder state $X W_{Q}$ | Decoder state $X W_{K}, X W_{V}$ | $-\infty$ if $j > i$ or the target key is PAD, else $0$ |
| `cross_attention` | Decoder state $X W_{Q}$ | Encoder `memory` $E W_{K}, E W_{V}$ | $-\infty$ on padded source keys, else $0$ (all real source tokens visible) |

After weighting $V$, the heads are reshaped back to `(batch, seq_len, d_model)` and multiplied by $W_{O}$.

### Padding mask (`key_padding_mask`)

Batches of sentences with different lengths are padded to a shared length with a `<PAD>` token (id `8` in the toy vocab, appended so earlier token ids stay the same). The padding mask has shape `(batch, key_len)` and is `True` on PAD positions. In `attention`, it is applied with `masked_fill(-inf)` to **key columns only**, so no query can attend to a padded key. It does not mask query rows: a padded query still produces an output vector, and `cross_entropy(..., ignore_index=pad_id)` drops those positions from the loss. When a causal mask is also present, the two masks combine by OR: a key is blocked if it is in the future, or if it is PAD, or both.

### Residual connection, layer normalization, and FFN

Every sublayer inside `EncoderBlock` and `DecoderBlock` wraps its output in **Add & Norm** (`residual_connection_and_layer_norm`):

$$
\text{LayerNorm}(x + \text{Dropout}(\text{Sublayer}(x)))
= \gamma \odot \dfrac{u - \mu(u)}{\sqrt{\sigma^{2}(u) + \epsilon}} + \beta,
\qquad
u = x + \text{Dropout}(\text{Sublayer}(x))
$$

Here $\mu(u)$ and $\sigma^{2}(u)$ are computed across the last axis (`dim=-1`) for each token independently, and $\gamma, \beta$ are learnable per-feature vectors.

Each block finishes with a position-wise two-layer **feed-forward network** (`feed_forward_network`) that expands from $d_{\text{model}} = 32$ to $d_{\text{ff}} = 64$ and projects back to $32$:

$$
\text{FFN}(x) = \max(0, xW_{1} + b_{1})W_{2} + b_{2}
$$

### Weight-tied output logits and label-smoothed loss

In `Transformer.decode()`, the final decoder vectors $X_{\text{dec}}$ of shape `(1, seq_len, 32)` are projected onto the vocabulary by reusing `self.embedding.weight` (shape `(9, 32)`):

$$
\text{logits} = X_{\text{dec}} W_{\text{emb}}^{T}
$$

During training, `F.cross_entropy(logits.flatten(0, 1), labels.flatten(), label_smoothing=0.1, ignore_index=pad_id)` flattens batch and sequence steps into `(4, 9)` predictions against `(4,)` target IDs, encouraging the model to place high probability on the right next token without forcing infinite confidence. Padded label positions, if present, are ignored.

---

## 3. Architecture diagram

```mermaid
flowchart TD
    src["source_ids: wo ai Zhongguo (1, 3)"] --> emb_src["embed(source_ids): scaled + sinusoidal PE"]
    emb_src --> enc_stack["Encoder: 6 x EncoderBlock"]

    subgraph EncoderBlock["Inside each EncoderBlock"]
        e_in["x"] --> e_mha["multi_head_attention (Q=K=V=x)"]
        e_in -->|Residual| e_norm1["residual_connection_and_layer_norm"]
        e_mha --> e_norm1
        e_norm1 --> e_ffn["feed_forward_network"]
        e_norm1 -->|Residual| e_norm2["residual_connection_and_layer_norm"]
        e_ffn --> e_norm2
    end

    enc_stack --> mem["memory: final encoder output (1, 3, 32)"]

    tgt["target_ids: BOS I love China (1, 4)"] --> emb_tgt["embed(target_ids): scaled + sinusoidal PE"]
    emb_tgt --> dec_stack["Decoder: 6 x DecoderBlock"]
    mem -->|Keys and values in every layer| dec_stack

    subgraph DecoderBlock["Inside each DecoderBlock"]
        d_in["x"] --> d_mmha["masked_multi_head_attention (causal mask)"]
        d_in -->|Residual| d_norm1["residual_connection_and_layer_norm"]
        d_mmha --> d_norm1
        d_norm1 --> d_cross["cross_attention (Q=decoder, K/V=memory)"]
        mem -->|Encoder K and V| d_cross
        d_norm1 -->|Residual| d_norm2["residual_connection_and_layer_norm"]
        d_cross --> d_norm2
        d_norm2 --> d_ffn["feed_forward_network"]
        d_norm2 -->|Residual| d_norm3["residual_connection_and_layer_norm"]
        d_ffn --> d_norm3
    end

    dec_stack --> tied["Output projection: x @ self.embedding.weight.T"]
    tied --> logits["logits (1, 4, 9)"]
    logits --> loss["Train: cross_entropy with labels I love China EOS"]
    logits --> gen["Eval: argmax at last step -> next token"]
```

---

## 4. Runnable PyTorch example

Copy the code block into one Python file and run it with PyTorch installed. It defines every building block of the original Transformer, trains on `"wo ai Zhongguo"` -> `"I love China"` for 400 steps, asserts that the causal mask zeroes out future attention weights from `"love"` to `"China"`, checks that padded source keys get zero attention weight, and greedily generates the target sequence from `<BOS>`.

```python
import math

import torch
from torch import nn
from torch.nn import functional as F


def attention(q, k, v, w_o, num_heads, causal=False, key_padding_mask=None):
    """Compute multi-head attention with optional causal and padding masks."""
    batch_size, seq_length, d_model = q.shape
    head_dim = d_model // num_heads

    # Reshape projections into (batch, heads, tokens, head_dim)
    q = q.reshape(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
    k = k.reshape(batch_size, k.size(1), num_heads, head_dim).transpose(1, 2)
    v = v.reshape(batch_size, v.size(1), num_heads, head_dim).transpose(1, 2)

    # Scale dot products by sqrt(head_dim) so scores stay well-behaved
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)

    if causal:
        # Block future target keys (column > row) before softmax
        future_mask = torch.triu(
            torch.ones(seq_length, seq_length, dtype=torch.bool, device=q.device),
            diagonal=1,
        )
        scores = scores.masked_fill(future_mask, float("-inf"))

    if key_padding_mask is not None:
        # Block padded key columns (True = PAD); broadcast over heads and query rows
        scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))

    # Convert scores to attention weights and combine value vectors
    attn_weights = torch.softmax(scores, dim=-1)
    head_output = attn_weights @ v

    # Concatenate all heads and project back to d_model
    combined = head_output.transpose(1, 2).reshape(batch_size, seq_length, d_model)
    output = combined @ w_o
    return output, attn_weights


def multi_head_attention(x, w_q, w_k, w_v, w_o, num_heads, key_padding_mask=None):
    """Run unmasked self-attention for the encoder."""
    q = x @ w_q
    k = x @ w_k
    v = x @ w_v
    return attention(q, k, v, w_o, num_heads, causal=False, key_padding_mask=key_padding_mask)


def masked_multi_head_attention(x, w_q, w_k, w_v, w_o, num_heads, key_padding_mask=None):
    """Run causal self-attention for the decoder."""
    q = x @ w_q
    k = x @ w_k
    v = x @ w_v
    return attention(q, k, v, w_o, num_heads, causal=True, key_padding_mask=key_padding_mask)


def cross_attention(x, encoder_output, w_q, w_k, w_v, w_o, num_heads, key_padding_mask=None):
    """Let decoder queries attend to encoder key/value states."""
    q = x @ w_q
    k = encoder_output @ w_k
    v = encoder_output @ w_v
    return attention(q, k, v, w_o, num_heads, causal=False, key_padding_mask=key_padding_mask)


def residual_connection_and_layer_norm(x, sublayer_output, gamma, beta, eps=1e-5):
    """Apply residual addition followed by per-token layer normalization."""
    x = x + sublayer_output
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    normalized = (x - mean) / torch.sqrt(var + eps)
    return gamma * normalized + beta


def feed_forward_network(x, w1, b1, w2, b2):
    """Apply the position-wise two-layer ReLU feed-forward network."""
    return F.relu(x @ w1 + b1) @ w2 + b2


def weight(in_dim, out_dim):
    """Create a learnable weight matrix scaled by input width."""
    return nn.Parameter(torch.randn(in_dim, out_dim) / math.sqrt(in_dim))


class EncoderBlock(nn.Module):
    """One original Transformer encoder layer: self-attention + FFN."""

    def __init__(self, d_model=32, num_heads=4, d_ff=64, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.w_q = weight(d_model, d_model)
        self.w_k = weight(d_model, d_model)
        self.w_v = weight(d_model, d_model)
        self.w_o = weight(d_model, d_model)

        self.w1 = weight(d_model, d_ff)
        self.b1 = nn.Parameter(torch.zeros(d_ff))
        self.w2 = weight(d_ff, d_model)
        self.b2 = nn.Parameter(torch.zeros(d_model))

        self.gamma = nn.ParameterList([nn.Parameter(torch.ones(d_model)) for _ in range(2)])
        self.beta = nn.ParameterList([nn.Parameter(torch.zeros(d_model)) for _ in range(2)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        # Sublayer 1: bidirectional self-attention + Add & Norm
        attn_output, attn_weights = multi_head_attention(
            x, self.w_q, self.w_k, self.w_v, self.w_o, self.num_heads,
            key_padding_mask=key_padding_mask,
        )
        add_and_norm1 = residual_connection_and_layer_norm(
            x, self.dropout(attn_output), self.gamma[0], self.beta[0]
        )

        # Sublayer 2: position-wise FFN + Add & Norm
        ff_output = feed_forward_network(
            add_and_norm1, self.w1, self.b1, self.w2, self.b2
        )
        output = residual_connection_and_layer_norm(
            add_and_norm1, self.dropout(ff_output), self.gamma[1], self.beta[1]
        )
        return output, attn_weights


class DecoderBlock(nn.Module):
    """One original Transformer decoder layer: masked attention + cross-attention + FFN."""

    def __init__(self, d_model=32, num_heads=4, d_ff=64, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.w_q = nn.ParameterList([weight(d_model, d_model) for _ in range(2)])
        self.w_k = nn.ParameterList([weight(d_model, d_model) for _ in range(2)])
        self.w_v = nn.ParameterList([weight(d_model, d_model) for _ in range(2)])
        self.w_o = nn.ParameterList([weight(d_model, d_model) for _ in range(2)])

        self.w1 = weight(d_model, d_ff)
        self.b1 = nn.Parameter(torch.zeros(d_ff))
        self.w2 = weight(d_ff, d_model)
        self.b2 = nn.Parameter(torch.zeros(d_model))

        self.gamma = nn.ParameterList([nn.Parameter(torch.ones(d_model)) for _ in range(3)])
        self.beta = nn.ParameterList([nn.Parameter(torch.zeros(d_model)) for _ in range(3)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output, tgt_pad_mask=None, src_pad_mask=None):
        # Sublayer 1: masked self-attention + Add & Norm
        attn_output, weights = masked_multi_head_attention(
            x, self.w_q[0], self.w_k[0], self.w_v[0], self.w_o[0], self.num_heads,
            key_padding_mask=tgt_pad_mask,
        )
        add_and_norm1 = residual_connection_and_layer_norm(
            x, self.dropout(attn_output), self.gamma[0], self.beta[0]
        )

        # Sublayer 2: cross-attention to encoder memory + Add & Norm
        cross_output, cross_weights = cross_attention(
            add_and_norm1,
            encoder_output,
            self.w_q[1],
            self.w_k[1],
            self.w_v[1],
            self.w_o[1],
            self.num_heads,
            key_padding_mask=src_pad_mask,
        )
        add_and_norm2 = residual_connection_and_layer_norm(
            add_and_norm1, self.dropout(cross_output), self.gamma[1], self.beta[1]
        )

        # Sublayer 3: position-wise FFN + Add & Norm
        ff_output = feed_forward_network(
            add_and_norm2, self.w1, self.b1, self.w2, self.b2
        )
        add_and_norm3 = residual_connection_and_layer_norm(
            add_and_norm2, self.dropout(ff_output), self.gamma[2], self.beta[2]
        )
        return add_and_norm3, weights, cross_weights


class Transformer(nn.Module):
    """Encoder-decoder Transformer with shared embeddings and weight-tied output."""

    def __init__(self, vocab_size, d_model=32, num_heads=4, d_ff=64, num_layers=6, dropout=0.1, pad_id=None):
        super().__init__()
        self.d_model = d_model
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, d_model)
        # Small init so tied output logits stay well scaled; embed() multiplies by sqrt(d_model)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=d_model ** -0.5)
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(
            [EncoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.decoder = nn.ModuleList(
            [DecoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )

    def embed(self, ids):
        # Scale embeddings by sqrt(d_model) before adding sinusoidal positions
        seq_len = ids.size(1)
        x = self.embedding(ids) * math.sqrt(self.d_model)

        pos = torch.arange(seq_len, device=ids.device, dtype=torch.float).unsqueeze(1)
        i = torch.arange(0, self.d_model, 2, device=ids.device, dtype=torch.float)
        angle = pos / (10000 ** (i / self.d_model))

        pe = torch.zeros(seq_len, self.d_model, device=ids.device)
        pe[:, 0::2] = torch.sin(angle)
        pe[:, 1::2] = torch.cos(angle)
        return self.dropout(x + pe.unsqueeze(0))

    def encode(self, source_ids, return_weights=False):
        # Pass source embeddings through all N=6 encoder blocks
        x = self.embed(source_ids)
        src_pad_mask = (source_ids == self.pad_id) if self.pad_id is not None else None
        last_weights = None
        for block in self.encoder:
            x, last_weights = block(x, key_padding_mask=src_pad_mask)
        if return_weights:
            return x, last_weights
        return x

    def decode(self, target_ids, memory, return_weights=False, source_ids=None):
        # Pass target embeddings through all N=6 decoder blocks, then tie output projection
        x = self.embed(target_ids)
        tgt_pad_mask = (target_ids == self.pad_id) if self.pad_id is not None else None
        src_pad_mask = (source_ids == self.pad_id) if source_ids is not None and self.pad_id is not None else None
        last_weights = None
        last_cross_weights = None
        for block in self.decoder:
            x, last_weights, last_cross_weights = block(
                x, memory, tgt_pad_mask=tgt_pad_mask, src_pad_mask=src_pad_mask
            )
        logits = x @ self.embedding.weight.T
        if return_weights:
            return logits, last_weights, last_cross_weights
        return logits

    def forward(self, source_ids, target_ids):
        memory = self.encode(source_ids)
        return self.decode(target_ids, memory, source_ids=source_ids)


if __name__ == "__main__":
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = ["<BOS>", "<EOS>", "wo", "ai", "Zhongguo", "I", "love", "China", "<PAD>"]
    bos, eos, pad = 0, 1, 8

    # Source: "wo ai Zhongguo" -> Target: "<BOS> I love China <EOS>"
    source_ids = torch.tensor([[2, 3, 4]], device=device)
    target = torch.tensor([[bos, 5, 6, 7, eos]], device=device)
    target_ids, labels = target[:, :-1], target[:, 1:]

    model = Transformer(len(vocab), pad_id=pad).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for step in range(400):
        optimizer.zero_grad()
        logits = model(source_ids, target_ids)
        loss = F.cross_entropy(
            logits.flatten(0, 1), labels.flatten(), label_smoothing=0.1, ignore_index=pad
        )
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        memory = model.encode(source_ids)
        logits, weights, _ = model.decode(
            target_ids, memory, return_weights=True, source_ids=source_ids
        )

        # Verify causal mask blocks future target token "China" (col 3) from "love" (row 2)
        assert torch.all(weights[0, :, 2, 3] == 0)

        # Greedy autoregressive decoding from <BOS>
        prefix = torch.tensor([[bos]], device=device)
        for _ in range(10):
            next_id = model.decode(prefix, memory, source_ids=source_ids)[:, -1].argmax(dim=-1, keepdim=True)
            prefix = torch.cat([prefix, next_id], dim=1)
            if next_id.item() == eos:
                break

        # A shorter source padded with <PAD>: attention on the PAD key column must be 0
        padded_source = torch.tensor([[2, 3, pad], [2, 3, 4]], device=device)
        memory_pad, enc_weights = model.encode(padded_source, return_weights=True)
        padded_target = target_ids.expand(2, -1)
        _, _, cross_weights = model.decode(
            padded_target, memory_pad, return_weights=True, source_ids=padded_source
        )
        assert torch.all(enc_weights[0, :, :, 2] == 0)
        assert torch.all(cross_weights[0, :, :, 2] == 0)
        pad_col_enc = enc_weights[0, 0, 0, 2].item()
        pad_col_cross = cross_weights[0, 0, 0, 2].item()

    print("Encoder memory:", tuple(memory.shape))
    print("Training logits:", tuple(logits.shape))
    print("Masked weights:", weights[0, :, 2, 3].tolist())
    print("Final loss:", round(loss.item(), 4))
    print("Generated:", " ".join(vocab[idx] for idx in prefix[0].tolist()))
    print("Pad column weights:", pad_col_enc, pad_col_cross)
```

Expected output (exact loss can vary slightly across hardware):

```text
Encoder memory: (1, 3, 32)
Training logits: (1, 4, 9)
Masked weights: [0.0, 0.0, 0.0, 0.0]
Final loss: 0.4936
Generated: <BOS> I love China <EOS>
Pad column weights: 0.0 0.0
```
