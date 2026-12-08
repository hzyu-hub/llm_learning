# 18. Loading Official GPT-2 (124M) Weights

## 1. Concepts

In Lessons 13 to 17, you built a GPT-2 decoder from scratch and trained small character-level models on tiny corpora. Training a real 124M-parameter language model from scratch requires billions of tokens and large GPU budgets, so how can you be 100% certain that every detail of your hand-written architecture (normalization, causal masking, attention heads, GELU, and weight tying) matches OpenAI's real GPT-2?

The answer is a **weight-loading parity test**: download the official pretrained GPT-2 (124M) weights from Hugging Face (`openai-community/gpt2`), load every tensor into your own `GPT2` class, feed the exact same prompt into both models, and verify that their output logits and generated tokens match.

Think of building a Lego set. Someone else already assembled and tuned the official 124M-brick model. Your job is to disassemble their finished model into labeled parts, translate their part names and orientations into your own blueprint, snap every brick into place, and test whether both models produce the exact same result on the same input.

### Running Example

Across all four sections of this tutorial, we use one consistent running example:

- **Prompt:** `"Hello, I'm a language model,"`
- **GPT-2 BPE token IDs (8 tokens):** `[15496, 11, 314, 1101, 257, 3303, 2746, 11]`, corresponding to `['Hello', ',', ' I', "'m", ' a', ' language', ' model', ',']`
- **Precision and mode:** `torch.float64` with `.eval()`, `attn_implementation="eager"`, and `use_cache=False`
- **Parity targets:** parameter count equal to `124,439,808`, maximum absolute logit error below `1e-4`, and an exact token-for-token match across `20` greedily decoded continuation tokens

### What Is a Checkpoint and a `state_dict`?

A **checkpoint** is a saved snapshot of a model's learned numbers on disk.

- **Inference checkpoint (like Hugging Face's `model.safetensors`):** stores the `state_dict`, which is a Python dictionary mapping each parameter name (such as `"transformer.wte.weight"`) to its tensor of floating-point weights or biases. It does not store Python source code; you still need the model class definition to run it.
- **Training checkpoint (like Lesson 16's `.pt` file):** stores the model `state_dict` plus extra state needed to resume training, such as the optimizer `state_dict`, current step number, tokenizer metadata, and RNG states.

### Official GPT-2 (124M) Architecture Settings

Every structural setting in your custom model must match OpenAI's 124M configuration exactly:

| Setting | Value | Where it appears in `load_gpt2_weights.py` |
| --- | --- | --- |
| Vocabulary size ($V$) | `50,257` | `self.token_embedding` (`50257x768`) |
| Max context length ($T$) | `1,024` | `self.positional_embedding` (`1024x768`) |
| Embedding dimension ($C$) | `768` | `d_model = 768` |
| Decoder blocks ($N$) | `12` | `self.transformer_blocks` (12 instances) |
| Attention heads ($H$) | `12` | `num_heads = 12`, so `head_dim = 64` |
| Feed-forward width ($d_{\mathrm{ff}}$) | `3,072` | `4 * d_model = 3072` |
| LayerNorm epsilon ($\varepsilon$) | `1e-5` | `nn.LayerNorm(d_model, eps=1e-5)` |
| Activation function | Tanh GELU | `F.gelu(..., approximate="tanh")` |
| Weight tying | Shared `wte` and output head | `logits = x @ self.token_embedding.T` |
| Normalization order | Pre-LayerNorm | `ln1` before attention, `ln2` before FFN, `ln_f` at end |

### Three Key Differences Between Hugging Face GPT-2 and Custom Code

1. **`Conv1D` vs. `nn.Linear` vs. explicit `nn.Parameter` weights:**
   Hugging Face's GPT-2 uses a custom `Conv1D` layer inherited from OpenAI's original TensorFlow checkpoint layout. Despite its name, `Conv1D` is a plain linear projection that stores its weight with shape `(in_features, out_features)` and computes `x @ W + b`. PyTorch's `nn.Linear` stores weights transposed as `(out_features, in_features)` and computes `x @ W.T + b`. Because our custom `TransformerBlock` stores explicit `nn.Parameter` matrices of shape `(in_features, out_features)` and computes `normalized @ self.w_q + self.b_q`, we copy Hugging Face's four projection weights (`attn.c_attn`, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`) **directly without transposing**. If you instead wrote your model with `nn.Linear`, you would need to transpose those four matrices with `.T`.

2. **Packed QKV projection (`attn.c_attn`):**
   Hugging Face concatenates the Query, Key, and Value projections into one `768x2304` matrix (`block.attn.c_attn.weight`) and one `2304`-element bias vector (`block.attn.c_attn.bias`), ordered strictly as `[Q, K, V]`. Inside each `768`-wide slice, the `12` heads occupy contiguous `64`-column blocks. Splitting `c_attn.weight` with `.chunk(3, dim=1)` and `c_attn.bias` with `.chunk(3, dim=0)` turns 2 Hugging Face tensors per block into 6 custom tensors (`w_q`, `w_k`, `w_v`, `b_q`, `b_k`, `b_v`), increasing the tensor count from `148` to `196` while keeping the total parameter count identical.

3. **Buffers vs. parameters and strict loading:**
   Older Hugging Face GPT-2 checkpoints also include causal mask buffers (`attn.bias` and `attn.masked_bias`). Those are non-trainable buffers, not learned parameters, so they are excluded from parameter counts and from the weight map. Passing `strict=True` to `model.load_state_dict(mapped, strict=True)` guarantees that every custom parameter is filled with an exact shape match and rejects missing or unexpected keys immediately.

### Why `float64`, `eval()`, `eager`, `use_cache=False`, and Greedy Decoding?

- **`dtype=torch.float64` (`model.double()`):** In `float32`, minor differences in operation ordering (such as fused QKV matmul vs. three separate matmuls) accumulate rounding noise around `1e-5` to `1e-4`. Running both models in `float64` removes float32 rounding noise so a correct implementation reaches machine precision around `1e-13`, while any real architectural bug stands out immediately.
- **`.eval()` and `@torch.inference_mode()`:** Disables dropout randomness and turns off autograd graph construction for clean, deterministic, low-memory verification.
- **`attn_implementation="eager"` and `use_cache=False`:** Forces Hugging Face to run standard explicit attention math over the full sequence (matching our `q @ k.T / sqrt(head_dim)` plus softmax) rather than fused Flash/SDPA kernels or KV-cached incremental paths.
- **Greedy decoding (`argmax`):** Always picks the single highest-scoring next token with zero sampling randomness, making the 20-token generation check completely deterministic. Because greedy decoding always repeats high-probability phrases on smaller models like GPT-2 124M, it loops into `"I'm a language model. I'm a language model."`. That repetition is expected under `argmax` and is the exact reason Lesson 17 introduced temperature, `top-k`, and `top-p` sampling.

## 2. Math and Hand Calculations

### Conv1D vs. `nn.Linear` Orientation

Let the input vector be $x = [1, 2] \in \mathbb{R}^{1 \times 2}$ and let a Hugging Face `Conv1D` weight matrix have shape `(2, 3)` with zero bias:

```math
W_{\mathrm{conv}} = \begin{bmatrix} 1 & 0 & 2 \\ 0 & 1 & 3 \end{bmatrix}
```

`Conv1D` computes $y = x W_{\mathrm{conv}}$:

$$
y = [1 \cdot 1 + 2 \cdot 0, \quad 1 \cdot 0 + 2 \cdot 1, \quad 1 \cdot 2 + 2 \cdot 3] = [1, 2, 8]
$$

In `load_gpt2_weights.py`, `TransformerBlock.forward` computes `normalized @ self.w_q + self.b_q`, which uses the exact same right-multiplication $x W$. Therefore `self.w_q` takes the `(in_features, out_features)` matrix directly with no transpose.

By contrast, PyTorch's `nn.Linear(2, 3)` stores its weight as $W_{\mathrm{lin}} \in \mathbb{R}^{3 \times 2}$ and computes $y = x W_{\mathrm{lin}}^{\top}$. To match `Conv1D`, you must store the transpose $W_{\mathrm{lin}} = W_{\mathrm{conv}}^{\top}$:

```math
W_{\mathrm{lin}} = W_{\mathrm{conv}}^{\top} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 2 & 3 \end{bmatrix}, \qquad x W_{\mathrm{lin}}^{\top} = x (W_{\mathrm{conv}}^{\top})^{\top} = x W_{\mathrm{conv}} = [1, 2, 8]
```

### Packed QKV Splitting

In each block, Hugging Face packs $W_q, W_k, W_v \in \mathbb{R}^{C \times C}$ side by side along the output axis (`dim=1`) into $W_{\mathrm{qkv}} \in \mathbb{R}^{C \times 3C}$, and packs $b_q, b_k, b_v \in \mathbb{R}^{C}$ along `dim=0` into $b_{\mathrm{qkv}} \in \mathbb{R}^{3C}$. Block matrix multiplication splits cleanly across the three slices:

$$
x W_{\mathrm{qkv}} + b_{\mathrm{qkv}} = x \begin{bmatrix} W_q & W_k & W_v \end{bmatrix} + \begin{bmatrix} b_q & b_k & b_v \end{bmatrix} = \begin{bmatrix} x W_q + b_q & x W_k + b_k & x W_v + b_v \end{bmatrix}
$$

In `load_weights`, this maps directly to:

- `block.attn.c_attn.weight.chunk(3, dim=1)` producing `(w_q, w_k, w_v)`, each of shape `(768, 768)`
- `block.attn.c_attn.bias.chunk(3, dim=0)` producing `(b_q, b_k, b_v)`, each of shape `(768,)`

For multi-head attention with $H = 12$ heads, each `768`-dimensional projection is split into $d_k = C / H = 768 / 12 = 64$ features per head via `.view(batch, seq_len, self.numheads, head_dim).transpose(1, 2)`.

### Tanh GELU Approximation

GPT-2 was trained with the hyperbolic tangent approximation to GELU rather than the exact error-function (`erf`) form:

$$
\mathrm{GELU}(z) \approx 0.5 z \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}}\left(z + 0.044715 z^3\right)\right)\right)
$$

This formula maps directly to `F.gelu(normalized @ self.w1 + self.b1, approximate="tanh")` in `TransformerBlock.forward`. Using the default `approximate="none"` shifts activations slightly and increases the logit mismatch against OpenAI's weights.

### Exact Parameter Count and Tensor Count

Using $V = 50{,}257$, $T = 1{,}024$, $C = 768$, $d_{\mathrm{ff}} = 4C = 3{,}072$, and $N = 12$:

1. **Token embeddings (`wte`, tied with output head and counted once):**
   $$V C = 50{,}257 \times 768 = 38{,}597{,}376$$
2. **Positional embeddings (`wpe`):**
   $$T C = 1{,}024 \times 768 = 786{,}432$$
3. **One Transformer block:**
   - Attention QKV (`c_attn`): $3 C^2 + 3 C = 1{,}769{,}472 + 2{,}304 = 1{,}771{,}776$
   - Attention output (`c_proj`): $C^2 + C = 589{,}824 + 768 = 590{,}592$
   - MLP expand (`c_fc`): $C d_{\mathrm{ff}} + d_{\mathrm{ff}} = 2{,}359{,}296 + 3{,}072 = 2{,}362{,}368$
   - MLP project (`c_proj`): $d_{\mathrm{ff}} C + C = 2{,}359{,}296 + 768 = 2{,}360{,}064$
   - Two LayerNorms (`ln1`, `ln2`): $4 C = 3{,}072$
   - Subtotal per block: $12 C^2 + 13 C = 7{,}087{,}872$
4. **All 12 blocks:**
   $$12 \times 7{,}087{,}872 = 85{,}054{,}464$$
5. **Final LayerNorm (`ln_f`):**
   $$2 C = 1{,}536$$
6. **Total parameters (matching `num_parameters` in `main()`):**
   $$38{,}597{,}376 + 786{,}432 + 85{,}054{,}464 + 1{,}536 = 124{,}439{,}808$$

Now count parameter tensors:

- **Hugging Face `GPT2LMHeadModel`:** `4` top-level tensors (`wte.weight`, `wpe.weight`, `ln_f.weight`, `ln_f.bias`; `lm_head.weight` aliases `wte.weight`, so `reference.parameters()` yields it once) plus `12` tensors per block across `12` blocks:
  $$4 + 12 \times 12 = 148$$
- **Custom `GPT2`:** Splitting `c_attn.weight` into 3 tensors (`+2`) and `c_attn.bias` into 3 tensors (`+2`) adds `4` tensors per block, giving `16` tensors per block:
  $$4 + 12 \times 16 = 196$$

### Parity Error and Greedy Decoding

Given the 8-token prompt tensor `tokens` of shape `(1, 8)`, both models output logits $L \in \mathbb{R}^{1 \times 8 \times 50257}$. The parity check computes the maximum absolute entry-wise difference across all batch, position, and vocabulary entries:

$$
\epsilon_{\max} = \max_{b, t, v} \left| L_{\mathrm{HF}}[b, t, v] - L_{\mathrm{custom}}[b, t, v] \right|
$$

This maps directly to `max_error = (reference_logits(tokens) - model(tokens)).abs().max()`. For greedy generation, each step appends the highest-scoring token at the last sequence position:

$$
y_{t+1} = \arg\max_{v} L[0, t, v]
$$

This maps directly to `logits_fn(tokens)[:, -1, :].argmax(dim=-1, keepdim=True)` inside `greedy()`.

## 3. Weight Mapping and Verification Flow

```mermaid
flowchart LR
    subgraph HF["Hugging Face GPT2LMHeadModel (148 tensors)"]
        wte["transformer.wte.weight (50257x768)"]
        wpe["transformer.wpe.weight (1024x768)"]
        ln1_hf["h.i.ln_1 (weight, bias)"]
        cattn["h.i.attn.c_attn (768x2304, 2304)"]
        cproj["h.i.attn.c_proj (768x768, 768)"]
        ln2_hf["h.i.ln_2 (weight, bias)"]
        cfc["h.i.mlp.c_fc (768x3072, 3072)"]
        mproj["h.i.mlp.c_proj (3072x768, 768)"]
        lnf_hf["transformer.ln_f (weight, bias)"]
    end

    subgraph Custom["Custom GPT2 (196 tensors)"]
        tok["token_embedding (tied with logits)"]
        pos["positional_embedding"]
        ln1_c["transformer_blocks.i.ln1"]
        qkv["w_q, b_q / w_k, b_k / w_v, b_v"]
        wo["w_o, b_o"]
        ln2_c["transformer_blocks.i.ln2"]
        w1["w1, b1"]
        w2["w2, b2"]
        lnf_c["ln_f"]
    end

    subgraph Verify["Parity Verification (float64, eval)"]
        strict["load_state_dict(mapped, strict=True)"]
        counts["Assert 124,439,808 params and (148, 196) tensors"]
        logits["Assert max_error < 1e-4 on 8-token prompt"]
        gen["Assert 20 greedy token IDs match"]
    end

    wte --> tok
    wpe --> pos
    ln1_hf --> ln1_c
    cattn -->|"chunk(3, dim=1) & chunk(3, dim=0)"| qkv
    cproj --> wo
    ln2_hf --> ln2_c
    cfc --> w1
    mproj --> w2
    lnf_hf --> lnf_c

    Custom --> strict --> counts --> logits --> gen
```

### Complete `state_dict` Mapping Reference

| Hugging Face tensor (`reference.transformer.*`) | Shape | Custom `GPT2` key | Transform |
| --- | --- | --- | --- |
| `wte.weight` | `(50257, 768)` | `token_embedding` | Direct copy (also reused for output logits) |
| `wpe.weight` | `(1024, 768)` | `positional_embedding` | Direct copy |
| `h[i].ln_1.weight`, `.bias` | `(768,)` | `transformer_blocks.{i}.ln1.weight`, `.bias` | Direct copy |
| `h[i].attn.c_attn.weight` | `(768, 2304)` | `transformer_blocks.{i}.w_q`, `w_k`, `w_v` | `.chunk(3, dim=1)` into three `(768, 768)` matrices |
| `h[i].attn.c_attn.bias` | `(2304,)` | `transformer_blocks.{i}.b_q`, `b_k`, `b_v` | `.chunk(3, dim=0)` into three `(768,)` vectors |
| `h[i].attn.c_proj.weight`, `.bias` | `(768, 768)`, `(768,)` | `transformer_blocks.{i}.w_o`, `b_o` | Direct copy (no transpose for `x @ w_o`) |
| `h[i].ln_2.weight`, `.bias` | `(768,)` | `transformer_blocks.{i}.ln2.weight`, `.bias` | Direct copy |
| `h[i].mlp.c_fc.weight`, `.bias` | `(768, 3072)`, `(3072,)` | `transformer_blocks.{i}.w1`, `b1` | Direct copy (no transpose for `x @ w1`) |
| `h[i].mlp.c_proj.weight`, `.bias` | `(3072, 768)`, `(768,)` | `transformer_blocks.{i}.w2`, `b2` | Direct copy (no transpose for `h @ w2`) |
| `ln_f.weight`, `.bias` | `(768,)` | `ln_f.weight`, `.bias` | Direct copy |
| `lm_head.weight` | `(50257, 768)` | Tied to `token_embedding` | No separate tensor; `x @ self.token_embedding.T` |

## 4. Runnable Implementation

This is the exact verified script (`load_gpt2_weights.py`) using our running example `"Hello, I'm a language model,"`:

```python
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel


class TransformerBlock(nn.Module):
    """A single transformer block consisting of multi-head self-attention and feed-forward layers."""

    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.numheads = num_heads
        self.w_q = nn.Parameter(torch.empty(d_model, d_model))
        self.w_k = nn.Parameter(torch.empty(d_model, d_model))
        self.w_v = nn.Parameter(torch.empty(d_model, d_model))
        self.w_o = nn.Parameter(torch.empty(d_model, d_model))
        self.b_q = nn.Parameter(torch.empty(d_model))
        self.b_k = nn.Parameter(torch.empty(d_model))
        self.b_v = nn.Parameter(torch.empty(d_model))
        self.b_o = nn.Parameter(torch.empty(d_model))

        self.w1 = nn.Parameter(torch.empty(d_model, d_ff))
        self.b1 = nn.Parameter(torch.empty(d_ff))
        self.w2 = nn.Parameter(torch.empty(d_ff, d_model))
        self.b2 = nn.Parameter(torch.empty(d_model))

        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)

    def forward(self, x, mask):
        batch, seq_len, d_model = x.shape
        head_dim = d_model // self.numheads

        # Apply layer normalization
        normalized = self.ln1(x)

        # compute queries, keys, and values
        q = normalized @ self.w_q + self.b_q
        k = normalized @ self.w_k + self.b_k
        v = normalized @ self.w_v + self.b_v

        # reshape for multi-head attetion
        q = q.view(batch, seq_len, self.numheads, head_dim).transpose(
            1, 2
        )  # (batch, num_heads, seq_len, head_dim)
        k = k.view(batch, seq_len, self.numheads, head_dim).transpose(
            1, 2
        )  # (batch, num_heads, seq_len, head_dim)
        v = v.view(batch, seq_len, self.numheads, head_dim).transpose(
            1, 2
        )  # (batch, num_heads, seq_len, head_dim)

        # compute attetion scores
        attention_scores = (q @ k.transpose(-2, -1)) / math.sqrt(
            head_dim
        )  # (batch, num_heads, seq_len, seq_len)

        # apply mask
        weights = attention_scores.masked_fill(~mask, float("-inf"))

        # compute attention weights
        attention_weights = F.softmax(weights, dim=-1)

        # compute attention output
        attention_output = (
            (attention_weights @ v).transpose(1, 2).reshape(batch, seq_len, d_model)
        )  # (batch, seq_len, d_model)

        # apply output projection
        output = attention_output @ self.w_o + self.b_o

        # apply residual connection
        x = x + output

        # apply layer normalization
        normalized = self.ln2(x)

        # apply feed-forward network
        ff_output = (
            F.gelu(normalized @ self.w1 + self.b1, approximate="tanh") @ self.w2
            + self.b2
        )

        # apply residual connection
        x = x + ff_output

        return x


class GPT2(nn.Module):
    """A simple implementation of the GPT-2 model."""

    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Parameter(
            torch.empty(50257, 768)
        )  # GPT-2 vocab size and embedding dimension
        self.positional_embedding = nn.Parameter(
            torch.empty(1024, 768)
        )  # GPT-2 max position embeddings and embedding dimension

        self.transformer_blocks = nn.ModuleList(
            TransformerBlock(768, 12, 3072) for _ in range(12)
        )  # GPT-2 has 12 layers

        self.ln_f = nn.LayerNorm(768, eps=1e-5)  # Final layer normalization

    def forward(self, tokens):
        length = tokens.size(1)
        positions = torch.arange(length, device=tokens.device)

        x = self.token_embedding[tokens] + self.positional_embedding[positions]

        # Create a causal mask for self-attention
        mask = torch.ones(length, length, dtype=torch.bool, device=tokens.device).tril()

        for block in self.transformer_blocks:
            x = block(x, mask)

        # Apply final layer normalization
        x = self.ln_f(x)

        # reuse the input embedding weights to socre every vocabulary token
        logits = x @ self.token_embedding.T

        return logits


def load_weights(model, reference):
    """Translate the checkpoint's names and split its packed QKV tensors."""

    source = reference.transformer

    mapped = {
        "token_embedding": source.wte.weight,
        "positional_embedding": source.wpe.weight,
        "ln_f.weight": source.ln_f.weight,
        "ln_f.bias": source.ln_f.bias,
    }

    for index, block in enumerate(source.h):
        prefix = f"transformer_blocks.{index}."

        # Split output features. Bias has only the output axis
        qkv_weights = block.attn.c_attn.weight.chunk(3, dim=1)
        qkv_biases = block.attn.c_attn.bias.chunk(3, dim=0)
        for name, weight, bias in zip("qkv", qkv_weights, qkv_biases):
            mapped[prefix + f"w_{name}"] = weight
            mapped[prefix + f"b_{name}"] = bias

        mapped.update(
            {
                prefix + "w_o": block.attn.c_proj.weight,
                prefix + "b_o": block.attn.c_proj.bias,
                prefix + "w1": block.mlp.c_fc.weight,
                prefix + "b1": block.mlp.c_fc.bias,
                prefix + "w2": block.mlp.c_proj.weight,
                prefix + "b2": block.mlp.c_proj.bias,
                prefix + "ln1.weight": block.ln_1.weight,
                prefix + "ln1.bias": block.ln_1.bias,
                prefix + "ln2.weight": block.ln_2.weight,
                prefix + "ln2.bias": block.ln_2.bias,
            }
        )

    # Refuse missing names, extra names, and mismatched shapes
    model.load_state_dict(mapped, strict=True)


def greedy(logits_fn, tokens, count):
    """Append the highest-scoring token and return the full sequence."""
    for _ in range(count):
        next_token = logits_fn(tokens)[:, -1, :].argmax(dim=-1, keepdim=True)
        tokens = torch.cat((tokens, next_token), dim=1)
    return tokens


@torch.inference_mode()
def main():
    """Check full-prompt logits and 20 greedy tokens against Hugging Face."""
    model_id = "openai-community/gpt2"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    reference = GPT2LMHeadModel.from_pretrained(
        model_id, use_safetensors=True, attn_implementation="eager", dtype=torch.float64
    ).eval()

    model = GPT2().double().eval()
    load_weights(model, reference)

    reference_tensors = len(list(reference.parameters()))
    custom_tensors = len(list(model.parameters()))
    num_parameters = sum(parameter.numel() for parameter in model.parameters())

    assert (reference_tensors, custom_tensors) == (148, 196)
    assert num_parameters == 124_439_808
    print(
        f"Parameters:{num_parameters:,}; tensors: HF={reference_tensors}, custom={custom_tensors}"
    )

    def reference_logits(tokens):
        return reference(input_ids=tokens, use_cache=False).logits

    tokens = tokenizer("Hello, I'm a language model,", return_tensors="pt").input_ids
    max_error = (reference_logits(tokens) - model(tokens)).abs().max()
    assert max_error < 1e-4, max_error
    print(f"Max absolute logit error: {max_error.item():.3e}")

    custom_ids = greedy(model, tokens, 20)
    reference_ids = greedy(reference_logits, tokens, 20)
    assert torch.equal(custom_ids, reference_ids)
    print("All 20 generated token IDs match.")
    print(tokenizer.decode(custom_ids[0]))


if __name__ == "__main__":
    main()
```

### Running on Rorqual (Offline Compute Nodes)

Compute nodes on HPC clusters like Rorqual do not have outbound internet access. Download the ~548 MB Hugging Face weights once on the login node into a local `hf_cache/` directory (excluded via `.gitignore`), then run the parity test offline on a CPU compute node:

```bash
# 1. On the login node: cache the tokenizer and weights locally
cd ~/llm_learning/02_gpt2_training/18_load_gpt2_weights
module load StdEnv/2023 python/3.11
source "$HOME/venv/bin/activate"

HF_HOME=./hf_cache python -c '
from transformers import AutoTokenizer, GPT2LMHeadModel
AutoTokenizer.from_pretrained("openai-community/gpt2")
GPT2LMHeadModel.from_pretrained("openai-community/gpt2")
print("Cached successfully.")
'

# 2. On a CPU compute node: run offline against the cached files
srun --account=def-dayem_cpu --cpus-per-task=2 --mem=8G --time=00:10:00 \
  bash -lc 'cd "$HOME/llm_learning/02_gpt2_training/18_load_gpt2_weights" && module load StdEnv/2023 python/3.11 && source "$HOME/venv/bin/activate" && OMP_NUM_THREADS=2 HF_HOME=./hf_cache HF_HUB_OFFLINE=1 python -u load_gpt2_weights.py'
```

### Expected Output

Verified on a Rorqual CPU node (Slurm job `28793841`):

```text
Parameters:124,439,808; tensors: HF=148, custom=196
Max absolute logit error: 1.563e-13
All 20 generated token IDs match.
Hello, I'm a language model, not a programming language. I'm a language model. I'm a language model. I'm a
```

### Troubleshooting Checklist

If a weight-loading parity test fails (`max_error >= 1e-4` or token IDs diverge), check these seven items in order:

1. **Weight orientation / transpose:** Confirm whether your linear layers compute `x @ W + b` (no transpose from HF `Conv1D`) or `x @ W.T + b` (`nn.Linear`, requires `.T`).
2. **QKV split axis and order:** `c_attn.weight` must be split along `dim=1` (columns) and `c_attn.bias` along `dim=0`, strictly in `q, k, v` order.
3. **Multi-head reshape layout:** Reshape to `(batch, seq_len, num_heads, head_dim)` before `.transpose(1, 2)`, not `(batch, num_heads, seq_len, head_dim)` directly.
4. **LayerNorm epsilon:** Must be `eps=1e-5` on `ln1`, `ln2`, and `ln_f`.
5. **GELU variant:** Must use `approximate="tanh"`.
6. **Causal mask:** Lower-triangular mask with `float("-inf")` above the main diagonal before softmax.
7. **Position indexing:** Zero-based indices `0, 1, ..., length - 1` added to token embeddings.

### Review Checklist

1. Explain what a `state_dict` stores and why `model.safetensors` alone is not enough to run inference without model code.
2. Work out why Hugging Face `Conv1D` weights copy directly into `x @ self.w + self.b` but require `.T` when copied into `nn.Linear`.
3. Derive both `124,439,808` total parameters and why Hugging Face has `148` parameter tensors while our custom `GPT2` has `196`.
4. Explain why `lm_head.weight` is not counted separately in `sum(p.numel() for p in model.parameters())`.
5. Explain why parity verification uses `float64`, `eval()`, `attn_implementation="eager"`, and `use_cache=False`, and why greedy decoding repeats phrases on GPT-2 124M.
