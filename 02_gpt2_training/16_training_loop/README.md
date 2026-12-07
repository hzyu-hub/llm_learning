# GPT-2 Training Loop

## 1. Concepts: Big Picture and Analogy

In `13_14_15_gpt2.md`, we built the GPT-2 architecture and tested it on one repeated sentence. A real corpus like Tiny Shakespeare (`shakespeare.txt`, $1{,}115{,}394$ characters) is too large to memorize word for word, so the model learns patterns through a structured **training loop**.

Think of training a language model like preparing an actor for a closed-book Shakespeare exam:

1. **Prepare the script (`prepare_data`)**: Collect every unique character into a sorted vocabulary `chars` of size $V$, map each character to an integer ID, and split the token stream contiguously into 90% study pages (`train`) and 10% unseen mock exam (`val`). Splitting before slicing windows prevents text leakage across splits.
2. **Pull study flashcards (`get_batch`)**: Sample `batch_size` random starting positions and slice windows of length `context_length` ($T$). Input `x` holds each window, and target `y` is the exact same window shifted right by one character. Because causal masking blocks future positions, **one window of length $T$ creates $T$ parallel next-character tasks**.
3. **Predict logits (`GPT2.forward`)**: Pass `x` through token and learned positional embeddings, stacked Pre-LN Transformer blocks, final LayerNorm, and the tied output head (`x @ self.token_embeddings.T`) to get raw scores `logits` of shape `(B, T, V)`.
4. **Measure surprise (`batch_loss`)**: Cross-entropy compares predicted next-token probabilities against `y`. Random guessing at step 0 gives loss around $\ln(V)$; confident correct predictions drive loss toward 0.
5. **Update weights safely (`zero_grad`, `backward`, `clip_grad_norm_`, `step`)**: Clear prior gradients (`set_to_none=True`), backpropagate gradients (`loss.backward()`), cap global L2 gradient norm at `1.0`, and apply AdamW (`optimizer.step()`).
6. **Run periodic mock exams and log curves (`estimate_loss`, `SummaryWriter`)**: Every `eval_interval` steps (and at the final step), disable gradient tracking (`@torch.no_grad()`), switch to `model.eval()`, average loss across $M = 10$ independent `train` and `val` batches, log both curves to TensorBoard (`runs/shakespeare`), and restore `model.train(was_training)` inside `finally`. When `train` keeps falling while `val` stalls or climbs, overfitting has begun.
7. **Checkpoint and resume (`torch.save`, `--resume`)**: After each evaluation with `step > 0`, save `model`, `optimizer`, `step`, `chars`, `model_config`, `train_rng`, and `eval_rngs` to disk. Resuming validates that the vocabulary and architecture still match, restores weights and RNG states, and continues from `start_step`.
8. **Decode text (`generate`)**: Feed a seed prompt (`--prompt`, defaulting to the first training character) and stream one character at a time (`flush=True`, optional `delay`) using standard decoding controls:
   - **Greedy (`--greedy` / `greedy=True`)**: always pick `argmax` (deterministic).
   - **Temperature (`--temperature`)**: divide logits by $\tau > 0$ before softmax (default `0.5`; lower $\tau$ is sharper, higher $\tau$ is more varied).
   - **Top-k (`--top-k`)**: keep only the $k$ highest-logit tokens and mask the rest to $-\infty$.
   - **Top-p / nucleus (`--top-p`)**: sort probabilities descending and keep the smallest set whose cumulative probability reaches $p$, always keeping at least the top-1 token.

### Running Corpus and Default Configuration

`Training_loop.py` trains directly on Tiny Shakespeare (`shakespeare.txt`), placed in the same directory as the script:

- **Corpus**: $L = 1{,}115{,}394$ characters across $V = 65$ unique sorted characters, split contiguously into `train = 1,003,854` (90%) and `val = 111,540` (10%).
- **Model**: `GPT2` with `vocab_size = 65`, `d_model = 128`, `num_heads = 4`, `d_ff = 512`, `num_layers = 4`, `context_length = 128`.
- **Training defaults**: `batch_size = 8`, `AdamW(lr=3e-4)`, global gradient clipping at `1.0`, `eval_interval = 200`, `batches = 10` per evaluation split, deterministic seeds (`42` for training, `43`/`44` for train/val evaluation).
- **Baseline and curve reference**: Random initialization starts near $\ln(65) \approx 4.1744$ (observed step 0: `train=4.1810`, `val=4.1754`). On a Rorqual H100 GPU, 5,000 steps take about 1m 15s (`train=1.5551`, `val=1.7406`), and pushing to 10,000 steps reaches `train=1.4301` while `val` plateaus near `1.64` to `1.67` (onset of overfitting).

### Standard GPT-2 Pieces Deferred to Later Lessons

- Attention and residual dropout (`17_Training_Tricks`)
- Residual-projection scaled initialization $0.02 / \sqrt{2N}$ (`17_Training_Tricks`)
- Learning-rate warmup with cosine decay (`17_Training_Tricks`)
- Parameter-grouped AdamW weight decay excluding biases and LayerNorm weights (`17_Training_Tricks`)
- Mixed precision `torch.amp` (`19_Fast_Training`), BPE tokenization (`22_BPE_Tokenizer_Train`), and KV caching (`28_KV_Cache`)

---

## 2. Math: Formulas and Code Mapping

### 2.1 Contiguous Split and Sliding-Window Batching (`prepare_data`, `get_batch`)

Given token stream $d = (d_{0}, \dots, d_{L-1})$, split at $b_{\text{split}} = \lfloor 0.9 L \rfloor$:

$$
d_{\text{train}} = d_{0 : b_{\text{split}}}, \qquad d_{\text{val}} = d_{b_{\text{split}} : L}
$$

For Tiny Shakespeare ($L = 1{,}115{,}394$), $b_{\text{split}} = 1{,}003{,}854$, giving $|d_{\text{train}}| = 1{,}003{,}854$ and $|d_{\text{val}}| = 111{,}540$. Each split must hold at least $T + 1$ tokens so at least one input-target window exists.

For a batch of $B$ windows of length $T$ (default $B = 8$, $T = 128$), sample random starts $`s_{b} \in \{0, \dots, |d_{\text{split}}| - T - 1\}`$:

$$
x_{b, t} = d_{\text{split}}[s_{b} + t], \qquad y_{b, t} = d_{\text{split}}[s_{b} + t + 1], \qquad 0 \le t < T
$$

In `get_batch`, broadcasting `indices = starts[:, None] + offsets` constructs the `(B, T)` index grid, and slicing `data[indices]` and `data[indices + 1]` enforces the shift invariant $y_{b, t} = x_{b, t+1}$ for $0 \le t < T - 1$.

### 2.2 Next-Token Cross-Entropy and Step-0 Baseline (`batch_loss`)

From raw logits $z_{b, t} \in \mathbb{R}^{V}$, softmax gives next-token probabilities and cross-entropy averages negative log-likelihood across all $B \cdot T$ positions:

$$
P(v \mid x_{b, \le t}) = \dfrac{\exp(z_{b, t, v})}{\sum_{j=0}^{V-1} \exp(z_{b, t, j})}, \qquad
\mathcal{L} = -\dfrac{1}{BT} \sum_{b=0}^{B-1} \sum_{t=0}^{T-1} \ln P(y_{b, t} \mid x_{b, \le t})
$$

At initialization, logits are near zero so $P(v \mid x_{b, \le t}) \approx \dfrac{1}{V}$ and:

```math
\mathcal{L}_{0} \approx -\ln\!\left(\dfrac{1}{V}\right) = \ln(V)
```

For Tiny Shakespeare ($V = 65$), $\ln(65) \approx 4.1744$, matching the observed step-0 losses (`train=4.1810`, `val=4.1754`). In code, `F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))` computes $\mathcal{L}$ directly from raw logits.

### 2.3 Gradient Norm Clipping and Periodic Evaluation (`clip_grad_norm_`, `estimate_loss`)

Global L2 clipping caps the combined gradient norm across all parameter tensors at threshold $c = 1.0$:

```math
\|g\|_{2} = \sqrt{\sum_{i} \|g_{i}\|_{2}^{2}}, \qquad g_{\text{clipped}} = \min\!\left(1, \dfrac{c}{\|g\|_{2}}\right) g
```

Periodic evaluation reduces single-batch noise by averaging over $M = 10$ independent batches per split under `@torch.no_grad()` and `model.eval()` using dedicated evaluation generators (`eval_rngs`):

$$
\hat{\mathcal{L}}_{\text{split}} = \dfrac{1}{M} \sum_{m=1}^{M} \mathcal{L}(x^{(m)}, y^{(m)})
$$

Both $`\hat{\mathcal{L}}_{\text{train}}`$ and $`\hat{\mathcal{L}}_{\text{val}}`$ are written to TensorBoard via `writer.add_scalars("Loss", ...)` and printed to stdout, while `finally: model.train(was_training)` restores training mode.

### 2.4 Standard Decoding (`generate`)

Using the last-position logits $z \in \mathbb{R}^{V}$ from `tokens[:, -model.context_length :]`:

- **Greedy**: $\hat{w} = \arg\max_{v} z_{v}$.
- **Temperature**: $`\tilde{z}_{v} = z_{v} / \tau`$ ($\tau > 0$).
- **Top-k**: keep only $`\tilde{z}_{v} \ge \tilde{z}_{(k)}`$ and set smaller entries to $-\infty$.
- **Top-p (nucleus)**: sort descending into $p_{(1)} \ge \dots \ge p_{(V)}$, compute $C_{r} = \sum_{j=1}^{r} p_{(j)}$, mark $C_{r} > p$, shift the mask right by 1, and set index 0 to `False` so the boundary token and top-1 token are always kept. Renormalize via softmax and sample with `torch.multinomial`. Both `top_k=1` and tiny `top_p` (e.g. $10^{-6}$) collapse to greedy decoding.

---

## 3. Diagram: Training Loop and Decoding Flow

```mermaid
flowchart TD
    cli["Parse CLI flags, select_device, read shakespeare.txt"] --> prep["prepare_data: vocab chars (V=65) and 90/10 train/val split"]
    prep --> prompt["Encode --prompt (or default to first training token)"]
    prompt --> init["Init GPT2, AdamW(lr=3e-4), train_rng, eval_rngs, start_step=0"]
    init --> res_q{"--resume?"}
    res_q -- Yes --> load["Load checkpoint, validate chars/model_config, restore weights + RNGs + start_step"]
    res_q -- No --> writer["Open SummaryWriter('runs/shakespeare')"]
    load --> writer
    writer --> loop["For step in start_step..args.steps"]

    loop --> eval_q{"step % eval_interval == 0 or step == args.steps?"}
    eval_q -- Yes --> est["estimate_loss: model.eval() + no_grad() over 10 batches per split"]
    est --> restore["finally: model.train(was_training)"]
    restore --> log["Log to TensorBoard + stdout; save checkpoint if step > 0"]
    log --> done_q{"step == args.steps?"}
    eval_q -- No --> done_q

    done_q -- No --> batch["get_batch(train, batch_size, context_length, train_rng) -> x, y"]
    batch --> zero["optimizer.zero_grad(set_to_none=True)"]
    zero --> fwd["batch_loss: logits = model(x) -> F.cross_entropy(logits, y)"]
    fwd --> bwd["loss.backward()"]
    bwd --> clip["clip_grad_norm_(model.parameters(), 1.0)"]
    clip --> opt["optimizer.step()"]
    opt --> loop

    done_q -- Yes --> close["finally: writer.close()"]
    close --> gen["generate(model, prompt, count, chars, temperature, top_k, top_p, greedy, delay)"]
    gen --> last["Take last-step logits from tokens[:, -context_length:]"]
    last --> greedy_q{"greedy?"}
    greedy_q -- Yes --> argmax["Pick argmax token deterministically"]
    greedy_q -- No --> sample["Scale temperature -> top_k -> top_p -> softmax -> multinomial"]
    argmax --> append["Append next_token and stream char (flush=True, delay)"]
    sample --> append
```

---

## 4. Runnable Implementation

This script matches `~/llm_learning/Training_loop/Training_loop.py` on Rorqual. It extends the GPT-2 model from `13_14_15_gpt2.md` with Tiny Shakespeare data loading, CLI flags, checkpoint save/resume (including RNG states), TensorBoard loss logging (`SummaryWriter`), and real-time streaming generation with greedy, `temperature`, `top_k`, and `top_p` decoding.

```python
"""Train a character-level GPT-2-style model on Tiny Shakespeare.

Run: python3 -B -u Training_loop/Training_loop.py --device cuda --steps 2000 --generate 500
"""

import argparse
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter


def LayerNorm(x, gamma, beta, eps=1e-5):
    """Normalize each token across its embedding features."""
    mean = x.mean(dim=-1, keepdim=True)
    variance = (x - mean).square().mean(dim=-1, keepdim=True)
    return gamma * (x - mean) * torch.rsqrt(variance + eps) + beta


def masked_causal_attention(x, w_q, w_k, w_v, w_o, num_heads, mask):
    """Attend to allowed positions (True in the shared 2D causal mask)."""
    batch, length, d_model = x.shape
    head_dim = d_model // num_heads
    q = (x @ w_q).view(batch, length, num_heads, head_dim).transpose(1, 2)
    k = (x @ w_k).view(batch, length, num_heads, head_dim).transpose(1, 2)
    v = (x @ w_v).view(batch, length, num_heads, head_dim).transpose(1, 2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
    weights = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
    attended = (weights @ v).transpose(1, 2).contiguous().view(batch, length, d_model)
    return attended @ w_o


def feed_forward(x, w1, b1, w2, b2):
    """Apply two explicit matrix multiplications with GPT-2's tanh GELU."""
    return F.gelu(x @ w1 + b1, approximate="tanh") @ w2 + b2


class TransformerBlock(nn.Module):
    """Use pre-normalization and residual connections for both sublayers."""

    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.num_heads = num_heads
        self.w_q = nn.Parameter(torch.randn(d_model, d_model) * 0.02)
        self.w_k = nn.Parameter(torch.randn(d_model, d_model) * 0.02)
        self.w_v = nn.Parameter(torch.randn(d_model, d_model) * 0.02)
        self.w_o = nn.Parameter(torch.randn(d_model, d_model) * 0.02)
        self.w1 = nn.Parameter(torch.randn(d_model, d_ff) * 0.02)
        self.b1 = nn.Parameter(torch.zeros(d_ff))
        self.w2 = nn.Parameter(torch.randn(d_ff, d_model) * 0.02)
        self.b2 = nn.Parameter(torch.zeros(d_model))
        self.gamma1 = nn.Parameter(torch.ones(d_model))
        self.beta1 = nn.Parameter(torch.zeros(d_model))
        self.gamma2 = nn.Parameter(torch.ones(d_model))
        self.beta2 = nn.Parameter(torch.zeros(d_model))

    def forward(self, x, mask):
        normalized = LayerNorm(x, self.gamma1, self.beta1)
        x = x + masked_causal_attention(
            normalized, self.w_q, self.w_k, self.w_v, self.w_o, self.num_heads, mask
        )
        normalized = LayerNorm(x, self.gamma2, self.beta2)
        return x + feed_forward(normalized, self.w1, self.b1, self.w2, self.b2)


class GPT2(nn.Module):
    """Return raw vocabulary logits using learned positions and tied weights."""

    def __init__(
        self,
        vocab_size=50257,
        d_model=128,
        num_heads=4,
        d_ff=512,
        num_layers=4,
        context_length=128,
    ):
        super().__init__()
        if min(vocab_size, d_model, num_heads, d_ff, num_layers, context_length) < 1:
            raise ValueError("All model dimensions must be positive")
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.context_length = context_length
        self.token_embeddings = nn.Parameter(torch.randn(vocab_size, d_model) * 0.02)
        self.positional_embeddings = nn.Parameter(
            torch.randn(context_length, d_model) * 0.02
        )
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff) for _ in range(num_layers)]
        )
        self.gamma_final = nn.Parameter(torch.ones(d_model))
        self.beta_final = nn.Parameter(torch.zeros(d_model))

    def forward(self, tokens):
        length = tokens.size(1)
        positions = torch.arange(length, device=tokens.device)
        x = self.token_embeddings[tokens] + self.positional_embeddings[positions]
        mask = torch.ones(length, length, dtype=torch.bool, device=tokens.device).tril()
        for block in self.transformer_blocks:
            x = block(x, mask)
        x = LayerNorm(x, self.gamma_final, self.beta_final)
        return x @ self.token_embeddings.T


def prepare_data(text, context_length):
    """Build the vocabulary before model creation and split the token stream."""
    chars = sorted(set(text))
    stoi = {char: index for index, char in enumerate(chars)}
    data = torch.tensor([stoi[char] for char in text], dtype=torch.long)
    boundary = int(0.9 * len(data))
    train, val = data[:boundary], data[boundary:]
    if min(len(train), len(val)) < context_length + 1:
        raise ValueError(
            f"Text is too short: each 90/10 split needs {context_length + 1} "
            f"characters; got train={len(train)}, val={len(val)}"
        )
    return chars, train, val


def get_batch(data, batch_size, context_length, device, generator):
    """Sample contiguous windows; each target is the following character."""
    starts = torch.randint(
        len(data) - context_length, (batch_size,), generator=generator
    )
    offsets = torch.arange(context_length)
    indices = starts[:, None] + offsets
    return data[indices].to(device), data[indices + 1].to(device)


def batch_loss(model, x, y):
    """Cross entropy accepts raw logits and the actual vocabulary dimension."""
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))


@torch.no_grad()
def estimate_loss(model, splits, generators, batch_size, device, batches=10):
    """Average independent batches in eval mode, then restore the prior mode."""
    was_training = model.training
    model.eval()
    try:
        losses = {}
        for name, data in splits.items():
            total = 0.0
            for _ in range(batches):
                x, y = get_batch(
                    data, batch_size, model.context_length, device, generators[name]
                )
                total += batch_loss(model, x, y).item()
            losses[name] = total / batches
        return losses
    finally:
        model.train(was_training)


@torch.no_grad()
def generate(
    model,
    prompt,
    count,
    chars,
    temperature=0.5,
    top_k=None,
    top_p=None,
    greedy=False,
    delay=0.0,
):
    """Preserve the prompt and decode tokens with greedy or temperature/top-k/top-p sampling."""
    was_training = model.training
    model.eval()
    try:
        tokens = prompt
        print("\n" + "".join(chars[i] for i in prompt[0].tolist()), end="", flush=True)
        for _ in range(count):
            logits = model(tokens[:, -model.context_length :])[
                :, -1, :
            ]  # Last-position logits [B, V]
            if greedy:
                next_token = logits.argmax(
                    dim=-1, keepdim=True
                )  # Pick highest-logit token deterministically
            else:
                logits = logits / temperature  # Scale logit gaps before softmax
                if top_k is not None:
                    k = min(top_k, logits.size(-1))  # Clamp k to vocabulary size
                    cutoff = torch.topk(logits, k, dim=-1).values[
                        :, [-1]
                    ]  # k-th largest logit threshold
                    logits = logits.masked_fill(
                        logits < cutoff, float("-inf")
                    )  # Zero out tokens below top-k
                if top_p is not None and top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(
                        logits, descending=True, dim=-1
                    )  # Sort logits high to low
                    sorted_probs = sorted_logits.softmax(
                        dim=-1
                    )  # Probabilities in sorted order
                    cumulative_probs = sorted_probs.cumsum(
                        dim=-1
                    )  # Running cumulative probability
                    remove_sorted = (
                        cumulative_probs > top_p
                    )  # Mark tail tokens past threshold p
                    remove_sorted[:, 1:] = remove_sorted[
                        :, :-1
                    ].clone()  # Shift right to keep boundary token
                    remove_sorted[:, 0] = False  # Always keep the single top token
                    remove_mask = torch.zeros_like(remove_sorted).scatter(
                        dim=-1, index=sorted_indices, src=remove_sorted
                    )  # Map mask back to vocab order
                    logits = logits.masked_fill(
                        remove_mask, float("-inf")
                    )  # Zero out filtered tail tokens
                probs = logits.softmax(
                    dim=-1
                )  # Renormalize kept candidates into probabilities
                next_token = torch.multinomial(
                    probs, num_samples=1
                )  # Sample one token ID
            tokens = torch.cat((tokens, next_token), dim=1)  # Append token to context
            print(
                chars[next_token[0, 0].item()], end="", flush=True
            )  # Print char immediately
            if delay > 0:
                time.sleep(delay)
        print()  # Print a newline at the end
        return tokens
    finally:
        model.train(was_training)


def select_device(name):
    """Prefer CUDA, then MPS, then CPU; reject unavailable explicit requests."""
    available = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }
    if name == "auto":
        name = next(device for device in ("cuda", "mps", "cpu") if available[device])
    if not available[name]:
        raise ValueError(f"Requested device {name!r} is unavailable")
    return torch.device(name)


def main():
    """Train on shakespeare.txt, periodically save, and optionally resume."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
    )
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--generate", type=int, default=200)
    parser.add_argument("--checkpoint", default="shakespeare_checkpoint.pt")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the checkpoint instead of starting over",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Custom seed text for generation (defaults to the first training character)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.5,
        help="Sampling temperature (> 0; lower is sharper, higher is more random)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Keep only the k highest-logit tokens before sampling",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling: keep smallest token set with cumulative probability >= p",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Pick the highest-logit token at each step (ignores temperature/top-k/top-p)",
    )
    args = parser.parse_args()

    if args.steps < 0 or args.eval_interval < 1 or args.generate < 0:
        parser.error("steps/generate must be nonnegative and eval-interval positive")
    if args.prompt == "":
        parser.error("--prompt must not be empty")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be a finite number > 0")
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be >= 1")
    if args.top_p is not None and (
        not math.isfinite(args.top_p) or not (0.0 < args.top_p <= 1.0)
    ):
        parser.error("--top-p must be a finite number in (0, 1]")

    torch.manual_seed(42)
    context_length, batch_size = 128, 8

    device = select_device(args.device)
    corpus_path = Path(__file__).resolve().with_name("shakespeare.txt")
    try:
        text = corpus_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        parser.error(f"Could not read {corpus_path}: {error}")
    chars, train, val = prepare_data(text, context_length)

    if args.prompt is None:
        prompt = train[:1].unsqueeze(0).to(device)  # Default: first training character
    else:
        stoi = {char: index for index, char in enumerate(chars)}  # Map char -> token ID
        missing = sorted(set(args.prompt) - set(stoi))  # Check for unknown characters
        if missing:
            raise ValueError(f"Prompt contains characters not in vocabulary: {missing}")
        prompt_ids = [
            stoi[char] for char in args.prompt
        ]  # Encode prompt string into IDs
        prompt = torch.tensor(
            [prompt_ids], dtype=torch.long, device=device
        )  # Shape [1, T_prompt]

    # Record the architecture needed to reconstruct the model.
    model_config = {
        "vocab_size": len(chars),
        "d_model": 128,
        "num_heads": 4,
        "d_ff": 512,
        "num_layers": 4,
        "context_length": context_length,
    }

    model = GPT2(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    train_rng = torch.Generator().manual_seed(42)
    eval_rngs = {
        name: torch.Generator().manual_seed(seed)
        for name, seed in (("train", 43), ("val", 44))
    }

    start_step = 0

    if args.resume:
        # Load on CPU, then copy weights into the model on its device.
        checkpoint = torch.load(
            args.checkpoint,
            map_location="cpu",
            weights_only=True,
        )

        if checkpoint["chars"] != chars:
            raise ValueError("Checkpoint vocabulary differs from the text")

        if checkpoint["model_config"] != model_config:
            raise ValueError("Checkpoint architecture differs from the model")

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

        # Restore the sequence of randomly sampled training windows.
        train_rng.set_state(checkpoint["train_rng"])
        for name, generator in eval_rngs.items():
            generator.set_state(checkpoint["eval_rngs"][name])

        start_step = checkpoint["step"]

        if args.steps < start_step:
            raise ValueError(f"--steps must be at least the saved step {start_step}")

        print(f"Resumed from step {start_step}", flush=True)

    print(
        f"device={device} vocab={len(chars)} train={len(train)} val={len(val)}",
        flush=True,
    )

    writer = SummaryWriter("runs/shakespeare")
    try:
        for step in range(start_step, args.steps + 1):
            if step % args.eval_interval == 0 or step == args.steps:
                losses = estimate_loss(
                    model,
                    {"train": train, "val": val},
                    eval_rngs,
                    batch_size,
                    device,
                )

                writer.add_scalars(
                    "Loss",
                    {"Train": losses["train"], "Validation": losses["val"]},
                    step,
                )
                writer.flush()

                print(
                    f"step {step}: train={losses['train']:.4f} val={losses['val']:.4f}",
                    flush=True,
                )

                # At this point, exactly 'step' optimizer updates are complete.
                if step > 0:
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "step": step,
                            "chars": chars,
                            "model_config": model_config,
                            "train_rng": train_rng.get_state(),
                            "eval_rngs": {
                                name: generator.get_state()
                                for name, generator in eval_rngs.items()
                            },
                        },
                        args.checkpoint,
                    )
                    print(
                        f"Saved {args.checkpoint} at step {step}",
                        flush=True,
                    )

            if step == args.steps:
                break

            x, y = get_batch(train, batch_size, context_length, device, train_rng)

            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, x, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    finally:
        writer.close()

    output = generate(
        model,
        prompt,
        args.generate,
        chars,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        greedy=args.greedy,
        delay=0.05,
    )


if __name__ == "__main__":
    main()
```

### How to Run on Rorqual

Place `shakespeare.txt` in the same folder as `Training_loop.py`, then run:

```bash
cd ~/llm_learning/Training_loop
python -B -u Training_loop.py --device cuda --steps 5000 --eval-interval 200 --checkpoint shakespeare_checkpoint.pt --generate 500
```

To view the logged training and validation curves in TensorBoard on a Rorqual login node:

```bash
tensorboard --logdir runs/shakespeare --host 127.0.0.1 --port 6006 --load_fast=false
```

### Expected Output

Exact floating-point values can vary slightly across hardware and PyTorch builds (excerpt from a 5,000-step H100 run on Rorqual):

```text
device=cuda vocab=65 train=1003854 val=111540
step 0: train=4.1810 val=4.1754
step 200: train=2.5364 val=2.5278
Saved shakespeare_checkpoint.pt at step 200
...
step 4800: train=1.5676 val=1.7483
Saved shakespeare_checkpoint.pt at step 4800
step 5000: train=1.5551 val=1.7406
Saved shakespeare_checkpoint.pt at step 5000
For Herefond and the grace of death.
...
```

---

## 5. Review Checklist

1. Build the vocabulary from the full text first, encode the stream, and split `train`/`val` contiguously (90/10) before slicing windows so no text leaks across splits.
2. In `get_batch`, `y` is always `x` shifted right by 1 token ($y_{b, t} = x_{b, t+1}$ for $0 \le t < T - 1$), so one window of length $T$ trains $T$ next-token predictions in parallel.
3. At step 0, an untrained model should start near $\ln(V)$ ($\approx 4.1744$ for Tiny Shakespeare's $V = 65$).
4. Save `model`, `optimizer`, `step`, `chars`, `model_config`, `train_rng`, and `eval_rngs` in checkpoints, and verify `chars` and `model_config` when passing `--resume` so continued runs remain consistent.
5. Each optimization step runs in strict order: `zero_grad(set_to_none=True)` -> `batch_loss` -> `loss.backward()` -> `clip_grad_norm_(..., 1.0)` -> `optimizer.step()`.
6. Periodic evaluation uses `@torch.no_grad()`, `model.eval()`, separate eval RNGs (`43` and `44`), TensorBoard `SummaryWriter` logging (closed in `finally`), and `try ... finally: model.train(was_training)` to preserve training state.
7. Diverging curves (`train` falling while `val` stalls or rises) signal overfitting.
8. Standard decoding supports `greedy` (`argmax`), `temperature`, `top_k`, and `top_p`, streaming each character with `flush=True`; both `top_k=1` and tiny `top_p` collapse to greedy decoding.
9. Dropout, scaled residual init ($0.02 / \sqrt{2N}$), LR warmup + cosine decay, parameter-grouped AdamW weight decay, BPE, KV cache, and `torch.amp` are deferred to later lessons.
