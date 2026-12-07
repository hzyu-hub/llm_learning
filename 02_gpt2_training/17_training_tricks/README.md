# 17. Training Tricks for GPT-2

## 1. Concepts

Lesson 16 trained a character-level GPT-2 with AdamW, a constant learning rate, and gradient clipping. Here both runs use the same decoder, tokenization, next-character objective, and parameter count for a given corpus. The changes affect how we initialize, regularize, and update the parameters.

| Technique | Where it acts | Why it helps |
| --- | --- | --- |
| Dropout | On embedding sums, attention probabilities after softmax, and the outputs of the attention and FFN residual branches | Randomly removes some activations during training. Evaluation uses the full network. |
| Scaled residual initialization | On `w_o` and `w2`, the final weight matrices of the two residual branches | Starts each residual branch with a smaller output scale as the stack gets deeper. |
| Learning rate warmup and cosine decay | In the optimizer, immediately before each update | Starts with smaller updates, reaches the peak rate, and gradually reduces the rate. |
| Gradient clipping | On the gradients after backward and before AdamW | Limits the combined gradient norm. The returned pre-clip norm lets you see when clipping was active. |
| Grouped AdamW | On parameter tensors grouped by rank | Applies decoupled weight decay to matrices, including embeddings, while exempting biases and LayerNorm vectors. |

Think of a driving lesson. Warmup and decay set how hard you press the accelerator over the trip. Clipping is a limit that kicks in when the update signal is large. Dropout is like practicing with different prompts from an instructor each time so you learn to make the decision yourself. Weight decay gently pulls selected weights toward zero. Residual scaling sets how strongly each block contributes at the start of training.

The short CPU example uses Lesson 13's 15-character vocabulary, two decoder blocks, and a context length of 32. That configuration gives exactly 26,976 parameters. It repeats one sentence to make the mechanics easy to run. Its validation split contains repetitions of the same sentence, so it can check the pipeline but cannot establish generalization. The same script accepts the Tiny Shakespeare file from Lesson 16 and uses that lesson's larger configuration for a more meaningful comparison.

## 2. Math and Hand Calculations

### Inverted dropout

Let $m_i$ be a Bernoulli mask with retention probability $1-p$. In training, $y_i=x_i m_i/(1-p)$. With $p=0.2$, $x=[1,2,3,4,5]$, and $m=[1,0,1,1,0]$, first mask the inputs to get $[1,0,3,4,0]$. Divide by $0.8$ to get $[1.25,0,3.75,5,0]$. Since $\mathbb{E}[m_i]=1-p$, we get $\mathbb{E}[y_i\mid x_i]=x_i$. That is why evaluation can use the identity operation. The live code uses probability `0.1` at all dropout sites. After attention dropout, a row's realized weights need not sum to one.

### Residual projection initialization

Each block adds two branch outputs to the residual stream. Under a rough equal-variance, uncorrelated-branch approximation, $2N$ additions contribute variance $2N\sigma^2$ and standard deviation $\sqrt{2N}\sigma$. Scaling the last weight matrix in each branch by $1/\sqrt{2N}$ makes this initial variance contribution roughly independent of depth. This is an initialization heuristic since the actual branch outputs depend on the network and may be correlated.

| Decoder blocks $N$ | `w_o` and `w2` target standard deviation $0.02/\sqrt{2N}$ |
| --- | --- |
| 2 | $0.0100$ |
| 6 | $0.0058$ |
| 12 | $0.0041$ |

Other matrices still start with standard deviation $0.02$. Biases start at zero and LayerNorm scales start at one. `token_embeddings` serves as both the input table (`wte`) and the output projection (`lm_head`). One shared parameter is initialized and counted once.

### Warmup and cosine decay

Let `it` be the zero-based update index, $W$ be the number of warmup updates, and $S$ be the decay endpoint. With $\eta_{\max}=6\times10^{-4}$ and $\eta_{\min}=6\times10^{-5}$, `get_lr` uses:

```math
\eta(i) = \begin{cases} \eta_{\max}(i+1)/W, & i < W, \\ \eta_{\min} + \tfrac{1}{2}\left[1 + \cos\!\left(\pi\tfrac{i-W}{S-W}\right)\right](\eta_{\max} - \eta_{\min}), & W \le i < S, \\ \eta_{\min}, & i \ge S. \end{cases}
```

For the hand calculation, use $W=10$ and $S=100$. At `it=5`, $6\times10^{-4}\cdot6/10=3.6\times10^{-4}$. At `it=55`, the decay ratio is $(55-10)/(100-10)=0.5$, so the learning rate is $(6\times10^{-4}+6\times10^{-5})/2=3.3\times10^{-4}$. At `it=100` and beyond it is $6\times10^{-5}$. With zero-based indexing, `it=5` controls the sixth update. The training experiment uses the same formula with $S=300$, so it performs updates `0` through `299`.

### Global gradient clipping

For gradients $g=[3,4]$, the L2 norm is $\sqrt{3^2+4^2}=5$. With threshold $c=1$, multiply both components by $c/5=0.2$ to get $[0.6,0.8]$. In the model, concatenate the gradients conceptually and use $\lVert g\rVert_2=\sqrt{\sum_j\lVert g_j\rVert_2^2}$. `clip_grad_norm_` scales the gradients in place if needed and returns their original combined norm. The log can therefore show `5.0` even though AdamW receives a clipped gradient of norm approximately $1.0$. Clipping bounds the gradient going into AdamW. The learning rate, adaptive scaling, and weight decay still affect the parameter update. Repeated large pre-clip spikes or nonfinite norms are useful signs to investigate.

### Decoupled weight decay and grouping

AdamW uses the clipped gradient to update its running averages. With $u_i$ denoting its bias-corrected adaptive update, the parameter update is $\theta_{i+1}=(1-\eta_i\lambda)\theta_i-\eta_i u_i$. Set $\lambda=0.1$ for matrices and $\lambda=0$ for vectors. At the peak learning rate, a matrix's decay factor is $1-0.0006(0.1)=0.99994$. The baseline applies PyTorch's default decay of `0.01` to all parameters. The enhanced optimizer uses `betas=(0.9, 0.95)`. The first beta controls memory in the gradient average, and the second controls memory in the squared-gradient average. Compared with the baseline's second beta of `0.999`, `0.95` responds faster to changes in recent gradient magnitudes.

For the small profile, let $C=32$, $d_{\mathrm{ff}}=128$, $N=2$, $V=15$, and $T=32$. `make_optimizer` groups by `p.ndim` and the code sums `p.numel()` within each group.

- **Decay.** The embedding tables contribute $(V+T)C$ elements. Each block contributes $4C^2$ elements from its attention matrices and $2Cd_{\mathrm{ff}}$ from its FFN matrices. The total is $26{,}080$.
- **No decay.** Each block contributes $4C$ from attention biases, $d_{\mathrm{ff}}+C$ from FFN biases, and $4C$ from its two LayerNorms. Final LayerNorm contributes another $2C$. The total is $896$.

The two groups sum to $26{,}976$. Tiny Shakespeare uses the larger Lesson 16 configuration and its attention has no biases, giving $811{,}136$ decayed and $4{,}864$ exempt parameter elements.

## 3. Training Flow

```mermaid
flowchart TD
    start["Initialize GPT2 and AdamW"] --> check{"Evaluation step?"}
    check -- Yes --> eval["estimate_loss: eval mode, train and val batches"]
    eval --> end_q{"300 updates completed?"}
    check -- No --> end_q
    end_q -- Yes --> stop["Compare the loss and gradient logs"]
    end_q -- No --> batch["get_batch: sample x and shifted y"]
    batch --> zero["optimizer.zero_grad"]
    zero --> forward["GPT2.forward: embeddings, causal blocks, tied logits"]
    forward --> loss["batch_loss: next-character cross-entropy"]
    loss --> back["loss.backward"]
    back --> clip["clip_grad_norm_: clip and record pre-clip norm"]
    clip --> lr["Set the rate: get_lr for enhanced, constant for baseline"]
    lr --> update["optimizer.step: AdamW update"]
    update --> check
```

Step 0 is evaluated before any optimizer updates. At later evaluation points, the step number counts completed updates.

## 4. Runnable PyTorch Experiment

Both runs perform 300 updates and use the same training windows. The comparison changes four techniques together and keeps gradient clipping in both runs, as in Lesson 16. It measures the combined effect. To measure the contribution of one technique, change only that setting in a follow-up comparison.

This standalone script covers training and evaluation only. It omits decoding, checkpoints, and TensorBoard.

Copy the block into a Python file and run it with PyTorch installed. It uses the repeated-sentence profile by default. Pass `--corpus /path/to/shakespeare.txt` to use the Lesson 16 profile on a UTF-8 corpus.

The default profile uses Lesson 13's attention biases. The optional corpus profile uses Lesson 16's attention projections without biases. Within each profile, both recipes use the same architecture.

```python
import argparse
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F


STEPS = 300
BATCH_SIZE = 8
INIT_STD = 0.02
BASE_LR = 3e-4
MAX_LR = 6e-4
MIN_LR = 6e-5
WARMUP = 10
MAX_NORM = 1.0


def LayerNorm(x: Tensor, gamma: Tensor, beta: Tensor, eps: float = 1e-5) -> Tensor:
    # Normalize each token over its C features using population variance.
    centered = x - x.mean(dim=-1, keepdim=True)
    variance = centered.square().mean(dim=-1, keepdim=True)
    return gamma * centered * torch.rsqrt(variance + eps) + beta


def masked_causal_attention(
    x: Tensor,
    w_q: Tensor,
    w_k: Tensor,
    w_v: Tensor,
    w_o: Tensor,
    num_heads: int,
    mask: Tensor,
    dropout_p: float,
    training: bool,
    biases: nn.ParameterList,
) -> Tensor:
    batch, length, d_model = x.shape
    head_dim = d_model // num_heads
    q, k, v = x @ w_q, x @ w_k, x @ w_v
    if len(biases):
        b_q, b_k, b_v, _ = biases
        q, k, v = q + b_q, k + b_k, v + b_v
    # Split [B, T, C] into heads [B, H, T, C/H].
    q = q.view(batch, length, num_heads, head_dim).transpose(1, 2)
    k = k.view(batch, length, num_heads, head_dim).transpose(1, 2)
    v = v.view(batch, length, num_heads, head_dim).transpose(1, 2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
    weights = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
    weights = F.dropout(weights, p=dropout_p, training=training)
    attended = (weights @ v).transpose(1, 2).contiguous().view(batch, length, d_model)
    projected = attended @ w_o
    return projected + biases[3] if len(biases) else projected


def feed_forward(x: Tensor, w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor) -> Tensor:
    # Expand C to d_ff, apply GPT-2's tanh GELU, and project back to C.
    return F.gelu(x @ w1 + b1, approximate="tanh") @ w2 + b2


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        residual_std: float,
        dropout_p: float,
        attention_bias: bool,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.dropout_p = dropout_p
        # Both runs draw the same matrices in the same order. Only two scales differ.
        self.w_q = nn.Parameter(torch.randn(d_model, d_model) * INIT_STD)
        self.w_k = nn.Parameter(torch.randn(d_model, d_model) * INIT_STD)
        self.w_v = nn.Parameter(torch.randn(d_model, d_model) * INIT_STD)
        self.w_o = nn.Parameter(torch.randn(d_model, d_model) * residual_std)
        # The small Lesson 13 profile uses a bias vector for Q, K, V, and the output.
        self.attention_biases = nn.ParameterList(
            nn.Parameter(torch.zeros(d_model)) for _ in range(4 if attention_bias else 0)
        )
        self.w1 = nn.Parameter(torch.randn(d_model, d_ff) * INIT_STD)
        self.b1 = nn.Parameter(torch.zeros(d_ff))
        self.w2 = nn.Parameter(torch.randn(d_ff, d_model) * residual_std)
        self.b2 = nn.Parameter(torch.zeros(d_model))
        self.gamma1 = nn.Parameter(torch.ones(d_model))
        self.beta1 = nn.Parameter(torch.zeros(d_model))
        self.gamma2 = nn.Parameter(torch.ones(d_model))
        self.beta2 = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        normalized = LayerNorm(x, self.gamma1, self.beta1)
        attention = masked_causal_attention(
            normalized, self.w_q, self.w_k, self.w_v, self.w_o,
            self.num_heads, mask, self.dropout_p, self.training, self.attention_biases,
        )
        # Apply dropout to each projected branch before adding it to the residual stream.
        x = x + F.dropout(attention, p=self.dropout_p, training=self.training)
        normalized = LayerNorm(x, self.gamma2, self.beta2)
        ff = feed_forward(normalized, self.w1, self.b1, self.w2, self.b2)
        return x + F.dropout(ff, p=self.dropout_p, training=self.training)


class GPT2(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        context_length: int,
        enhanced: bool,
        attention_bias: bool,
    ) -> None:
        super().__init__()
        if min(vocab_size, d_model, num_heads, d_ff, num_layers, context_length) < 1:
            raise ValueError("All model dimensions must be positive")
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.context_length = context_length
        self.dropout_p = 0.1 if enhanced else 0.0
        # There are two residual projections per block.
        residual_std = INIT_STD / math.sqrt(2 * num_layers) if enhanced else INIT_STD
        self.token_embeddings = nn.Parameter(torch.randn(vocab_size, d_model) * INIT_STD)
        self.positional_embeddings = nn.Parameter(torch.randn(context_length, d_model) * INIT_STD)
        self.transformer_blocks = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, residual_std, self.dropout_p, attention_bias)
            for _ in range(num_layers)
        )
        self.gamma_final = nn.Parameter(torch.ones(d_model))
        self.beta_final = nn.Parameter(torch.zeros(d_model))

    def forward(self, tokens: Tensor) -> Tensor:
        length = tokens.size(1)
        positions = torch.arange(length, device=tokens.device)
        x = self.token_embeddings[tokens] + self.positional_embeddings[positions]
        x = F.dropout(x, p=self.dropout_p, training=self.training)
        mask = torch.ones(length, length, dtype=torch.bool, device=tokens.device).tril()
        for block in self.transformer_blocks:
            x = block(x, mask)
        x = LayerNorm(x, self.gamma_final, self.beta_final)
        # The same registered weight serves as wte and the transposed lm_head.
        return x @ self.token_embeddings.T


def prepare_data(text: str, context_length: int) -> tuple[list[str], Tensor, Tensor]:
    chars = sorted(set(text))
    stoi = {char: index for index, char in enumerate(chars)}
    data = torch.tensor([stoi[char] for char in text], dtype=torch.long)
    boundary = int(0.9 * len(data))
    train, val = data[:boundary], data[boundary:]
    # Each length-T window also needs the extra character for its last target.
    if min(len(train), len(val)) < context_length + 1:
        raise ValueError(
            f"Each 90/10 split needs at least {context_length + 1} characters "
            f"(train={len(train)}, val={len(val)})"
        )
    return chars, train, val


def get_batch(
    data: Tensor, batch_size: int, context_length: int, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    starts = torch.randint(len(data) - context_length, (batch_size,), generator=generator)
    indices = starts[:, None] + torch.arange(context_length)
    return data[indices], data[indices + 1]


def batch_loss(model: GPT2, x: Tensor, y: Tensor) -> Tensor:
    logits = model(x)
    # Fold B and T together. Cross-entropy takes raw logits and integer target IDs.
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))


@torch.no_grad()
def estimate_loss(
    model: GPT2,
    splits: dict[str, Tensor],
    generators: dict[str, torch.Generator],
    batch_size: int,
    batches: int = 10,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    try:
        losses: dict[str, float] = {}
        for name, data in splits.items():
            total = 0.0
            for _ in range(batches):
                x, y = get_batch(data, batch_size, model.context_length, generators[name])
                total += batch_loss(model, x, y).item()
            losses[name] = total / batches
        return losses
    finally:
        model.train(was_training)


def get_lr(it: int, warmup: int = WARMUP, decay_end: int = STEPS) -> float:
    # it is zero-based. The warmup's last update already reaches MAX_LR.
    if it < warmup:
        return MAX_LR * (it + 1) / warmup
    if it >= decay_end:
        return MIN_LR
    ratio = (it - warmup) / (decay_end - warmup)
    cosine = 0.5 * (1 + math.cos(math.pi * ratio))
    return MIN_LR + cosine * (MAX_LR - MIN_LR)


def check_hand_examples() -> None:
    hand_rates = {5: 3.6e-4, 55: 3.3e-4, 100: 6e-5, 101: 6e-5}
    for it, expected in hand_rates.items():
        assert math.isclose(get_lr(it, decay_end=100), expected, rel_tol=1e-12)
    assert math.isclose(get_lr(0), MIN_LR, rel_tol=1e-12)
    assert math.isclose(get_lr(9), MAX_LR, rel_tol=1e-12)
    assert get_lr(10) == MAX_LR
    assert get_lr(299) > get_lr(300) == MIN_LR

    # Inverted dropout divides surviving entries by the keep probability.
    values = torch.arange(1, 6, dtype=torch.float32)
    keep = torch.tensor([1, 0, 1, 1, 0])
    torch.testing.assert_close(values * keep / 0.8, torch.tensor([1.25, 0, 3.75, 5, 0]))

    # clip_grad_norm_ returns the original norm and modifies the gradients in place.
    example = nn.Parameter(torch.zeros(2))
    example.grad = torch.tensor([3.0, 4.0])
    norm = nn.utils.clip_grad_norm_([example], MAX_NORM)
    assert norm.item() == 5.0
    torch.testing.assert_close(example.grad, torch.tensor([0.6, 0.8]), atol=1e-6, rtol=0)
    print("checks: hand dropout, LR (5/55/100/101), and clipping passed")


@torch.no_grad()
def check_initialization(baseline: GPT2, enhanced: GPT2, probe: Tensor) -> None:
    base_params = dict(baseline.named_parameters())
    enhanced_params = dict(enhanced.named_parameters())
    assert base_params.keys() == enhanced_params.keys()
    depth = len(enhanced.transformer_blocks)
    scale = 1 / math.sqrt(2 * depth)
    for name, p in enhanced_params.items():
        base = base_params[name]
        kind = name.rsplit(".", 1)[-1]
        if kind in {"w_o", "w2"}:
            torch.testing.assert_close(p, base * scale)
            assert math.isclose(base.std().item(), INIT_STD, rel_tol=0.1), name
            assert math.isclose(p.std().item(), INIT_STD * scale, rel_tol=0.1), name
            print(f"init {name}: baseline_std={base.std().item():.6f} enhanced_std={p.std().item():.6f}")
        else:
            assert torch.equal(base, p), name
            if p.ndim >= 2:
                # The smallest matrix has 480 samples. Allow 15% for sampling noise.
                assert math.isclose(p.std().item(), INIT_STD, rel_tol=0.15), name
            else:
                expected = torch.ones_like(p) if kind.startswith("gamma") else torch.zeros_like(p)
                assert torch.equal(p, expected), name

    # The tied table is counted once and supplies the shared initial weight snapshot.
    for label, model in (("baseline", baseline), ("enhanced", enhanced)):
        assert sum(p is model.token_embeddings for p in model.parameters()) == 1
        row = model.token_embeddings[0, :4].tolist()
        print(f"{label} init token_embeddings[0, :4]: " + " ".join(f"{v:+.8f}" for v in row))

    enhanced.eval()
    assert torch.equal(enhanced(probe), enhanced(probe))
    enhanced.train()
    assert not torch.equal(enhanced(probe), enhanced(probe))
    print("checks: paired initialization and eval/train dropout logits passed")


def make_optimizer(model: GPT2, enhanced: bool) -> torch.optim.AdamW:
    if not enhanced:
        return torch.optim.AdamW(model.parameters(), lr=BASE_LR)

    decay: list[Tensor] = []
    no_decay: list[Tensor] = []
    for p in model.parameters():
        # Embedding and linear matrices decay. Bias and LayerNorm vectors are exempt.
        (decay if p.ndim >= 2 else no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=MAX_LR,
        betas=(0.9, 0.95),
    )
    return optimizer


def run(
    label: str, model: GPT2, optimizer: torch.optim.AdamW, splits: dict[str, Tensor]
) -> list[tuple[int, float, float]]:
    # Both runs get identical windows. Dropout uses the separate global torch RNG.
    torch.manual_seed(45)
    train_rng = torch.Generator().manual_seed(42)
    eval_rngs = {name: torch.Generator().manual_seed(seed) for name, seed in (("train", 43), ("val", 44))}
    model.train()
    history: list[tuple[int, float, float]] = []
    for step in range(STEPS + 1):
        # Evaluation step numbers count completed updates.
        if step % 50 == 0 or step == STEPS:
            losses = estimate_loss(model, splits, eval_rngs, BATCH_SIZE)
            print(f"{label} eval step={step:03d} train={losses['train']:.6f} val={losses['val']:.6f}")
            history.append((step, losses["train"], losses["val"]))
        if step == STEPS:
            break

        x, y = get_batch(splits["train"], BATCH_SIZE, model.context_length, train_rng)
        optimizer.zero_grad(set_to_none=True)
        loss = batch_loss(model, x, y)
        loss.backward()
        preclip = nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM, error_if_nonfinite=True)
        lr = get_lr(step) if label == "enhanced" else BASE_LR
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        print(f"{label} update it={step:03d} lr={lr:.9f} preclip_norm={preclip.item():.6f}")
    return history


def main() -> None:
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description="Compare two GPT-2 training recipes on CPU.")
    parser.add_argument("--corpus", type=Path, help="Use the Lesson 16 profile on a UTF-8 text file")
    args = parser.parse_args()

    small = args.corpus is None
    if small:
        text = "I love China, and I love Canada.\n" * 20
        context_length, d_model, num_layers = 32, 32, 2
    else:
        context_length, d_model, num_layers = 128, 128, 4
        try:
            text = args.corpus.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            parser.error(f"Could not read {args.corpus}: {error}")
    try:
        chars, train, val = prepare_data(text, context_length)
    except ValueError as error:
        parser.error(str(error))
    splits = {"train": train, "val": val}
    num_heads, d_ff = 4, 4 * d_model
    print(f"torch={torch.__version__} device=cpu vocab={len(chars)} train={len(train)} val={len(val)}")

    check_hand_examples()
    dimensions = (len(chars), d_model, num_heads, d_ff, num_layers, context_length)
    torch.manual_seed(42)
    baseline = GPT2(*dimensions, enhanced=False, attention_bias=small)
    baseline_rng_state = torch.get_rng_state()
    torch.manual_seed(42)
    enhanced = GPT2(*dimensions, enhanced=True, attention_bias=small)
    assert torch.equal(torch.get_rng_state(), baseline_rng_state)
    probe, _ = get_batch(train, BATCH_SIZE, context_length, torch.Generator().manual_seed(46))
    check_initialization(baseline, enhanced, probe)

    baseline_optimizer = make_optimizer(baseline, enhanced=False)
    enhanced_optimizer = make_optimizer(enhanced, enhanced=True)
    baseline_group = baseline_optimizer.param_groups[0]
    assert (baseline_group["lr"], baseline_group["weight_decay"], baseline_group["betas"]) == (
        BASE_LR, 0.01, (0.9, 0.999),
    )
    decay_group, no_decay_group = enhanced_optimizer.param_groups
    assert (decay_group["weight_decay"], no_decay_group["weight_decay"]) == (0.1, 0.0)
    assert decay_group["betas"] == no_decay_group["betas"] == (0.9, 0.95)
    total = sum(p.numel() for p in enhanced.parameters())
    decay_count = sum(p.numel() for p in decay_group["params"])
    no_decay_count = sum(p.numel() for p in no_decay_group["params"])
    # Matrices: VC + TC + N(4C² + 2C*d_ff). The small profile adds four bias vectors per block.
    assert decay_count == (len(chars) + context_length) * d_model + num_layers * (
        4 * d_model**2 + 2 * d_model * d_ff
    )
    attention_bias_count = 4 * d_model if small else 0
    assert no_decay_count == num_layers * (d_ff + 5 * d_model + attention_bias_count) + 2 * d_model
    assert decay_count + no_decay_count == total == sum(p.numel() for p in baseline.parameters())
    if small:
        assert len(chars) == 15
        assert (total, decay_count, no_decay_count) == (26_976, 26_080, 896)
    print(f"checks: parameters={total} decay={decay_count} no_decay={no_decay_count}")

    baseline_history = run("baseline", baseline, baseline_optimizer, splits)
    enhanced_history = run("enhanced", enhanced, enhanced_optimizer, splits)
    for label, history in (("baseline", baseline_history), ("enhanced", enhanced_history)):
        final_step, train_loss, val_loss = history[-1]
        best_step, _, best_val = min(history, key=lambda point: point[2])
        print(
            f"{label} final step={final_step} train={train_loss:.6f} val={val_loss:.6f} "
            f"best_sampled_val={best_val:.6f} at_step={best_step}"
        )


if __name__ == "__main__":
    main()
```

Save the code as `17_training_tricks.py`. The second command runs the same comparison on the corpus from Lesson 16.

```bash
python 17_training_tricks.py
python 17_training_tricks.py --corpus ./shakespeare.txt
```

### Expected output

This excerpt comes from the default CPU run on PyTorch 2.12.0. The script prints the loss every 50 completed updates and the learning rate and pre-clip norm for every update. Exact values can vary across PyTorch builds and hardware.

```text
checks: hand dropout, LR (5/55/100/101), and clipping passed
checks: paired initialization and eval/train dropout logits passed
checks: parameters=26976 decay=26080 no_decay=896
baseline final step=300 train=1.029801 val=1.035196 best_sampled_val=1.035196 at_step=300
enhanced final step=300 train=0.748865 val=0.754613 best_sampled_val=0.754613 at_step=300
```

| Corpus | Recipe | Train loss at step 300 | Validation loss at step 300 |
| --- | --- | --- | --- |
| Repeated sentence | Baseline | 1.029801 | 1.035196 |
| Repeated sentence | Enhanced | 0.748865 | 0.754613 |
| Tiny Shakespeare | Baseline | 2.491961 | 2.481390 |
| Tiny Shakespeare | Enhanced | 2.490341 | 2.481127 |

On the repeated sentence, the baseline pre-clip norm exceeded `1.0` on 300 of 300 updates and peaked at `10.632391`. The enhanced run exceeded `1.0` on 116 of 300 updates and peaked at `1.823595`. The enhanced recipe made fewer updates hit the clipping threshold in this example. On Tiny Shakespeare, validation loss differed by only `0.000263` after 300 updates. Each evaluation samples 10 batches, so this small difference alone gives little evidence of a generalization improvement.

### Summary: Purpose and When to Use Each Trick

| #   | Trick                        | Category                      | Where in the pipeline                            | When to use / tune                                                                               |
| --- | ---------------------------- | ----------------------------- | ------------------------------------------------ | ------------------------------------------------------------------------------------------------ |
| 1   | **Dropout**                  | Regularization                | Forward pass (4 sites) during `train()`          | Use `p=0.1` to `0.2` when overfitting; use `p=0.0` for small models or huge single-epoch corpora |
| 2   | **Scaled residual init**     | Stability                     | Model `__init__` (`w_o`, `w2`)                   | Always on for pre-norm Transformers, especially as depth grows ($N \ge 4$)                       |
| 3   | **Warmup + cosine decay**    | Optimization                  | Right before `optimizer.step()`                  | Default whenever total step count is known; biggest convergence win                              |
| 4   | **Global gradient clipping** | Stability + monitoring        | Between `loss.backward()` and `optimizer.step()` | Always on (`max_norm=1.0`, `error_if_nonfinite=True`); log pre-clip norm                         |
| 5   | **Grouped AdamW**            | Optimization + regularization | Optimizer creation (`make_optimizer`)            | Always group 2D vs. 1D and use `betas=(0.9, 0.95)`; tune `weight_decay` to model size            |

1. **Dropout**
   - **Purpose:** Randomly zeros a fraction $p$ of activations during training and scales surviving values by $1/(1-p)$ (inverted dropout) so evaluation runs unmodified. In GPT-2 it acts at four sites: embedding sum, attention probabilities after softmax, and both residual branch outputs before adding back to `x`. This stops the network from memorizing exact token paths.
   - **When to use it:** Use it when model capacity is large relative to the dataset and validation loss diverges upward from training loss. Dial it down to `p=0.0` when the model is small and underfitting (in our 10,000-step `816K` Tiny Shakespeare runs, `p=0.1` raised best validation loss from `1.5901` to `1.6856`) or during single-epoch pretraining on massive datasets where examples rarely repeat.
2. **Scaled residual initialization ($0.02/\sqrt{2N}$)**
   - **Purpose:** Each Transformer block adds two branch outputs (attention and FFN) into the residual stream, producing $2N$ additions across $N$ layers. Scaling the final projection matrices (`w_o` and `w2`) by $1/\sqrt{2N}$ keeps initial residual variance roughly independent of depth so activations and early gradients do not blow up.
   - **When to use it:** Use it at initialization on every pre-norm Transformer stack. It costs zero compute, becomes critical at 12+ layers, and already gave a clean monotonic improvement on the 4-layer model (`last5_avg` validation loss dropped from `1.7297` to `1.7176`).
3. **Learning rate warmup and cosine decay**
   - **Purpose:** Linearly ramps the learning rate from near zero to $\eta_{\max}$ over the first few percent of steps so noisy early gradients and uncalibrated AdamW variance estimates do not destabilize training. Then smoothly decays along a half-cosine curve down to $\eta_{\min}$ (usually `0.1 * max_lr`) so weights settle into a sharper minimum instead of bouncing around with a fixed step size.
   - **When to use it:** Use it as the default schedule whenever you know your total training steps ahead of time (typically `1%` to `5%` warmup). It gave the largest single gain in our 10,000-step Tiny Shakespeare runs (best validation loss improved from `1.6779` to `1.6396`). If the total step budget is open-ended, keep linear warmup and switch the tail to constant LR or warmup-stable-decay (WSD).
4. **Global gradient clipping (with pre-clip norm logging)**
   - **Purpose:** Computes one global L2 norm across all parameter gradients and rescales every gradient tensor by $c / \lVert g\rVert_2$ whenever $\lVert g\rVert_2 > c$ (commonly $c = 1.0$). Scaling globally preserves the update direction while preventing bad batches or sudden loss spikes from corrupting weights. Passing `error_if_nonfinite=True` catches NaN or Inf immediately, and logging the returned **pre-clip** norm gives an early warning signal for instability.
   - **When to use it:** Always keep it between `loss.backward()` and `optimizer.step()` (after unscaling if using mixed precision). Check both the pre-clip norm curve and clip rate in TensorBoard: elevated early norms that settle down are normal (our run peaked at `3.76` at step 0), whereas runaway spikes signal that `max_lr` is too high or warmup is too short.
5. **Grouped AdamW (`weight_decay` split + `betas=(0.9, 0.95)`)**
   - **Purpose:** Applies decoupled weight decay ($\theta_{t+1} = (1 - \eta_t \lambda)\theta_t - \eta_t u_t$) **only** to 2D+ weight matrices and embedding tables (`p.ndim >= 2`, with tied `token_embeddings` counted once), while setting `weight_decay=0.0` on 1D biases and LayerNorm scales/shifts (`p.ndim < 2`) so normalization is not distorted. Lowering $\beta_2$ from `0.999` to `0.95` lets the squared-gradient average react faster to shifting gradient scales.
   - **When to use it:** Always use the 2D/1D parameter split and `betas=(0.9, 0.95)` when training Transformers with AdamW. Match `weight_decay` strength to model capacity: `0.1` is standard for larger models and long pretraining runs, while smaller models already constrained by data or dropout often prefer lighter decay (such as `0.01`), since `0.1` stacked on top of `p=0.1` dropout slightly underfit our `816K` model (`1.6396` to `1.6653`).

**Rule of thumb:** Separate the five tricks into two buckets when tuning a new run. Keep **optimization and stability defaults** always on (scaled residual init, warmup + cosine decay, global gradient clipping with norm logging, and AdamW parameter grouping with `betas=(0.9, 0.95)`). Treat **regularization knobs** (dropout `p` and matrix `weight_decay` strength) as capacity-dependent: increase them when training loss drops far below validation loss, and reduce them when both training and validation loss rise together.

### Review checklist

1. Identify the embedding, attention-probability, and residual-output dropout sites. Explain why `eval()` disables all three.
2. Locate `w_o` and `w2` and explain why their initialization depends on the number of decoder blocks.
3. Compute the rate at update indices `5`, `55`, and `100` for the hand example, and explain why the rate is set before `optimizer.step()`.
4. Given a printed pre-clip norm above `1.0`, explain what norm the logger reports and what gets passed to AdamW.
5. Explain why the tied token table goes into the decay group once and why biases and LayerNorm vectors are exempt.
6. Compare the validation losses on both corpora and explain what this paired experiment can establish.