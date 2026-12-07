"""Train a character-level GPT-2-style model on Tiny Shakespeare.

Run: python3 -B -u 02_gpt2_training/17_training_tricks/Training_loop.py --device cuda --steps 2000 --generate 500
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


def masked_causal_attention(x, w_q, w_k, w_v, w_o, num_heads, mask, *, training):
    """Attend to allowed positions (True in the shared 2D causal mask)."""
    batch, length, d_model = x.shape
    head_dim = d_model // num_heads
    q = (x @ w_q).view(batch, length, num_heads, head_dim).transpose(1, 2)
    k = (x @ w_k).view(batch, length, num_heads, head_dim).transpose(1, 2)
    v = (x @ w_v).view(batch, length, num_heads, head_dim).transpose(1, 2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
    weights = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
    weights = F.dropout(weights, p=0.1, training=training)
    attended = (weights @ v).transpose(1, 2).contiguous().view(batch, length, d_model)
    return attended @ w_o


def feed_forward(x, w1, b1, w2, b2):
    """Apply two explicit matrix multiplications with GPT-2's tanh GELU."""
    return F.gelu(x @ w1 + b1, approximate="tanh") @ w2 + b2


class TransformerBlock(nn.Module):
    """Use pre-normalization and residual connections for both sublayers."""

    def __init__(self, d_model, num_heads, d_ff, residual_std=0.02):
        super().__init__()
        self.num_heads = num_heads
        self.w_q = nn.Parameter(torch.randn(d_model, d_model) * 0.02)
        self.w_k = nn.Parameter(torch.randn(d_model, d_model) * 0.02)
        self.w_v = nn.Parameter(torch.randn(d_model, d_model) * 0.02)
        self.w_o = nn.Parameter(torch.randn(d_model, d_model) * residual_std)
        self.w1 = nn.Parameter(torch.randn(d_model, d_ff) * 0.02)
        self.b1 = nn.Parameter(torch.zeros(d_ff))
        self.w2 = nn.Parameter(torch.randn(d_ff, d_model) * residual_std)
        self.b2 = nn.Parameter(torch.zeros(d_model))
        self.gamma1 = nn.Parameter(torch.ones(d_model))
        self.beta1 = nn.Parameter(torch.zeros(d_model))
        self.gamma2 = nn.Parameter(torch.ones(d_model))
        self.beta2 = nn.Parameter(torch.zeros(d_model))

    def forward(self, x, mask):
        normalized = LayerNorm(x, self.gamma1, self.beta1)
        attention = masked_causal_attention(
            normalized,
            self.w_q,
            self.w_k,
            self.w_v,
            self.w_o,
            self.num_heads,
            mask,
            training=self.training,
        )
        x = x + F.dropout(attention, p=0.1, training=self.training)
        normalized = LayerNorm(x, self.gamma2, self.beta2)
        ff = feed_forward(normalized, self.w1, self.b1, self.w2, self.b2)
        x = x + F.dropout(ff, p=0.1, training=self.training)
        return x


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
        residual_std = 0.02 / math.sqrt(2 * num_layers)
        self.token_embeddings = nn.Parameter(torch.randn(vocab_size, d_model) * 0.02)
        self.positional_embeddings = nn.Parameter(
            torch.randn(context_length, d_model) * 0.02
        )
        self.transformer_blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, num_heads, d_ff, residual_std)
                for _ in range(num_layers)
            ]
        )
        self.gamma_final = nn.Parameter(torch.ones(d_model))
        self.beta_final = nn.Parameter(torch.zeros(d_model))

    def forward(self, tokens):
        length = tokens.size(1)
        positions = torch.arange(length, device=tokens.device)
        x = self.token_embeddings[tokens] + self.positional_embeddings[positions]
        x = F.dropout(x, p=0.1, training=self.training)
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


def get_lr(step, warmup_steps, decay_steps, max_lr, min_lr):
    """Return the scheduled learning rate using linear warmup and cosine decay."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps  # Linear ramp up to max_lr
    if step >= decay_steps:
        return min_lr  # Hold at min_lr after cosine decay ends
    ratio = (step - warmup_steps) / (
        decay_steps - warmup_steps
    )  # Decay progress in [0, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * ratio))  # Smooth weight from 1 down to 0
    return min_lr + cosine * (max_lr - min_lr)  # Interpolate between max_lr and min_lr


def make_optimizer(model, lr, weight_decay=0.1, betas=(0.9, 0.95)):
    """Build AdamW with weight decay on 2D matrices only and exempt 1D parameters."""
    decay = []  # 2D weight matrices and embedding tables
    no_decay = []  # 1D biases and LayerNorm scale/shift vectors
    for param in model.parameters():
        if not param.requires_grad:
            continue  # Skip frozen parameters if any exist
        if param.ndim >= 2:
            decay.append(param)  # Apply decoupled weight decay to matrices
        else:
            no_decay.append(param)  # Keep biases and LayerNorm vectors unpenalized

    decay_count = sum(p.numel() for p in decay)  # Total decayed parameter elements
    no_decay_count = sum(p.numel() for p in no_decay)  # Total exempt parameter elements
    print(
        f"optimizer groups: decay={len(decay)} tensors ({decay_count:,} params), "
        f"no_decay={len(no_decay)} tensors ({no_decay_count:,} params)",
        flush=True,
    )

    param_groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=1e-8)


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
    corpus_path = Path(__file__).resolve().parents[2] / "data" / "shakespeare.txt"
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
    max_lr = 6e-4  # Peak learning rate after warmup
    min_lr = 6e-5  # Floor learning rate (10% of max_lr)
    warmup_steps = 500  # Linear warmup over the first 5% of 10,000 steps
    max_norm = 1.0  # Clip gradients to this norm to avoid instability
    weight_decay = 0.1  # Stronger L2 shrinkage on 2D matrices only
    betas = (0.9, 0.95)  # Standard LLM AdamW moments (faster beta2 adaptation)
    optimizer = make_optimizer(model, lr=max_lr, weight_decay=weight_decay, betas=betas)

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

    writer = SummaryWriter("runs/shakespeare_adamw_grouped")
    clipped_steps = 0
    total_updates = 0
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

                clip_pct = (
                    100.0 * clipped_steps / total_updates if total_updates > 0 else 0.0
                )

                print(
                    f"step {step}: train={losses['train']:.4f} val={losses['val']:.4f} clipped={clip_pct:.1f}%",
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
            grad_norm = nn.utils.clip_grad_norm_(
                model.parameters(), max_norm, error_if_nonfinite=True
            ).item()
            total_updates += 1
            if grad_norm > max_norm:
                clipped_steps += 1
            lr = get_lr(
                step, warmup_steps, args.steps, max_lr, min_lr
            )  # Compute LR for this update
            for group in optimizer.param_groups:
                group["lr"] = (
                    lr  # Update all groups (stays compatible with grouped AdamW later)
                )
            if step % 20 == 0 or step == args.steps - 1:
                writer.add_scalar(
                    "LR", lr, step
                )  # Log enough points to see the warmup ramp clearly
                writer.add_scalar("GradNorm/PreClip", grad_norm, step)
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
