"""Train an educational GPT-2-style character model on real UTF-8 text.

This is a small model trained from scratch, not exact pretrained GPT-2:
character tokens replace byte-pair tokens, and attention has no biases/dropout.
Run: python3 -B train_gpt2.py --device auto --steps 1000
Use --text corpus.txt to read your own text instead of Tiny Shakespeare.
"""

import argparse
import math
import time
from pathlib import Path
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F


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


TEXT_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load_text(path=None):
    """Read the complete corpus into memory, without caching a download."""
    if path is not None:
        return Path(path).read_text(encoding="utf-8")
    with urlopen(TEXT_URL, timeout=30) as response:
        return response.read().decode("utf-8")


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
def generate(model, prompt, count, chars, temperature=0.5, delay=0.0):
    """Preserve the prompt and sample using only the latest context window."""
    was_training = model.training
    model.eval()
    try:
        tokens = prompt
        print("\n" + "".join(chars[i] for i in prompt[0].tolist()), end="", flush=True)
        for _ in range(count):
            logits = model(tokens[:, -model.context_length :])[:, -1, :]
            next_token = torch.multinomial((logits / temperature).softmax(-1), 1)
            tokens = torch.cat((tokens, next_token), dim=1)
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
    """Train on real text, periodically save, and optionally resume."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="Optional UTF-8 corpus path")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
    )
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--generate", type=int, default=200)
    parser.add_argument("--checkpoint", default="gpt2_checkpoint.pt")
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
    args = parser.parse_args()

    if args.steps < 0 or args.eval_interval < 1 or args.generate < 0:
        parser.error("steps/generate must be nonnegative and eval-interval positive")
    if args.prompt == "":
        parser.error("--prompt must not be empty")

    torch.manual_seed(42)
    context_length, batch_size = 128, 8

    device = select_device(args.device)
    chars, train, val = prepare_data(load_text(args.text), context_length)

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

    for step in range(start_step, args.steps + 1):
        if step % args.eval_interval == 0 or step == args.steps:
            losses = estimate_loss(
                model,
                {"train": train, "val": val},
                eval_rngs,
                batch_size,
                device,
            )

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

    output = generate(model, prompt, args.generate, chars, delay=0.05)


if __name__ == "__main__":
    main()
