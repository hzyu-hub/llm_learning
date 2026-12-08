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

    model = GPT2LMHeadModel.from_pretrained(
        model_id, use_safetensors=True, attn_implementation="eager"
    )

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
