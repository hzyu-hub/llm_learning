import torch
from torch import nn


def masked_multi_head_attention(x, w_q, w_k, w_v, w_o, num_heads):
    """Run causal multi-head self_attention on decoder token vectors."""
    batch_size, seq_length, d_model = x.shape
    head_dim = d_model // num_heads

    # Project tokens into queries, keys, and values
    q = x @ w_q  # (batch_size, seq_length, d_model)
    k = x @ w_k  # (batch_size, seq_length, d_model)
    v = x @ w_v  # (batch_size, seq_length, d_model)

    # Split heads
    q = q.reshape(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
    k = k.reshape(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
    v = v.reshape(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)

    # Compute scaled attention scores
    scores = (q @ k.transpose(-2, -1)) / torch.sqrt(
        torch.tensor(head_dim, dtype=torch.float32)
    )  # (batch, heads, tokens, tokens)

    # Apply causal mask to prevent attending to future tokens
    future_mask = torch.triu(
        torch.ones(seq_length, seq_length, dtype=torch.bool, device=x.device),
        diagonal=1,
    )
    scores = scores.masked_fill(future_mask, float("-inf"))

    # Apply softmax to get attention weights
    attn_weights = torch.softmax(scores, dim=-1)  # (batch, heads, tokens, tokens)

    # Compute the weighted sum of value vectors
    head_output = attn_weights @ v  # (batch, heads, tokens, head_dim)

    # Concatenate heads
    combined = head_output.transpose(1, 2).reshape(
        batch_size, seq_length, d_model
    )  # (batch, tokens, d_model)

    # Project back to the original feature space
    output = combined @ w_o  # (batch, tokens, d_model)

    return output, attn_weights


def residual_connection_and_layer_norm(x, sublayer_output, gamma, beta, eps=1e-6):
    """Apply residual connection followed by layer normalization."""
    x = x + sublayer_output  # Residual connection
    mean = x.mean(dim=-1, keepdim=True)
    variance = (x - mean).pow(2).mean(dim=-1, keepdim=True)
    normalized = (x - mean) / torch.sqrt(variance + eps)
    normalized = gamma * normalized + beta  # Scale and shift

    return normalized


def cross_attention(x, encoder_output, w_q, w_k, w_v, w_o, num_heads):
    """Run cross-attention between decoder input and encoder output."""
    batch_size, seq_length, d_model = x.shape
    head_dim = d_model // num_heads

    # Project decoder tokens into queries
    q = x @ w_q  # (batch_size, seq_length, d_model)

    # Project encoder output into keys and values
    k = encoder_output @ w_k  # (batch_size, encoder_seq_length, d_model)
    v = encoder_output @ w_v  # (batch_size, encoder_seq_length, d_model)

    # Split heads
    q = q.reshape(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
    k = k.reshape(batch_size, -1, num_heads, head_dim).transpose(1, 2)
    v = v.reshape(batch_size, -1, num_heads, head_dim).transpose(1, 2)

    # Compute scaled attention scores
    scores = (q @ k.transpose(-2, -1)) / torch.sqrt(
        torch.tensor(head_dim, dtype=torch.float32)
    )  # (batch, heads, tokens, encoder_tokens)

    # Apply softmax to get attention weights
    attn_weights = torch.softmax(
        scores, dim=-1
    )  # (batch, heads, tokens, encoder_tokens)

    # Compute the weighted sum of value vectors
    head_output = attn_weights @ v  # (batch, heads, tokens, head_dim)

    # Concatenate heads
    combined = head_output.transpose(1, 2).reshape(
        batch_size, seq_length, d_model
    )  # (batch, tokens, d_model)

    # Project back to the original feature space
    output = combined @ w_o  # (batch, tokens, d_model)

    return output, attn_weights


def feed_forward_network(x, w1, b1, w2, b2):
    """Apply a forward feed-forward network to the input."""
    # First linear transformation
    x = x @ w1 + b1  # (batch_size, seq_length, d_ff)
    # Apply ReLU activation
    x = torch.relu(x)  # (batch_size, seq_length, d_ff)
    # Second linear transformation
    x = x @ w2 + b2  # (batch_size, seq_length, d_model)
    return x


class DecoderBlock(nn.Module):
    """A single block of the Transformer decoder."""

    def __init__(self, encoder_output, d_model, num_heads, d_ff):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_ff = d_ff
        self.encoder_output = encoder_output

        # Initialize weights for masked multi-head attention
        self.w_q = nn.Parameter(torch.randn(d_model, d_model))
        self.w_k = nn.Parameter(torch.randn(d_model, d_model))
        self.w_v = nn.Parameter(torch.randn(d_model, d_model))
        self.w_o = nn.Parameter(torch.randn(d_model, d_model))

        # Initialize weights for cross-attention
        self.w_q_cross = nn.Parameter(torch.randn(d_model, d_model))
        self.w_k_cross = nn.Parameter(torch.randn(d_model, d_model))
        self.w_v_cross = nn.Parameter(torch.randn(d_model, d_model))
        self.w_o_cross = nn.Parameter(torch.randn(d_model, d_model))

        self.self_attn_gamma = nn.Parameter(torch.ones(d_model))
        self.self_attn_beta = nn.Parameter(torch.zeros(d_model))

        self.cross_attn_gamma = nn.Parameter(torch.ones(d_model))
        self.cross_attn_beta = nn.Parameter(torch.zeros(d_model))

        # Initialize weights for feed-forward network
        self.w1 = nn.Parameter(torch.randn(d_model, d_ff))
        self.b1 = nn.Parameter(torch.zeros(d_ff))
        self.w2 = nn.Parameter(torch.randn(d_ff, d_model))
        self.b2 = nn.Parameter(torch.zeros(d_model))

        self.ff_gamma = nn.Parameter(torch.ones(d_model))
        self.ff_beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        # Apply masked multi-head attention
        attn_output, attn_weights = masked_multi_head_attention(
            x, self.w_q, self.w_k, self.w_v, self.w_o, self.num_heads
        )

        # Apply residual connection and layer normalization
        x = residual_connection_and_layer_norm(
            x, attn_output, self.self_attn_gamma, self.self_attn_beta
        )

        # Cross_attention
        output, attn_weights = cross_attention(
            x,
            self.encoder_output,
            self.w_q_cross,
            self.w_k_cross,
            self.w_v_cross,
            self.w_o_cross,
            self.num_heads,
        )

        # Apply residual connection and layer normalization
        x = residual_connection_and_layer_norm(
            x, output, self.cross_attn_gamma, self.cross_attn_beta
        )

        # Apply feed-forward network
        ff_output = feed_forward_network(x, self.w1, self.b1, self.w2, self.b2)

        # Apply residual connection and layer normalization
        x = residual_connection_and_layer_norm(
            x, ff_output, self.ff_gamma, self.ff_beta
        )

        return x, attn_weights
