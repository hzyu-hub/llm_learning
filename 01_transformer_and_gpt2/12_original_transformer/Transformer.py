import math

import torch
from torch import nn
from torch.nn import functional as F


def attention(q, k, v, w_o, num_heads, causal=False):
    """COmpute multi-head attention with optional causal masking."""

    batch_size, seq_length, d_model = q.shape
    head_dim = d_model // num_heads

    # Split heads
    q = q.reshape(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
    k = k.reshape(batch_size, k.size(1), num_heads, head_dim).transpose(1, 2)
    v = v.reshape(batch_size, v.size(1), num_heads, head_dim).transpose(1, 2)

    # Compute scaled attention scores
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(
        head_dim
    )  # (batch, heads, tokens, tokens)

    if causal:
        # Mark future positions; keep current and earlier positions visible
        future_mask = torch.triu(
            torch.ones(seq_length, seq_length, dtype=torch.bool, device=q.device),
            diagonal=1,
        )
        # Block future position before softmax
        scores = scores.masked_fill(future_mask, float("-inf"))

    # Apply softmax to get attention weights
    attn_weights = F.softmax(scores, dim=-1)  # (batch, heads, tokens, tokens)

    # Compute the weighted sum of value vectors.
    head_output = attn_weights @ v  # (batch, heads, tokens, head_dim)

    # Concatenate the heads
    combined = head_output.transpose(1, 2).reshape(batch_size, seq_length, d_model)

    # Apply the output projection
    output = combined @ w_o  # (batch, tokens, d_model)

    return output, attn_weights


def multi_head_attention(x, w_q, w_k, w_v, w_o, num_heads):
    """Run multi-head self_attention on token vectors."""
    q = x @ w_q  # (batch_size, seq_length, d_model)
    k = x @ w_k  # (batch_size, seq_length, d_model)
    v = x @ w_v  # (batch_size, seq_length, d_model)

    return attention(q, k, v, w_o, num_heads)


def masked_multi_head_attention(x, w_q, w_k, w_v, w_o, num_heads):
    """Run causal multi-head self_attention on decoder token vectors."""
    q = x @ w_q  # (batch_size, seq_length, d_model)
    k = x @ w_k  # (batch_size, seq_length, d_model)
    v = x @ w_v  # (batch_size, seq_length, d_model)

    return attention(q, k, v, w_o, num_heads, causal=True)


def cross_attention(x, context, w_q, w_k, w_v, w_o, num_heads):
    """Run multi-head cross-attention on token vectors."""
    q = x @ w_q  # (batch_size, seq_length, d_model)
    k = context @ w_k  # (batch_size, context_length, d_model)
    v = context @ w_v  # (batch_size, context_length, d_model)

    return attention(q, k, v, w_o, num_heads)


def residual_connection_and_layer_norm(x, sublayer_output, gamma, beta, eps=1e-5):
    """Apply residual connection and layer normalization."""
    # Residual connection
    x = x + sublayer_output

    # Layer normalization
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    normalized_x = (x - mean) / torch.sqrt(var + eps)

    # Scale and shift
    output = gamma * normalized_x + beta

    return output


def feed_forward_network(x, w1, b1, w2, b2):
    """Apply a feed-forward network to the input."""
    # First linear transformation followed by ReLU activation
    hidden = F.relu(x @ w1 + b1)

    # Second linear transformation
    output = hidden @ w2 + b2

    return output


def weight(in_dim, out_dim):
    """Initialize a trainable projection with ReLU activation."""
    return nn.Parameter(torch.randn(in_dim, out_dim) / math.sqrt(in_dim))


class EncoderBlock(nn.Module):
    """A single encoder block consisting of multi-head attention and feed-forward network."""

    def __init__(self, d_model, num_heads, d_ff):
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

        self.gamma = nn.Parameter(torch.ones(2, d_model))
        self.beta = nn.Parameter(torch.zeros(2, d_model))
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        # Multi-head attention sublayer
        attention_output, _ = multi_head_attention(
            x, self.w_q, self.w_k, self.w_v, self.w_o, self.num_heads
        )

        add_and_norm1 = residual_connection_and_layer_norm(
            x, self.dropout(attention_output), self.gamma[0], self.beta[0]
        )

        # Feed-forward network sublayer
        ff_output = feed_forward_network(
            add_and_norm1, self.w1, self.b1, self.w2, self.b2
        )

        add_and_norm2 = residual_connection_and_layer_norm(
            add_and_norm1, self.dropout(ff_output), self.gamma[1], self.beta[1]
        )

        return add_and_norm2


class DecoderBlock(nn.Module):
    """A single decoder block consisting of masked multi-head attetion, cross_attention, and feed-forward network."""

    def __init__(self, encoder_output, d_model, num_heads, d_ff):
        super().__init__()
        self.encoder_output = encoder_output
        self.num_heads = num_heads

        self.w_q = weight(d_model, d_model)
        self.w_k = weight(d_model, d_model)
        self.w_v = weight(d_model, d_model)
        self.w_o = weight(d_model, d_model)

        self.w_q_cross = weight(d_model, d_model)
        self.w_k_cross = weight(d_model, d_model)
        self.w_v_cross = weight(d_model, d_model)
        self.w_o_cross = weight(d_model, d_model)

        self.w1 = weight(d_model, d_ff)
        self.b1 = nn.Parameter(torch.zeros(d_ff))
        self.w2 = weight(d_ff, d_model)
        self.b2 = nn.Parameter(torch.zeros(d_model))

        self.gamma = nn.Parameter(torch.ones(3, d_model))
        self.beta = nn.Parameter(torch.zeros(3, d_model))
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, encoder_output=None):
        if encoder_output is None:
            encoder_output = self.encoder_output

        # Masked multi-head attention sublayer
        masked_attention_output, _ = masked_multi_head_attention(
            x, self.w_q, self.w_k, self.w_v, self.w_o, self.num_heads
        )

        add_and_norm1 = residual_connection_and_layer_norm(
            x, self.dropout(masked_attention_output), self.gamma[0], self.beta[0]
        )

        # Cross-attention sublayer
        cross_attention_output, cross_weights = cross_attention(
            add_and_norm1,
            encoder_output,
            self.w_q_cross,
            self.w_k_cross,
            self.w_v_cross,
            self.w_o_cross,
            self.num_heads,
        )

        add_and_norm2 = residual_connection_and_layer_norm(
            add_and_norm1,
            self.dropout(cross_attention_output),
            self.gamma[1],
            self.beta[1],
        )

        # Feed-forward network sublayer
        ff_output = feed_forward_network(
            add_and_norm2, self.w1, self.b1, self.w2, self.b2
        )

        add_and_norm3 = residual_connection_and_layer_norm(
            add_and_norm2, self.dropout(ff_output), self.gamma[2], self.beta[2]
        )

        return add_and_norm3, cross_weights


class Transformer(nn.Module):
    """A simple Transformer model with encoder and decoder blocks."""

    def __init__(self, vocab_size):
        super().__init__()
        self.d_model = 32
        self.embedding = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embedding.weight, std=1.0 / math.sqrt(self.d_model))

        self.dropout = nn.Dropout(0.1)
        self.encoder = nn.ModuleList(
            EncoderBlock(self.d_model, num_heads=4, d_ff=64) for _ in range(6)
        )
        self.decoder = nn.ModuleList(
            DecoderBlock(None, self.d_model, num_heads=4, d_ff=64) for _ in range(6)
        )

    def embed(self, ids):
        """Add sinusolidal positions to scaled token embeddings."""
        x = self.embedding(ids) * math.sqrt(self.d_model)
        positions = torch.arange(ids.size(1), dtype=x.dtype, device=x.device)[:, None]
        features = torch.arange(0, self.d_model, 2, dtype=x.dtype, device=x.device)

        # Each adjacent sine and cosine pair shares an angle.
        angles = positions / 10000 ** (features / self.d_model)
        pe = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)

        return self.dropout(x + pe)

    def encode(self, source_ids):
        """Run the encoder on the source token IDs."""
        memory = self.embed(source_ids)
        for block in self.encoder:
            memory = block(memory)
        return memory

    def decode(self, target_ids, memory):
        """Run the decoder on the target token IDs and encoder memory."""
        x = self.embed(target_ids)
        for block in self.decoder:
            x, _ = block(x, memory)

        # Reuse the embedding matrix as the vocabulary projection
        return x @ self.embedding.weight.T

    def forward(self, source_ids, target_ids):
        """Run the full Transformer model on source and target token IDs."""
        memory = self.encode(source_ids)
        output = self.decode(target_ids, memory)
        return output


torch.manual_seed(7)
torch.set_num_threads(1)

vocab = ["<BOS>", "<EOS>", "wo", "ai", "Zhongguo", "I", "love", "China"]
source_ids = torch.tensor([[vocab.index(token) for token in ("wo", "ai", "Zhongguo")]])

target = torch.tensor(
    [[vocab.index(token) for token in ("<BOS>", "I", "love", "China", "<EOS>")]]
)

bos, eos = vocab.index("<BOS>"), vocab.index("<EOS>")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

source_ids, target = source_ids.to(device), target.to(device)

# Shift the target once to get the decoder inputs and next-token labels.
target_ids, labels = target[:, :-1], target[:, 1:]
model = Transformer(len(vocab)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop
for _ in range(400):
    optimizer.zero_grad()
    logits = model(source_ids, target_ids)
    loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), label_smoothing=0.1)
    loss.backward()
    optimizer.step()


# Test the model by generating a translation from the source sentence.
model.eval()
with torch.no_grad():
    memory = model.encode(source_ids)
    logits = model.decode(target_ids, memory)

    # check the love query at position 2 and the China key at position 3
    block = model.decoder[0]
    _, weights = masked_multi_head_attention(
        model.embed(target_ids),
        block.w_q,
        block.w_k,
        block.w_v,
        block.w_o,
        block.num_heads,
    )

    blocked = weights[0, :, 2, 3]  # (heads)
    assert torch.all(blocked == 0)
    print("Encoder memory:", tuple(memory.shape))
    print("Training logits:", tuple(logits.shape))
    print("Masked weights:", blocked.tolist())

    # Reuse the source memory and append one predicted token at a time
    prefix = torch.tensor([[bos]], device=device)
    for _ in range(labels.size(1)):
        next_id = model.decode(prefix, memory)[:, -1].argmax(dim=-1, keepdim=True)
        prefix = torch.cat((prefix, next_id), dim=1)
        if next_id.item() == eos:
            break

    print("Generated:", " ".join(vocab[i] for i in prefix[0].tolist()))
    assert torch.equal(prefix, target)
