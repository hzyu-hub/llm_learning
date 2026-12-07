---
tags:
  - llm
  - tutorial
  - embeddings
  - foundations
---

# LLM Fundamentals: How Token Embedding & Positional Encoding Work (Stages 4–5)

> **Series:** LLM Serials  
> **Topic:** Input Embedding & Positional Encoding  
> **Goal:** Understand how integer Token IDs are converted into dense vectors with word-order information before entering Transformer attention layers.  
> **Previous:** [01_tokenization](../01_tokenization/README.md)

---

## 1. The Big Picture: Where Do Stages 4–5 Fit?

In Stages 1–3, **Tokenization** turns raw human text into a list of integer Token IDs (like `[40, 3047, 6602, 2860, 0]`). However, Token IDs are just arbitrary dictionary row numbers—`3047` is not mathematically "close" in meaning to `3048`.

Before a Transformer can reason about relationships between words, **Part 2: Input Embedding (Stages 4–5)** translates those IDs into rich geometric vectors that encode both **meaning** and **word order**:

```text
Token IDs ([40, 3047, 6602, 2860, 0])
   │
   ▼
┌─────────────────────────────────────────────────────────┐
│  PART 2: INPUT EMBEDDING (Stages 4–5)                   │
│  4. Token Embedding: Looks up a dense meaning vector    │
│  5. Positional Encoding: Adds word-order coordinates    │
└─────────────────────────────────────────────────────────┘
   │
   ▼  Tensor of shape (seq_len, d_model)
Transformer Attention Layers
```

---

## 2. The 2 Stages of Input Embedding

| Stage       | Name                    | What It Does                                                                                                                                   | Beginner Analogy                                                                                     |
| :---------- | :---------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------- |
| **Stage 4** | **Token Embedding**     | Uses each Token ID as a row index to fetch a learned dense vector of floating-point numbers (`d_model` dimensions).                            | Looking up each word's GPS coordinates on a giant "map of meanings" where related words live nearby. |
| **Stage 5** | **Positional Encoding** | Adds a position-specific vector (`pos = 0, 1, 2, ...`) to each Token Embedding so identical words at different positions get distinct vectors. | Stamping a seat number onto each word so the model knows who acted first and who acted last.         |

---

## 3. Walkthrough 1: Stage 4 — Token Embedding

Suppose a tiny LLM uses **3-dimensional** embeddings (`d_model = 3`; real LLMs like Llama 3 8B use `4,096` dimensions). Imagine those three numbers loosely capture `[Living Thing, Royalty, Masculine/Feminine]`:

| Token | Token ID | Embedding Vector (`d = 3`) |
| :--- | :--- | :--- |
| `"king"` | `1420` | `[0.95, 0.92, 0.85]` |
| `"queen"` | `3891` | `[0.94, 0.91, -0.85]` |
| `"man"` | `582` | `[0.91, 0.12, 0.88]` |
| `"woman"` | `1104` | `[0.90, 0.11, -0.88]` |
| `"apple"` | `7210` | `[0.05, 0.02, 0.01]` |

Two things happen at this stage:

1. **Lookup turns an ID into a vector:** When the tokenizer outputs ID `1420` (`"king"`), the embedding matrix (shape `vocab_size × d_model`) simply returns row `1420`: `[0.95, 0.92, 0.85]`.
2. **Meaning becomes geometry:** Because words used in similar contexts learn similar coordinates, vector arithmetic reflects relationships:
   * `king - man + woman` = `[0.95 - 0.91 + 0.90, 0.92 - 0.12 + 0.11, 0.85 - 0.88 - 0.88]` = **`[0.94, 0.91, -0.91]`**, which lands right next to `"queen"` (`[0.94, 0.91, -0.85]`).
   * Meanwhile, `"apple"` (`[0.05, 0.02, 0.01]`) sits in a completely different region of the space.

---

## 4. Walkthrough 2: Stage 5 — Positional Encoding

Transformers process all tokens in parallel rather than reading left-to-right. Without position information, **`"Dog bites man"`** and **`"Man bites dog"`** would look like the exact same bag of vectors.

To fix this, Stage 5 generates a unique position vector for each slot and **adds it element-wise** to the Token Embedding:

* Suppose `"dog"` always has Token Embedding `[0.8, 0.2, 0.1]`.
* Suppose `pos = 0` has Positional Encoding `[0.0, 1.0, 0.0]`, and `pos = 2` has `[0.9, -0.4, 0.2]`.

Combining Stage 4 + Stage 5 produces two different input vectors for `"dog"` depending on where it appears:

* **`"dog"` at `pos = 0` (subject):** `[0.8 + 0.0, 0.2 + 1.0, 0.1 + 0.0]` = **`[0.8, 1.2, 0.1]`**
* **`"dog"` at `pos = 2` (object):** `[0.8 + 0.9, 0.2 - 0.4, 0.1 + 0.2]` = **`[1.7, -0.2, 0.3]`**

> **Note on Modern LLMs:** Classic Transformers (and GPT-2) add either sinusoidal (`sin`/`cos`) or learned position vectors at the input as shown above. Most modern LLMs (such as Llama and Qwen) instead use **RoPE (Rotary Position Embedding)**, which rotates Query and Key vectors inside the attention layers to encode relative distances.

---

## 5. Hands-On: Test It Yourself in PyTorch

You can verify how `nn.Embedding` combines Stage 4 and Stage 5 with this runnable PyTorch script:

```python
import torch
import torch.nn as nn

torch.manual_seed(42)

# Tiny toy vocabulary & model dimensions
vocab = {"dog": 0, "bites": 1, "man": 2}
vocab_size = len(vocab)
d_model = 4       # Real LLMs use 768 to 4,096+
max_seq_len = 10  # Maximum context length

# Stage 4: Token Embedding lookup table (vocab_size x d_model)
token_embedding = nn.Embedding(vocab_size, d_model)

# Stage 5: Positional Encoding lookup table (max_seq_len x d_model)
pos_embedding = nn.Embedding(max_seq_len, d_model)

def encode_inputs(words):
    # Convert words to Token IDs (Stages 1–3 output)
    token_ids = torch.tensor([vocab[word] for word in words])
    positions = torch.arange(len(words))

    # Stage 4 + Stage 5: Element-wise addition
    tok_vecs = token_embedding(token_ids)
    pos_vecs = pos_embedding(positions)
    return tok_vecs + pos_vecs


sent_1 = encode_inputs(["dog", "bites", "man"])
sent_2 = encode_inputs(["man", "bites", "dog"])

print("Vector for 'dog' at pos=0 (subject):", sent_1[0].detach().numpy().round(3))
print("Vector for 'dog' at pos=2 (object): ", sent_2[2].detach().numpy().round(3))
print("Are they identical?", torch.allclose(sent_1[0], sent_2[2]))
```

---

## 6. Key Takeaways for Review

1. **Embeddings Turn IDs into Meaning:** Stage 4 maps arbitrary Token IDs into a learned geometric space (`vocab_size × d_model`) where related concepts cluster together.
2. **Position Prevents Word-Order Blindness:** Stage 5 injects sequence order so identical tokens at different positions produce distinct vectors.
3. **Ready for Attention:** Once Stages 4–5 output a `(seq_len, d_model)` tensor, those vectors enter the **Transformer Self-Attention** layers to exchange context across the whole sentence.
