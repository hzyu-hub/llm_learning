# LLM Fundamentals: How Byte-Level BPE Tokenization Works (Stages 1–3)

> **Series:** LLM Serials  
> **Topic:** Input Preprocessing & Byte-Level BPE Tokenization  
> **Goal:** Understand how raw human text is translated into integer IDs before entering a Transformer neural network.

---

## 1. The Big Picture: Where Does Tokenization Fit?

Neural networks cannot read letters, words, or punctuation—they only understand numbers. Before a Large Language Model (LLM) like GPT, Llama, or Qwen can predict the next word, your text goes through a two-part preprocessing pipeline:

```text
Raw Text ("I love tokenization!")
   │
   ▼
┌─────────────────────────────────────────────────────────┐
│  PART 1: TOKENIZATION (Stages 1–3)                      │
│  Converts human text into a list of integer Token IDs   │
└─────────────────────────────────────────────────────────┘
   │
   ▼  [40, 3047, 6602, 2860, 0]
┌─────────────────────────────────────────────────────────┐
│  PART 2: INPUT EMBEDDING (Stages 4–5)                   │
│  4. Token Embedding: Looks up a vector for each ID      │
│  5. Positional Encoding: Adds word-order coordinates    │
└─────────────────────────────────────────────────────────┘
   │
   ▼
Transformer Attention Layers
```

This tutorial focuses on **Part 1: Tokenization (Stages 1–3)**, using the industry-standard algorithm known as **Byte-Level Byte-Pair Encoding (Byte-Level BPE)**.

---

## 2. The 3 Stages of Tokenization

Inside a single `tokenizer.encode()` call, three distinct steps happen under the hood:

| Stage | Name | What It Does | Beginner Analogy |
| :--- | :--- | :--- | :--- |
| **Stage 1** | **Byte Encoding** | Converts every character into universal **UTF-8 bytes** (`00`–`FF`). English characters take $1$ byte; Chinese characters take $3$ bytes. | Translating every language into a universal alphabet of $256$ basic building blocks so no character is ever "unknown." |
| **Stage 2** | **BPE Subword Merging** | Glues frequent byte sequences together into common words or reusable word parts (**subwords**), keeping leading spaces attached to English words. | Snapping frequent LEGO bricks together into pre-built chunks (like roots and suffixes) so the model reads faster. |
| **Stage 3** | **Vocabulary Lookup** | Matches each final token piece against a fixed dictionary to replace it with a unique integer **Token ID**. | Looking up each word piece in an official index book to get its ID number. |

---

## 3. Walkthrough 1: English Example

Let's trace the sentence **`"I love tokenization!"`** step by step.

### Stage 1: Text $\rightarrow$ Raw UTF-8 Bytes
First, the text is converted into raw hexadecimal UTF-8 bytes. Notice that a **space** is treated as a real character with the hex byte `20`:

* `"I"` $\rightarrow$ `49` ($1$ byte)
* `" love"` $\rightarrow$ `20 6C 6F 76 65` ($5$ bytes, including the leading space)
* `" tokenization"` $\rightarrow$ `20 74 6F 6B 65 6E 69 7A 61 74 69 6F 6E` ($13$ bytes)
* `"!"` $\rightarrow$ `21` ($1$ byte)

At this stage, our short sentence is **$20$ separate bytes**. Feeding $20$ numbers into the model for a 3-word sentence would be inefficient, so Stage 2 compresses them.

### Stage 2: Bytes $\rightarrow$ Merged Subword Tokens
During tokenizer training, the model analyzed billions of sentences to learn which byte pairs appear together most often. It applies those merge rules to group bytes into meaningful chunks:

1. `49` $\rightarrow$ **`"I"`** *(common standalone word)*
2. `20 6C 6F 76 65` $\rightarrow$ **`" love"`** *(leading space + common verb merged into one unit)*
3. `20 74 6F 6B 65 6E` $\rightarrow$ **`" token"`** *(leading space + common root word)*
4. `69 7A 61 74 69 6F 6E` $\rightarrow$ **`"ization"`** *(common suffix shared with words like "organization")*
5. `21` $\rightarrow$ **`"!"`** *(punctuation stays separate)*

Instead of $20$ raw bytes, the sentence is compressed into **$5$ clean tokens**:
```python
["I", " love", " token", "ization", "!"]
```

### Stage 3: Tokens $\rightarrow$ Integer Token IDs
Finally, the tokenizer looks up each of those $5$ pieces in its vocabulary table (typically $50,000$ to $200,000$ entries) and returns their integer IDs:

| Position ($pos$) | Token String | Token ID |
| :--- | :--- | :--- |
| **0** | `"I"` | `40` |
| **1** | `" love"` | `3047` |
| **2** | `" token"` | `6602` |
| **3** | `"ization"` | `2860` |
| **4** | `"!"` | `0` |

**Final Output of Stages 1–3:** `[40, 3047, 6602, 2860, 0]`

---

## 4. Walkthrough 2: Chinese Example

Because Byte-Level BPE starts from raw UTF-8 bytes, it handles non-English languages seamlessly without needing spaces between words. Let's trace **`"我喜欢猫。"`** (*"I like cats."*):

### Stage 1: Text $\rightarrow$ Raw UTF-8 Bytes
Each Chinese character and full-width punctuation mark takes **$3$ bytes** in UTF-8 ($5 \times 3 = 15$ bytes total):

* `"我"` (`U+6211`) $\rightarrow$ `E6 88 91`
* `"喜"` (`U+559C`) $\rightarrow$ `E5 96 9C`
* `"欢"` (`U+6B22`) $\rightarrow$ `E6 AC A2`
* `"猫"` (`U+732B`) $\rightarrow$ `E7 8C AB`
* `"。"` (`U+3002`) $\rightarrow$ `E3 80 82`

### Stage 2 & Stage 3: BPE Merging & Vocabulary Lookup
Modern multilingual tokenizers merge the $3$ bytes of each common character into a single token—and even merge frequent multi-character words like `"喜欢"` ($6$ bytes) into **one single token**:

| Position ($pos$) | Merged Token | Underlying UTF-8 Bytes | Example Token ID |
| :--- | :--- | :--- | :--- |
| **0** | `"我"` | `E6 88 91` ($3$ bytes) | `16342` |
| **1** | `"喜欢"` | `E5 96 9C E6 AC A2` ($6$ bytes) | `54891` |
| **2** | `"猫"` | `E7 8C AB` ($3$ bytes) | `72948` |
| **3** | `"。"` | `E3 80 82` ($3$ bytes) | `1811` |

**Final Output of Stages 1–3:** `[16342, 54891, 72948, 1811]`

---

## 5. Hands-On: Test It Yourself in Python

You can inspect all three stages on any sentence using OpenAI's `tiktoken` library:

```python
import tiktoken

# Load a modern multilingual BPE tokenizer (used by GPT-4o)
enc = tiktoken.get_encoding("o200k_base")


def inspect_tokenization(text):
    # Stage 1: Raw UTF-8 bytes
    raw_bytes = text.encode("utf-8")

    # Stages 2 & 3: BPE merge + Vocabulary ID lookup
    token_ids = enc.encode(text)
    token_pieces = [enc.decode_single_token_bytes(tid) for tid in token_ids]

    print(f"Input Text:   {text}")
    print(f"Stage 1 (UTF-8 Hex): {' '.join(f'{b:02X}' for b in raw_bytes)}")
    print(f"Stage 2 (Subwords):  {[p.decode('utf-8', errors='replace') for p in token_pieces]}")
    print(f"Stage 3 (Token IDs): {token_ids}\n")


inspect_tokenization("I love tokenization!")
inspect_tokenization("我喜欢猫。")
```

---

## 6. Key Takeaways for Review

1. **No Unknown Words (`<UNK>`):** Because Stage 1 breaks all text down into $256$ possible byte values, a Byte-Level BPE tokenizer can encode any language, emoji, or code snippet without failing.
2. **Spaces Are Part of Tokens:** In English, `"love"` and `" love"` (with a leading space `0x20`) are two different tokens with different Token IDs.
3. **Subwords Balance Efficiency and Flexibility:** Common words stay whole (`" love"`), while rare or long words split into familiar roots and suffixes (`" token"` + `"ization"`).
4. **What Happens Next:** Once Stages 1–3 output the integer list (e.g., `[40, 3047, 6602, 2860, 0]`), those IDs enter **Stage 4 (Token Embedding)** to become dense vectors.