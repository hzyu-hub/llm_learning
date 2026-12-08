# llm_learning

Hands-on LLM implementation and study notes organized by learning phase. Each lesson folder pairs the study note (`README.md`) with its corresponding code and cluster scripts.

## Phase 1: Transformer and GPT-2 Architecture

| Lesson | Topic | Notes | Code |
| --- | --- | --- | --- |
| 01 | Tokenization | [README](./01_transformer_and_gpt2/01_tokenization/README.md) | [Tokenization.py](./01_transformer_and_gpt2/01_tokenization/Tokenization.py) |
| 02 | Embeddings | [README](./01_transformer_and_gpt2/02_embeddings/README.md) | [Embedding.py](./01_transformer_and_gpt2/02_embeddings/Embedding.py) |
| 03 | Self-Attention | [README](./01_transformer_and_gpt2/03_self_attention/README.md) | [Self_Attention.py](./01_transformer_and_gpt2/03_self_attention/Self_Attention.py) |
| 04 | Multi-Head Attention | [README](./01_transformer_and_gpt2/04_multi_head_attention/README.md) | [Multi_Head_Attention.py](./01_transformer_and_gpt2/04_multi_head_attention/Multi_Head_Attention.py) |
| 05 | Residual Connections and LayerNorm | [README](./01_transformer_and_gpt2/05_residual_connections_and_layernorm/README.md) | [Residual_Connection_LayerNorm.py](./01_transformer_and_gpt2/05_residual_connections_and_layernorm/Residual_Connection_LayerNorm.py) |
| 06 | Feed-Forward Network | [README](./01_transformer_and_gpt2/06_feed_forward_network/README.md) | [Feed_Forward_Network.py](./01_transformer_and_gpt2/06_feed_forward_network/Feed_Forward_Network.py) |
| 07 | ReLU and GELU | [README](./01_transformer_and_gpt2/07_relu_and_gelu/README.md) | Notes only |
| 08 | Encoder Block | [README](./01_transformer_and_gpt2/08_encoder_block/README.md) | [Encoder_Block.py](./01_transformer_and_gpt2/08_encoder_block/Encoder_Block.py) |
| 09 | Encoder Stack | [README](./01_transformer_and_gpt2/09_encoder_stack/README.md) | Notes only |
| 10 | Masked Multi-Head Attention | [README](./01_transformer_and_gpt2/10_masked_multi_head_attention/README.md) | [Masked_multihead_attention.py](./01_transformer_and_gpt2/10_masked_multi_head_attention/Masked_multihead_attention.py) |
| 11 | Decoder Block | [README](./01_transformer_and_gpt2/11_decoder_block/README.md) | [Decoder_Block.py](./01_transformer_and_gpt2/11_decoder_block/Decoder_Block.py) |
| 12 | Original Transformer | [README](./01_transformer_and_gpt2/12_original_transformer/README.md) | [Transformer.py](./01_transformer_and_gpt2/12_original_transformer/Transformer.py) |
| 13-15 | GPT-2 Architecture and Decoding | [README](./01_transformer_and_gpt2/13_14_15_gpt2/README.md) | [GPT-2.py](./01_transformer_and_gpt2/13_14_15_gpt2/GPT-2.py), [train.slurm.example](./01_transformer_and_gpt2/13_14_15_gpt2/train.slurm.example) |

## Phase 2: GPT-2 Training

| Lesson | Topic | Notes | Code |
| --- | --- | --- | --- |
| 16 | Training Loop | [README](./02_gpt2_training/16_training_loop/README.md) | Shared cumulative script in Lesson 17 |
| 17 | Training Tricks | [README](./02_gpt2_training/17_training_tricks/README.md) | [Training_loop.py](./02_gpt2_training/17_training_tricks/Training_loop.py), [train.slurm.example](./02_gpt2_training/17_training_tricks/train.slurm.example) |
| 18 | Load GPT-2 124M Weights | [README](./02_gpt2_training/18_load_gpt2_weights/README.md) | [load_gpt2_weights.py](./02_gpt2_training/18_load_gpt2_weights/load_gpt2_weights.py) |

## Shared Data

- [`data/love.txt`](./data/love.txt): Tiny repeated-sentence corpus for fast GPT-2 sanity checks.
- [`data/shakespeare.txt`](./data/shakespeare.txt): Character-level Shakespeare corpus used in Phase 2 training experiments.
