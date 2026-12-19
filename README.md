# mY-GPT
mY-GPT
Building a GPT-style language model from scratch, then studying how to train it efficiently on CPUs and GPUs.

mY-GPT is a learning and experimentation project built with PyTorch. I started by implementing a small, character-level, decoder-only Transformer to understand the mechanics of language modelling. The project now includes training benchmarks and GPU profiling, with a longer-term goal of understanding modern LLM inference and machine-learning systems.

The emphasis is on understanding the implementation, testing ideas, and measuring performance rather than producing a competitive pretrained language model.
Objectives
- Implement the main components of a GPT-style Transformer and understand their tensor operations.
- Train and sample from a character-level language model using a personal text corpus.
- Compare CPU and GPU training under controlled model and batch configurations.
- Investigate CUDA execution, kernel launches, memory allocation, and performance bottlenecks.
- Extend the project toward modern tokenisation, more efficient inference, and practical GPU optimisation.
  
# What is implemented
The model currently includes:
- Character-level tokenisation, encoding and decoding.
- Learned token and positional embeddings.
- Causal, scaled dot-product self-attention with separate query, key and value projections.
- Multi-head attention with concatenation and an output projection.
- Stacked Transformer blocks with LayerNorm, residual connections and feed-forward networks.
- Dropout, cross-entropy next-token training and the AdamW optimiser.
- Autoregressive text generation, one token at a time.
- CPU/CUDA training benchmarks and PyTorch Profiler traces. I am currently using an old NVIDIA 1050ti GPU for the GPU experiments.

# GPU training experiments
The initial tests use a Dell Inspiron 7567 with an Intel Core i7-7700HQ and an NVIDIA GTX 1050 Ti (4 GB). The GPU environment uses NVIDIA driver 582.78 and PyTorch 2.7.1+cu118.

| Batch size | Tokens/step | CPU benchmark machine | CPU time/step | CPU tokens/s | GPU time/step | GPU tokens/s | GPU speedup | Peak GPU tensor memory |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1,024 | Not measured | — | — | 186.4 ms | 5,492 | — | 93.06 MiB |
| 16 | 2,048 | Dell i7-7700HQ | 1,327.8 ms | 1,542 | 189.6 ms | 10,803 | **7.00×** | 144.58 MiB |
| 32 | 4,096 | Work laptop CPU | 306.2 ms | 13,376 | 211.8 ms | 19,337 | **1.45×** | 252.63 MiB |
