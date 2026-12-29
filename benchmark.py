import os
import time
import torch

from bigram_model import BiagramLanguageModel
<<<<<<< HEAD
from torch.profiler import profile, record_function, ProfilerActivity
=======
from torch.profiler import profiler, ProfilerActivity
>>>>>>> a570e8a (Updated the multihead for  better parallelization on the gpu)


# 1. Configuration
torch.manual_seed(1337)

device = os.environ.get("BENCH_DEVICE", "cpu").lower()

vocab_size = 160
<<<<<<< HEAD
batch_size = 1
=======
batch_size = 32
>>>>>>> a570e8a (Updated the multihead for  better parallelization on the gpu)
block_size = 128
n_embd = 192
n_head = 4
n_layer = 4
dropout = 0.0

warmup_steps = 10
measured_steps = 100

if device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA not available")

# 2. Create the model
model = BiagramLanguageModel(
    vocab_size, n_embd, block_size,
    n_head, n_layer, dropout
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=3e-4
)

# 3. Create synthetic training data
data = torch.randint(
    0, vocab_size, (batch_size, block_size + 1)
)

xb = data[:, :-1].contiguous().to(device)
yb = data[:, 1:].contiguous().to(device)

# 4. Training step
def train_step():
    optimizer.zero_grad(set_to_none=True)

    logits, loss = model(xb, yb)
    loss.backward()
    optimizer.step()

    return loss

# 5. Warm-up
for _ in range(warmup_steps):
    loss = train_step()

if device == "cuda":
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

# 6. Measure training time
start = time.perf_counter()

for _ in range(measured_steps):
    loss = train_step()

if device == "cuda":
    torch.cuda.synchronize()

elapsed = time.perf_counter() - start

# 7. Results
tokens = measured_steps * batch_size * block_size

print(f"Device: {device}")
print(f"PyTorch: {torch.__version__}")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Elapsed time: {elapsed:.4f} seconds")
print(f"Time per step: {elapsed/measured_steps:.4f} s")
print(f"Steps per second: {measured_steps/elapsed:.2f}")
print(f"Tokens per second: {tokens/elapsed:.2f}")
print(f"Final loss: {loss.item():.4f}")

if device == "cuda":
    memory = torch.cuda.max_memory_allocated() / 1024**2
    print(f"Peak GPU tensor memory: {memory:.2f} MiB")

if device == "cuda":
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        for _ in range(3):
            loss = train_step()
    print("GPU profiling results:")

    gpu_table_str = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15)

    with open("gpt_profile_gpu.txt", "w") as f:
        f.write(gpu_table_str)

    cpu_table_str = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15)
    with open("gpt_profile_cpu.txt", "w") as f:
        f.write(cpu_table_str)

    prof.export_chrome_trace("gpt_trace.json")
