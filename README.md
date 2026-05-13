<p align="center">
  <img src="assets/daedalus_img.png" alt="Daedalus logo" width="180">
</p>

<div align="center">

# Daedalus

### A deep learning library built from first principles in C++17, CUDA, and Python.

Daedalus is a compact deep learning library with a C++17/CUDA backend and a
Python API exposed through pybind11. It includes a tensor runtime, dynamic
autograd, neural-network modules, optimizers, CUDA kernels, mixed precision
training, checkpointing, and single-node distributed training support.

</div>

## About

Daedalus is a systems ML project designed to make the internals of a training
stack visible and inspectable. The codebase covers tensor storage, autograd,
kernel dispatch, Python bindings, optimizer behavior, checkpointing, profiling,
and distributed training primitives.

Core areas:

- Tensor storage, shape, stride, dtype, device, views, and broadcasting.
- Dynamic autograd with graph traversal, gradient accumulation, retained graph
  support, and CUDA-aware backward paths.
- CPU and CUDA kernels for tensor, neural-network, reduction, loss, and
  optimizer paths.
- Mixed precision training with FP32 master weights, dynamic loss scaling, and
  finite-gradient checks.
- cuBLAS-backed FP16/BF16 matmul dispatch on supported CUDA devices, with custom
  CUDA kernels as fallbacks.
- Single-node distributed training support through local multiprocessing and
  optional NCCL backends.
- Trusted local checkpoint save/load for model state, optimizer state, and
  metadata.

## Why Daedalus

| Area | What Daedalus demonstrates |
| --- | --- |
| Tensor runtime | Shape/stride metadata, storage views, dtype/device dispatch, broadcasting, and non-contiguous handling. |
| Autograd | Dynamic graph construction, reverse traversal, gradient accumulation, graph cleanup, and broadcast-gradient reduction. |
| CUDA systems | Handwritten kernels, shared-memory tiling, fused losses, reduction kernels, memory pooling, and profiling workflows. |
| Training stack | Modules, optimizers, AMP, checkpointing, and end-to-end example workloads. |
| Distributed training | Local multiprocessing backend, single-node NCCL backend, DDP buckets, async work handles, and AMP-DDP finite-state sync. |
| Engineering rigor | NumPy/PyTorch reference tests, focused CUDA tests, distributed validation, and synchronized benchmark scripts. |

## Architecture Overview

```text
Python training code and nn.Module API
        |
pybind11 extension bindings
        |
Dynamic autograd graph
        |
C++17 tensor engine
  - storage, shape, strides, dtype, device
  - views, broadcasting, contiguous materialization
        |
CPU kernels + CUDA kernels + memory pool
        |
CUDA runtime, cuBLAS, optional NCCL
```

Typical execution path:

1. Python modules call pybind11-bound tensor ops.
2. Tensor ops dispatch to CPU or CUDA implementations.
3. Autograd nodes are attached when inputs require gradients.
4. `backward()` walks the graph in reverse topological order.
5. Optimizers update parameters, optionally through AMP FP32 master weights.
6. Checkpoints serialize model and optimizer state for trusted local resume.

## Key Features

- **C++17 tensor engine:** tensors track shape, strides, dtype, device, storage
  offset, and contiguity.
- **Dynamic autograd:** supports leaf gradients, retained graphs, graph cleanup,
  broadcast-gradient reduction, and CUDA-aware backward paths.
- **CUDA kernels:** includes kernels for matmul, Conv2D, MaxPool2D, unary/binary
  ops, reductions, max/argmax, softmax, cross entropy, NLL loss, embedding,
  dropout, and selected fused paths.
- **Mixed precision:** `MixedPrecisionOptimizer` keeps FP32 master weights;
  `GradScaler` performs dynamic scaling, unscale, finite checks, skipped steps,
  backoff, and growth.
- **Tensor Core matmul:** FP16/BF16 matmul can dispatch through cuBLAS on
  supported CUDA devices, with custom tiled CUDA fallbacks for unsupported
  shapes or devices.
- **AMP-DDP:** ranks synchronize non-finite gradient detection so loss-scale
  decisions stay consistent across ranks.
- **NCCL DDP:** the single-node NCCL backend supports GPU-resident contiguous
  collectives for selected floating-point dtypes.
- **Checkpointing:** local trusted pickle checkpoints include model state,
  optimizer state, and metadata.
- **Model API:** includes `Linear`, `Conv2D`, `MaxPool2D`, `Dropout`,
  `LayerNorm`, `Embedding`, `BatchNorm1d`, `BatchNorm2d`, `NLLLoss`,
  `Sequential`, attention modules, and a Transformer encoder block.

## CUDA, BF16, and AMP

- Handwritten CUDA kernels cover matmul, reductions, losses, Conv2D, pooling,
  dropout, embedding, softmax, and selected fused paths.
- cuBLAS-backed matmul paths are used where they fit the dtype, shape, device,
  and workload.
- FP16 AMP uses explicit casts, FP32 master weights, dynamic loss scaling, and
  finite-gradient checks.
- AMP-DDP synchronizes loss-scale decisions across ranks.
- BF16 matmul uses guarded cuBLAS Tensor Core dispatch on supported hardware.

## Examples

Daedalus includes example workloads for training, profiling, and API coverage:

| Example | Purpose |
| --- | --- |
| MNIST MLP | Basic end-to-end supervised training. |
| CIFAR-10 CNN / MiniVGG | Conv2D, pooling, optimizer, scheduler, augmentation, and CUDA profiling. |
| CUDA AMP MLP | Explicit FP16 AMP training with FP32 master weights and dynamic scaling. |
| Synthetic checkpoint MLP | Save/load and resume-training smoke test. |
| Tiny text classifier | Embedding, attention, LayerNorm, and sequence classification. |
| Tiny causal LM | Transformer block, causal mask, NLL loss, and greedy generation. |
| DDP local demo | Correctness-first local multiprocessing DDP flow. |
| NCCL distributed scripts | Single-node distributed collectives and DDP synchronization workflows. |

## Benchmarks and Profiling

Benchmark results are tracked separately in [`profiles/RESULTS.md`](profiles/RESULTS.md).
Profiling workflows and commands are documented in [`profiles/README.md`](profiles/README.md).

## Installation

Default editable install:

```bash
pip install -e .
```

Run Python tests:

```bash
pytest tests/python -v
```

## Quick Start

```python
import daedalus as dalus
from daedalus.nn import Linear, ReLU, Sequential
from daedalus.optim import SGD

model = Sequential(
    Linear(4, 16),
    ReLU(),
    Linear(16, 2),
)

x = dalus.ones([8, 4])
target = dalus.ones([8, 2])
opt = SGD(model.parameters(), lr=0.01)

for _ in range(10):
    opt.zero_grad()
    pred = model(x)
    error = pred + (target * dalus.full([8, 2], -1.0))
    loss = dalus.mean(error * error)
    loss.backward()
    opt.step()

print(loss.item())
```

CUDA AMP example:

```python
import daedalus as dalus
from daedalus.amp import GradScaler, MixedPrecisionOptimizer
from daedalus.nn import Linear, ReLU, Sequential
from daedalus.optim import Adam

model = Sequential(
    Linear(512, 1024),
    ReLU(),
    Linear(1024, 10),
).to("cuda").half()

opt = MixedPrecisionOptimizer(model, Adam, lr=1e-3)
scaler = GradScaler(init_scale=128.0)

x = dalus.ones([256, 512]).to("cuda").cast("float16")

opt.zero_grad()
out = model(x)
loss = dalus.sum(out * out)
scaler.scale(loss).backward()
scaler.step(opt)
scaler.update()
```

Checkpoint example:

```python
dalus.save_checkpoint(
    "examples/results/resume.pkl",
    model=model,
    optimizer=opt,
    metadata={"step": 100},
)

metadata = dalus.load_checkpoint(
    "examples/results/resume.pkl",
    model=model,
    optimizer=opt,
    map_location="cuda",
)
```

## Repository Layout

```text
include/daedalus/      Public C++ headers
src/                   Tensor engine, autograd, CPU/CUDA kernels, memory/device code
bindings/              pybind11 extension bindings
python/daedalus/       Python package, NN API, AMP, DDP, optimizers, serialization
tests/python/          pytest correctness and reference tests
tests/cpp/             C++ unit tests
examples/              Training workloads, examples, and profiling drivers
benchmarks/            Focused benchmark scripts
docs/                  Design notes, validation notes, and workflow docs
profiles/              Profiling notes and benchmark results
```

## Roadmap

- Add autocast-style region management for mixed precision.
- Expand cuBLAS/Tensor Core coverage beyond existing FP16 and BF16 matmul paths.
- Add fused CUDA LayerNorm and profile Transformer block launch count.
- Add CUDA-native BatchNorm statistics and exact training backward.
- Improve optimizer performance by reducing per-parameter kernel launches.
- Improve DDP communication/computation overlap beyond correctness-first bucket
  mode.
- Add sharded or distributed checkpointing.
- Add a fuller RNG API for sampling, dropout control, and generation utilities.
- Improve CUDA memory pooling with block splitting, coalescing, and stream-aware
  behavior.
