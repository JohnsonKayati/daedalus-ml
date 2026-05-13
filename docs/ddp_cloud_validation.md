# DDP-lite And NCCL Cloud Validation

This note records the current distributed-training contract for Daedalus. The
stack is intentionally narrow and correctness-first: it is a single-node
distributed path with focused local and NCCL coverage, not production-grade
PyTorch DDP parity.

## Current Capabilities

- Correctness-first DDP wrapper that broadcasts parameters at construction.
- Automatic gradient synchronization through post-accumulate grad hooks.
- Manual `ddp_model.all_reduce_gradients()` remains available.
- Optional bucketed gradient synchronization with `bucket_size_mb`.
- Async work handles for supported collectives:
  - `ddist.all_reduce(tensor, op="sum", async_op=True) -> Work`
  - `ddist.broadcast(tensor, src=0, async_op=True) -> Work`
  - `Work.wait()`
  - `Work.is_completed()`
- Limited overlap mode for bucketed DDP:
  - `DDP(model, bucket_size_mb=..., overlap_grad_sync=True)`
  - launches packed bucket all-reduces asynchronously as buckets become ready
  - preserves deterministic bucket launch order
  - waits before `backward()` returns, so gradients are optimizer-safe

## Backend Contract

`backend="local"`:

- Correctness-first local multiprocessing backend.
- Supports process-group lifecycle, `broadcast`, `all_reduce(op="sum")`, and
  `barrier`.
- Async collectives return completed work handles.
- Serializes tensor payloads through CPU/local multiprocessing state.
- Used for CPU DDP parity tests and `examples/ddp_local_demo.py`.

`backend="nccl"`:

- Single-node NCCL backend.
- Validated across 2/4/8 GPUs on one Lambda cloud machine.
- Supports GPU-resident contiguous CUDA `float32`, `float16`, and `bfloat16`
  tensors for `broadcast` and `all_reduce(op="sum")`.
- Supports `barrier` through a tiny dummy NCCL all-reduce.
- Async collectives launch on a private CUDA stream and synchronize at
  `Work.wait()`.
- DDP gradient synchronization intentionally remains `float32`/`float64` only;
  bucketed NCCL DDP communication uses packed contiguous `float32` gradients.

Unsupported NCCL cases are intentionally rejected and tested:

- CPU tensors.
- Non-contiguous tensors.
- Unsupported collective dtypes.
- Tensors on the wrong CUDA device for the rank.
- `all_reduce` ops other than `"sum"`.

## Launcher Usage

Single-node launcher:

```bash
python -m daedalus.distributed.run --nproc_per_node N --backend nccl script.py
```

The launcher starts local subprocesses and sets:

- `RANK`
- `WORLD_SIZE`
- `LOCAL_RANK`
- `LOCAL_WORLD_SIZE`
- `DAEDALUS_DISTRIBUTED_BACKEND`

`init_process_group()` can infer rank, world size, backend, and NCCL device
from those environment variables. For NCCL launches, the launcher also creates
a temporary local file rendezvous for the NCCL unique ID. This is single-node
ergonomics only, not a multi-node rendezvous system.

## Usage Examples

Blocking automatic DDP:

```python
ddp_model = DDP(model, sync_grads=True)
loss = compute_loss(ddp_model)
loss.backward()
optimizer.step()
optimizer.zero_grad()
```

Bucketed automatic DDP:

```python
ddp_model = DDP(model, sync_grads=True, bucket_size_mb=25)
loss = compute_loss(ddp_model)
loss.backward()
optimizer.step()
optimizer.zero_grad()
```

Limited bucket overlap:

```python
ddp_model = DDP(
    model,
    sync_grads=True,
    bucket_size_mb=25,
    overlap_grad_sync=True,
)
loss = compute_loss(ddp_model)
loss.backward()  # waits before returning; optimizer sees reduced gradients
optimizer.step()
optimizer.zero_grad()
```

Manual gradient synchronization:

```python
ddp_model = DDP(model, sync_grads=False)
loss = compute_loss(ddp_model)
loss.backward()
ddp_model.all_reduce_gradients()
optimizer.step()
optimizer.zero_grad()
```

Async work handles:

```python
work = ddist.all_reduce(tensor, op="sum", async_op=True)
# do independent work that does not read tensor
work.wait()
```

## Benchmark Usage

Focused DDP benchmark:

```bash
python -m daedalus.distributed.run --nproc_per_node 2 --backend nccl \
  benchmarks/benchmark_distributed_ddp.py --mode blocking

python -m daedalus.distributed.run --nproc_per_node 2 --backend nccl \
  benchmarks/benchmark_distributed_ddp.py --mode bucketed --bucket-size-mb 25

python -m daedalus.distributed.run --nproc_per_node 2 --backend nccl \
  benchmarks/benchmark_distributed_ddp.py --mode overlap --bucket-size-mb 25
```

Quick smoke commands:

```bash
python -m daedalus.distributed.run --nproc_per_node 2 --backend nccl \
  benchmarks/benchmark_distributed_ddp.py \
  --mode bucketed --warmup-iters 2 --timed-iters 3

python -m daedalus.distributed.run --nproc_per_node 2 --backend nccl \
  benchmarks/benchmark_distributed_ddp.py \
  --mode overlap --warmup-iters 2 --timed-iters 3
```

The benchmark prints one parseable rank-0 line:

```text
benchmark_distributed_ddp backend=nccl world_size=2 mode=overlap ...
```

Reported fields include `world_size`, `mode`, `bucket_size_mb`,
`warmup_iters`, `timed_iters`, `avg_step_ms`, and `avg_backward_ms`.

## Validation Matrix

Focused CPU/local validation:

```bash
pytest tests/python/test_distributed_skeleton.py \
       tests/python/test_distributed_local_backend.py \
       tests/python/test_distributed_ddp.py \
       tests/python/test_distributed_ddp_training.py -v
```

CUDA `world_size=1` DDP smoke:

```bash
pytest tests/python/test_distributed_ddp_cuda.py -v
```

Focused NCCL validation:

```bash
pytest tests/python/test_distributed_nccl.py -v
```

The NCCL test file covers:

| Scope | Coverage |
| --- | --- |
| 2 GPUs | init/shutdown, broadcast, async broadcast, all-reduce, async all-reduce, barrier, DDP explicit sync, DDP auto-sync, bucketed DDP, overlap DDP, launcher smoke, negative cases |
| 4 GPUs | init/shutdown, broadcast, all-reduce, barrier, explicit DDP gradient average |
| 8 GPUs | init/shutdown, broadcast, all-reduce, barrier, explicit DDP gradient average |

Tests skip unless CUDA, NCCL, and the required GPU count are visible.

## Build Assumptions

CUDA-only build:

```bash
python -m pip install -e . --no-build-isolation \
  -Ccmake.define.WITH_CUDA=ON
```

CUDA + NCCL build:

```bash
python -m pip install -e . --no-build-isolation \
  -Ccmake.define.WITH_CUDA=ON \
  -Ccmake.define.WITH_NCCL=ON
```

NCCL builds require NCCL headers and library discoverable by CMake.

## Safe Capability Statement

Safe wording:

> Implemented correctness-first DDP with local multiprocessing collectives,
> optional bucketed gradient synchronization, async work handles, a limited
> bucket overlap mode, and a single-node NCCL backend validated across 2/4/8
> GPUs.

Safe NCCL wording:

> Added a single-node NCCL backend for GPU-resident contiguous CUDA
> `float32`/`float16`/`bfloat16` collectives, with DDP gradient synchronization
> intentionally limited to supported gradient dtypes and correctness-first
> semantics.

## Limitations And Non-Claims

- No multi-node distributed training.
- No production-grade DDP parity claim.
- No fault tolerance or elastic launcher behavior.
- AMP-DDP synchronizes finite-gradient decisions and FP32 master gradients, but
  it is not a full production distributed AMP parity implementation.
- No full communication/compute overlap across arbitrary model graphs.
- No async optimizer behavior.
- No NCCL collective support beyond the documented `broadcast`,
  `all_reduce(op="sum")`, and barrier path.
- DDP low-precision gradient averaging remains intentionally disabled until
  dtype-preserving in-place scaling is available.
