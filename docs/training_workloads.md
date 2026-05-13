# Training Workloads

## MNIST MLP

This workload validates that Daedalus can train a real neural network end to end on MNIST using the existing neural-network API. The model is:

```text
Linear(784, hidden) -> ReLU -> Linear(hidden, 10)
```

Both scripts use flattened 28x28 images, cross entropy loss, and the same batch size, hidden size, optimizer choice, learning rate, epoch count, and batch caps.

The Daedalus script uses the reusable `daedalus.training.train_step()` and `daedalus.training.eval_step()` helpers for supervised classification. These helpers keep the example loop small while preserving the same JSON metrics format.

Run the Daedalus workload:

```bash
python examples/mnist_mlp_daedalus.py --epochs 1
```

Run the PyTorch baseline:

```bash
python examples/mnist_mlp_torch.py --epochs 1
```

By default each script uses `--max-train-batches 100` and `--max-test-batches 50` so a first run is bounded. Use `--max-train-batches 0 --max-test-batches 0` to run full MNIST epochs.

Metrics are written to:

- `examples/results/mnist_mlp_daedalus.json`
- `examples/results/mnist_mlp_torch.json`

Compare `train_loss`, `train_accuracy`, `test_loss`, and `test_accuracy` across epochs. A successful run should show Daedalus loss decreasing from epoch to epoch or across the capped training run, with accuracy above random chance and broadly tracking the PyTorch baseline directionally.

These examples require `torch` and `torchvision` for MNIST loading. If torchvision is unavailable, the scripts fail with an installation message instead of using a mock dataset.

## MNIST Comparison Report

After generating both metric files, run:

```bash
python examples/compare_mnist_results.py
```

To also export a CSV summary, run:

```bash
python examples/compare_mnist_results.py --csv examples/results/mnist_comparison.csv
```

The comparison table reports each epoch's Daedalus train loss, Daedalus test accuracy, Daedalus seconds, PyTorch train loss, PyTorch test accuracy, and PyTorch seconds. The final summary reports final test accuracy, train-loss decrease, average epoch time, and PyTorch speedup over Daedalus.

Success means Daedalus shows a positive train-loss decrease and test accuracy above random chance while PyTorch provides the expected speed reference. For example, interpret results as: "Daedalus converged directionally on MNIST, while PyTorch reached higher throughput; the remaining gap is expected before performance optimization."

Raw JSON and CSV outputs under `examples/results/` are local artifacts and should not be committed.

## Benchmark And Reporting

The benchmark phase measures the current implementation without changing core
tensor, autograd, or operator logic.

Run the lightweight training matrix:

```bash
python examples/benchmark_training.py --framework daedalus --device cpu
python examples/benchmark_training.py --framework daedalus --device cuda
python examples/benchmark_training.py --framework torch --device cpu
python examples/benchmark_training.py --framework torch --device cuda
```

Select the benchmark scale with `--preset`:

- `smoke`: current tiny default for correctness and benchmark plumbing.
- `small`: more batches and larger batch sizes, still fast enough for frequent runs.
- `medium`: larger capped run intended for more meaningful throughput timing.

Examples:

```bash
python examples/benchmark_training.py --framework daedalus --device cuda --preset small
python examples/benchmark_training.py --framework torch --device cuda --preset small
python examples/benchmark_training.py --framework daedalus --device cuda --preset medium
python examples/benchmark_training.py --framework torch --device cuda --preset medium
```

Each command runs both:

- `mnist_mlp`: `Linear -> ReLU -> Linear`
- `cifar_cnn`: `Conv2D -> ReLU -> MaxPool2D -> Flatten -> Linear`

Defaults use the `smoke` preset so they finish quickly. Use `--preset small`,
`--preset medium`, or explicit `--epochs`, `--max-train-batches`,
`--max-test-batches`, `--mnist-batch-size`, and `--cifar-batch-size` overrides
for longer measurements. Each timed epoch runs after warmup iterations, and CUDA
devices are synchronized before and after timed regions where the framework
exposes synchronization.

Training results are written to:

- `examples/results/training_benchmark_daedalus_cpu_smoke.json`
- `examples/results/training_benchmark_daedalus_cuda_smoke.json`
- `examples/results/training_benchmark_torch_cpu_smoke.json`
- `examples/results/training_benchmark_torch_cuda_smoke.json`
- `examples/results/training_benchmark_daedalus_cuda_small.json`
- `examples/results/training_benchmark_torch_cuda_small.json`

Run operator latency benchmarks:

```bash
python examples/benchmark_ops.py
python examples/benchmark_no_grad.py --device cuda
```

Run the allocator benchmark:

```bash
python benchmarks/benchmark_memory_pool.py
```

This compares repeated tensor allocations with the memory-pool cache enabled
and disabled, then, when CUDA is available, times full CUDA reductions that use
scratch partial buffers. It reports `raw_allocations`, `reused_allocations`,
normal pool cached bytes, and scratch `reserved/used/peak_used` bytes. The
benchmark is intended as allocator plumbing visibility, not a model throughput
claim.

Run the focused single-node distributed DDP benchmark on a CUDA+NCCL build:

```bash
python -m daedalus.distributed.run --nproc_per_node 2 --backend nccl \
  benchmarks/benchmark_distributed_ddp.py --mode blocking
python -m daedalus.distributed.run --nproc_per_node 2 --backend nccl \
  benchmarks/benchmark_distributed_ddp.py --mode bucketed --bucket-size-mb 25
python -m daedalus.distributed.run --nproc_per_node 2 --backend nccl \
  benchmarks/benchmark_distributed_ddp.py --mode overlap --bucket-size-mb 25
```

Use `--warmup-iters`, `--timed-iters`, `--batch-size`, `--hidden-size`, and
`--depth` to scale the synthetic MLP workload. The benchmark reports parseable
rank-0 fields including `world_size`, `mode`, `avg_step_ms`, and
`avg_backward_ms`. See `docs/ddp_cloud_validation.md` for the distributed
capability contract and limitations.

This writes `examples/results/op_benchmark.json` with latency and throughput for:

- Conv2D forward and backward
- Matmul forward and backward
- Cross entropy forward and backward

Run the synthetic checkpoint-resume smoke:

```bash
python examples/synthetic_mlp_checkpoint_daedalus.py --steps 5 --resume-smoke
```

The checkpoint API is:

```python
import daedalus as da

da.save_checkpoint(path, model=model, optimizer=optimizer, metadata=metadata)
metadata = da.load_checkpoint(path, model=model, optimizer=optimizer, map_location="cuda")
```

Checkpoints are trusted local pickle files for model state, optimizer state,
and metadata. They are not sharded, distributed, cloud-native, or safe for
untrusted inputs.

Run the CUDA AMP MLP smoke:

```bash
python examples/cuda_amp_mlp_daedalus.py --steps 5 --device cuda
```

Run CIFAR with generated CIFAR-shaped data for smoke validation without dataset
downloads:

```bash
python examples/cifar10_cnn_daedalus.py --synthetic-data --epochs 1 --max-train-batches 2 --max-test-batches 2
```

Run the tiny synthetic MLP training benchmark:

```bash
python benchmarks/bench_tiny_mlp_training.py --steps 5 --device cpu
python benchmarks/bench_tiny_mlp_training.py --steps 5 --device cuda
```

The tiny benchmark reports rough step time and loss trajectory only; it is a
synthetic smoke comparison, not a broad performance claim.

The dedicated Conv2D benchmark compares CPU direct, CPU im2col, CUDA naive,
CUDA optimized, default CUDA dispatch, and PyTorch:

```bash
python examples/benchmark_conv2d.py
```

CUDA Conv2D forward defaults to the optimized tiled spatial kernel. The original
one-thread-per-output reference kernel remains available:

```bash
set DAEDALUS_CUDA_CONV2D_FORWARD=naive
python examples/benchmark_conv2d.py
```

The optimized forward kernel maps one block to a spatial output tile for one
`(batch, output_channel)` plane and caches that output channel's filter in
shared memory. This improves filter reuse and writes coalesced output positions,
while preserving the existing stride and padding semantics.

CUDA Conv2D backward defaults to optimized kernels for the training-critical
gradients:

- `grad_input`: tiled by input spatial position and `(batch, input_channel)`,
  caching the relevant output-channel filters in shared memory. For common 3x3
  stride=1 padding=1 CUDA convolutions, the default is the specialized
  `optimized_v2` grad-input kernel. It keeps one thread responsible for one
  input-gradient element, avoids atomics, unrolls the 3x3 accumulation, and uses
  an 8x8 tile for small spatial layers such as MiniVGG's 8x8 blocks.
- `grad_weight`: one block per weight element with block-local reduction over
  batch and output positions for the generic path. For common 3x3 stride=1
  padding=1 CUDA convolutions, the default is now the grouped3x3 kernel: one
  block computes all nine weights for each `(output_channel, input_channel)`
  pair. This reuses each `grad_output` load across all nine kernel-weight
  accumulators and avoids nine separate reductions per channel pair.
- `grad_bias`: fused with grad-weight by default for small CIFAR-style channel
  counts to reduce launch overhead; larger channel-pair workloads keep the
  standalone optimized bias reduction by default.

`DAEDALUS_CUDA_CONV2D_GRAD_WEIGHT=optimized` forces the generic optimized
one-weight-per-block path, `grouped3x3` forces the grouped path, and
`optimized_v2` enables an experimental atomics-based chunked grouped path. The
`optimized_v2` path remains opt-in because grouped3x3 is simpler and slightly
faster on the measured MiniVGG workloads.
`DAEDALUS_CUDA_CONV2D_GRAD_INPUT=optimized` forces the generic tiled path, while
`DAEDALUS_CUDA_CONV2D_GRAD_INPUT=optimized_v2` explicitly selects the specialized
3x3 path that is now the default for eligible MiniVGG/CIFAR-style shapes. A
kernel-position indexing bug in this path was fixed after stronger MiniVGG-shape
and boundary tests exposed the mismatch.

MiniVGG synchronized CUDA profiling before the grouped3x3 promotion measured
about 1.423s total backward, 1.387s Conv2D backward, and 0.754s Conv2D
grad-weight over 20 capped batches. With grouped3x3 as the default for
grad-weight, the profile improved to about 0.84-0.87s total backward and about
0.81-0.83s Conv2D backward, with grad-input dominant. With the specialized
3x3 grad-input default, the measured capped MiniVGG profile improved to about
0.31s total backward and about 0.28s Conv2D backward.

The naive kernels remain available for benchmark comparison:

```bash
set DAEDALUS_CUDA_CONV2D_GRAD_INPUT=naive
set DAEDALUS_CUDA_CONV2D_GRAD_WEIGHT=naive
set DAEDALUS_CUDA_CONV2D_BIAS_GRAD=naive
python examples/benchmark_conv2d.py
```

Use `DAEDALUS_CUDA_CONV2D_BIAS_GRAD=fused` to combine optimized grad-weight and
grad-bias work into one launch. The fused path reduces full backward from three
launches (`grad_input`, `grad_weight`, `grad_bias`) to two launches
(`grad_input`, `grad_weight_bias`), but benchmark results are workload- and
ordering-dependent. Use `DAEDALUS_CUDA_CONV2D_BIAS_GRAD=separate` or
`DAEDALUS_CUDA_CONV2D_BIAS_GRAD=optimized` to force the separate optimized bias
reduction.

Set `DAEDALUS_DEBUG_DEVICE=1` to log explicit CUDA-to-CPU host
materialization, such as `Tensor.item()` and `Tensor.tolist()`. The current
MNIST/CIFAR CUDA training path keeps forward and backward tensors CUDA-resident
for `Linear`, `ReLU`, `Conv2D`, `MaxPool2D`, reshape, `cross_entropy`, and SGD
updates; metric reporting still intentionally materializes scalars and logits
on the host.

Use `daedalus.no_grad()` for inference/evaluation forward passes that should
not construct an autograd graph:

```python
model.eval()
with daedalus.no_grad():
    logits = model(x)
```

Nested `no_grad()` contexts restore the previous thread-local grad mode on exit.
Parameters keep `requires_grad=True`; only outputs created inside the context are
plain non-grad tensors.

Run the fusion prototype benchmark:

```bash
python examples/benchmark_fusion.py
```

The fused prototype exposes:

```python
daedalus.fused_linear_relu(x, weight, bias)
```

It computes `relu(x @ weight + bias)` without replacing the existing `Linear`
or `ReLU` APIs. The systems idea is to avoid materializing some intermediate
results and, on CUDA, reduce separate kernel launches for matmul, bias add, and
ReLU. Current limitations: it is forward-only, supports float32 2-D linear
inputs with 1-D bias, requires contiguous CUDA inputs, and is not connected to
autograd or the NN module API.

Generate the unified report:

```bash
python examples/report_benchmarks.py
python examples/report_benchmarks.py --markdown examples/results/benchmark_report.md
python examples/report_benchmarks.py --csv examples/results/benchmark_report.csv
```

The report groups rows by preset. It includes workload, framework, device,
accuracy, epoch time, samples/sec, and speedup versus the Daedalus CPU baseline
for the same preset/workload/config. It prints CPU versus CUDA speedups and
Daedalus versus PyTorch comparisons only when configs match.

Interpretation guidance:

- Treat `smoke` as correctness and benchmark plumbing, not representative speed.
- Treat `small` as overhead-aware but still short; use it for quick comparisons.
- Treat `medium` as the first useful throughput-oriented preset.
- Do not compare tiny default accuracy numbers as model-quality claims.
- Operator backward timings include graph/tensor setup where the framework
  requires a fresh graph for each backward call.
- Python-side data conversion is included in training benchmark timing.
- Conv2D forward, Conv2D backward input/weight/bias, softmax, cross entropy,
  matmul, common elementwise ops, reductions, and SGD update primitives have
  CUDA kernels for the current training path.
- `no_grad` removes autograd graph construction overhead for evaluation paths,
  though small CUDA smoke runs can remain dominated by kernel launch overhead.

Why tiny CUDA runs can be misleading:

- CUDA kernel launch overhead is roughly fixed per launch.
- Explicit synchronization makes asynchronous GPU work visible to timers but
  also emphasizes small-run overhead.
- Python dispatch, data loader overhead, and CPU-to-GPU transfer can dominate
  when each benchmark only processes a few small batches.
- PyTorch has more general machinery and highly optimized kernels; it may look
  slower on tiny smoke runs while still being expected to win at scale.

Honest interpretation:

Daedalus is competitive on tiny capped workloads due to lower overhead in the
measured path. PyTorch is expected to win at scale as larger batches amortize
launch overhead, keep the GPU busier, and exercise production-tuned kernels.

## GPU Profiling And Gradient Checks

Run a short CUDA timing workload with:

```bash
python examples/profile_gpu_utilization.py
```

The script reports whether CUDA is available, the CUDA device name when PyTorch
exposes it, memory usage where accessible, and runtime for a short Daedalus CUDA
training loop. It does not claim precise GPU utilization. Use external tools for
utilization sampling:

```bash
nvidia-smi dmon
nsys profile -o profiles/daedalus_cuda_training python examples/profile_gpu_utilization.py
ncu --target-processes all python examples/profile_gpu_utilization.py
```

Run larger synthetic gradient checks with:

```bash
pytest tests/python/test_gradient_correctness_scale.py -v
```

These tests compare Daedalus gradients against PyTorch for a larger MLP layer, a larger Conv2D case, and a `Linear -> ReLU -> Linear` chain. Passing these tests supports the claim that gradient correctness is validated on larger synthetic MLP and Conv2D workloads; it should not be described as full production-scale proof.

## Combined Training Report

After running both Daedalus and PyTorch workloads for MNIST and CIFAR-10, summarize all results with:

```bash
python examples/report_training_results.py
```

To write a markdown report, run:

```bash
python examples/report_training_results.py --markdown examples/results/training_report.md
```

The report reads these gitignored local artifacts:

- `examples/results/mnist_mlp_daedalus.json`
- `examples/results/mnist_mlp_torch.json`
- `examples/results/cifar10_cnn_daedalus.json`
- `examples/results/cifar10_cnn_torch.json`

Recommended command sequence:

```bash
python examples/mnist_mlp_daedalus.py --epochs 3 --max-train-batches 50 --max-test-batches 10
python examples/mnist_mlp_torch.py --epochs 3 --max-train-batches 50 --max-test-batches 10
python examples/cifar10_cnn_daedalus.py --epochs 3 --max-train-batches 100 --max-test-batches 20
python examples/cifar10_cnn_torch.py --epochs 3 --max-train-batches 100 --max-test-batches 20
python examples/report_training_results.py
```

Expected sample interpretation:

- MNIST should pass when Daedalus reaches more than 80% final test accuracy and train loss decreases.
- CIFAR-10 should pass when Daedalus reaches more than 15% final test accuracy, train loss decreases, and no NaN appears.
- PyTorch speedup is expected because Daedalus still uses simple Python data transfer and unoptimized CPU kernels.

## CIFAR-10 CNN

This workload validates the existing `Conv2D`, `MaxPool2D`, `ReLU`, `Linear`, and `cross_entropy` stack in a real convolutional training workload. The Daedalus CIFAR script has two model choices:

- `--model small`: fast diagnostic CNN used for parity, smoke tests, and fixed-batch debugging.
- `--model minivgg`: larger VGG-style CIFAR model with 32/64/128 channel blocks, intended for stronger CIFAR-10 accuracy experiments.

Approximate default parameter counts:

- `small`: about 34k parameters.
- `minivgg`: about 419k parameters.

MiniVGG is roughly 12x larger by parameter count and significantly heavier in
Conv2D compute. Its architecture is:

```text
Block 1: Conv2D(3, 32, 3x3, padding=1) -> ReLU
         Conv2D(32, 32, 3x3, padding=1) -> ReLU -> MaxPool2D(2)
Block 2: Conv2D(32, 64, 3x3, padding=1) -> ReLU
         Conv2D(64, 64, 3x3, padding=1) -> ReLU -> MaxPool2D(2)
Block 3: Conv2D(64, 128, 3x3, padding=1) -> ReLU
         Conv2D(128, 128, 3x3, padding=1) -> ReLU -> MaxPool2D(2)
Classifier: Linear(128*4*4, hidden) -> ReLU -> Linear(hidden, 10)
```

The `small` model is intentionally simple:

```text
Conv2D(3, 8, kernel_size=3, padding=1) -> ReLU -> MaxPool2D(2)
Conv2D(8, 8, kernel_size=3, padding=1) -> ReLU -> MaxPool2D(2)
flatten
Linear(8*8*8, 64) -> ReLU -> Linear(64, 10)
```

Run the Daedalus workload:

```bash
python examples/cifar10_cnn_daedalus.py --epochs 1
```

CUDA smoke test:

```bash
python examples/cifar10_cnn_daedalus.py --epochs 1 --batch-size 128 --device cuda --max-train-batches 5 --max-test-batches 2 --lr 0.000001
```

MiniVGG fixed-batch overfit:

```bash
python examples/cifar10_cnn_daedalus.py --model minivgg --epochs 100 --batch-size 32 --device cuda --overfit-small --overfit-batches 2 --optimizer adam --lr 0.001 --adam-eps 0.00000001
```

MiniVGG capped CIFAR training:

```bash
python examples/cifar10_cnn_daedalus.py --model minivgg --epochs 10 --batch-size 128 --device cuda --optimizer adam --lr 0.001 --adam-eps 0.00000001 --max-train-batches 200 --max-test-batches 50
```

MiniVGG also supports the practical accuracy path controls:

- `--augment` enables CIFAR train-time `RandomCrop(32, padding=4)` and random horizontal flips. Augmentation is automatically disabled in fixed-batch overfit mode so the batches stay fixed.
- `--weight-decay` enables decoupled weight decay in the optimizers. One-dimensional bias parameters are skipped by default; add `--decay-bias` to include them.
- `--lr-schedule step` uses `--lr-step-epochs` and `--lr-gamma`; `--lr-schedule cosine` uses `--min-lr`.
- Optimizers expose `get_lr()` and `set_lr()` so schedules can update learning
  rates at epoch boundaries.

Recommended full MiniVGG CIFAR command:

```bash
python examples/cifar10_cnn_daedalus.py --model minivgg --epochs 30 --batch-size 128 --device cuda --optimizer adam --lr 0.001 --adam-eps 0.00000001 --weight-decay 0.0005 --augment --lr-schedule step --lr-step-epochs 15,25 --lr-gamma 0.1 --max-train-batches 0 --max-test-batches 0
```

Latest local full MiniVGG run after the Conv2D backward defaults:

- Command:
  `python .\examples\cifar10_cnn_daedalus.py --model minivgg --epochs 30 --batch-size 128 --device cuda --optimizer adam --lr 0.001 --adam-eps 0.00000001 --weight-decay 0.0005 --augment --lr-schedule step --lr-step-epochs 15,25 --lr-gamma 0.1 --max-train-batches 0 --max-test-batches 0`
- Best test accuracy: 83.84%, first reached at epoch 26 and matched at epochs
  27, 29, and 30.
- Best epoch 26: test loss 0.4895, test accuracy 83.84%.
- Final epoch 30: train loss 0.3863, train accuracy 86.48%, test loss
  0.4891, test accuracy 83.84%, epoch time 19.7s.
- Average epoch time after warmup was about 19.5s from epochs 2-30 and about
  19.8s after the first LR drop. The older pre-optimization full MiniVGG run
  was around 47-50s/epoch, so the observed local epoch-time improvement is
  roughly 2.4x-2.6x.
- This run used augmentation, AdamW-style weight decay, and step LR scheduling.
- A prior MiniVGG run without the augmentation/schedule recipe plateaued around
  77% test accuracy.

These are local results for this implementation and training recipe, not a
claim of state-of-the-art CIFAR-10 accuracy.

Run the PyTorch baseline:

```bash
python examples/cifar10_cnn_torch.py --epochs 1
```

The default CIFAR run is deliberately capped at `--max-train-batches 5 --max-test-batches 5` because Daedalus still has Python-side data conversion and simple framework-level scheduling overhead. With `--device cuda`, Conv2D, MaxPool2D, ReLU, Linear, cross entropy backward, and optimizer updates stay on CUDA for the current model path. The script uses tuned capped-run defaults: `model=small`, `channels=8`, `hidden=64`, `optimizer=adam`, `lr=0.001`, `init_scale=0.5`, and `seed=1`. Use `--max-train-batches 0 --max-test-batches 0` only when you explicitly want a full run.

Fixed-batch overfit mode is the first diagnostic to run before chasing high
CIFAR-10 accuracy. `--max-train-batches` still iterates a DataLoader each epoch,
so with shuffling enabled it is not a strict memorization test. Use
`--overfit-small` to collect a fixed set of raw training batches once at startup;
every epoch trains and evaluates on those exact batches in the same order.

```bash
python examples/cifar10_cnn_daedalus.py --epochs 100 --batch-size 32 --device cuda --overfit-small --overfit-batches 2 --lr 0.000002 --debug-train
python examples/cifar10_cnn_daedalus.py --epochs 100 --batch-size 32 --device cpu --overfit-small --overfit-batches 2 --lr 0.00001 --debug-train
```

For CPU/CUDA forward-backward parity on the same fixed mini-batch:

```bash
python examples/cifar10_cnn_daedalus.py --epochs 1 --batch-size 32 --device cpu --overfit-small --overfit-batches 2 --compare-cpu-cuda-step
python examples/cifar10_cnn_daedalus.py --epochs 1 --batch-size 32 --device cuda --overfit-small --overfit-batches 2 --compare-cpu-cuda-step
```

If CPU overfits but CUDA does not, prioritize CUDA Conv2D backward or optimizer
state/update behavior. If neither device overfits, investigate architecture,
initialization/logit scale, optimizer hyperparameters, or the script data loop.
The script prints initial fixed-batch loss and accuracy before any optimizer
step, warns on NaN/Inf losses, and warns when initial CIFAR-10 loss or logits are
far larger than expected for an untrained model.

Adam CUDA debugging note:

- Adam was unstable on CUDA even though small-tensor Adam parity tests passed.
- All-parameter debug logging isolated a large update on the first Linear
  weight, shape `[512, 64]`: about `5.887e-02` at `lr=1e-5`, while CPU-scale
  Adam was near `1e-5`.
- Root cause: the CUDA `sqrt` kernel used an `int16_t n`. `[512, 64]` has
  `32768` elements, which overflowed signed int16 max `32767`, made `n`
  negative, skipped the sqrt kernel, and left `sqrt(v_hat)` denominator values
  uninitialized.
- Fix: use an `int64_t` length and `sqrtf` in the CUDA sqrt path.
- Added large `[512, 64]` Adam CPU/CUDA parity coverage plus CUDA
  sqrt/reciprocal tests.
- After the fix, CUDA Adam update max for `[512, 64]` returned to about
  `9.999e-06`, and fixed-batch Adam CIFAR overfit with `lr=0.001`,
  `eps=1e-8` reached 100% accuracy by about epoch 52 with near-zero loss later.

Detailed profiling support:

```powershell
$env:DAEDALUS_PROFILE_CONV2D="1"
python .\examples\cifar10_cnn_daedalus.py --model minivgg --epochs 1 --batch-size 128 --device cuda --optimizer adam --lr 0.001 --adam-eps 0.00000001 --weight-decay 0.0005 --augment --max-train-batches 100 --max-test-batches 20 --profile --profile-sync
```

`--profile` records per-epoch timing for `data_loading`, `label_conversion`,
`input_conversion`, `forward`, `loss`, `backward`, `optimizer`, `metrics`, and
`evaluation`. CUDA timings are asynchronous unless `--profile-sync` is used;
with `--profile-sync`, `daedalus.cuda_synchronize()` brackets profiled GPU
regions. Metrics JSON epoch rows include `profile`, `profile_percent`,
`seconds_per_train_batch`, and `seconds_per_train_sample`.

The important profiling lesson from MiniVGG was that async timing incorrectly
made the optimizer look dominant. Synchronized timing showed that backward,
specifically Conv2D backward, was the real bottleneck.

`DAEDALUS_PROFILE_CONV2D=1` enables Conv2D backward aggregation through
`daedalus.cuda_conv2d_profile_reset()` and
`daedalus.cuda_conv2d_profile_summary()`. The report includes input, weight,
and grad-output shapes, stride/padding, selected kernel paths, call count, total
and average time, and component times for grad-input, grad-weight, grad-bias,
and overhead.

Original synchronized MiniVGG bottleneck, local 20-batch profile:

| Component | Time |
| --- | ---: |
| total backward | about 1.423s |
| Conv2D backward | about 1.387s |
| Conv2D grad-weight | about 0.754s |
| Conv2D grad-input | about 0.626s |
| Conv2D grad-bias | negligible |

Conv2D grad-weight optimization:

- `grouped3x3` is now the default for CUDA grad-weight when `K_h == K_w == 3`,
  `stride_h == stride_w == 1`, and `pad_h == pad_w == 1`.
- Explicit selector still wins:
  `DAEDALUS_CUDA_CONV2D_GRAD_WEIGHT=naive|optimized|grouped3x3|optimized_v2`.
- `grouped3x3` uses one block to compute all nine weights for one
  `(output_channel, input_channel)` pair, reusing each `grad_output` load across
  nine register accumulators and avoiding atomics.
- `optimized_v2` remains experimental for grad-weight because it uses atomics
  and was not clearly better than grouped3x3 on the MiniVGG workloads.

Measured local before/after for grad-weight:

| Profile | backward | Conv2D backward | grad-weight |
| --- | ---: | ---: | ---: |
| original default | 1.423s | 1.387s | about 0.754s |
| grouped3x3 default | 0.8666s | 0.8307s | 0.1817s |

This is about `1.64x` faster total backward, `1.67x` faster Conv2D backward,
and `4.15x` faster grad-weight on the measured local MiniVGG profile.

Conv2D grad-input optimization:

- `optimized_v2` is now the default for CUDA grad-input for the same 3x3
  stride=1 padding=1 shape class.
- Explicit selector still wins:
  `DAEDALUS_CUDA_CONV2D_GRAD_INPUT=naive|optimized|optimized_v2`.
- `optimized_v2` keeps one thread responsible for one `grad_input` element,
  avoids atomics, caches `C_out * 9` weights in shared memory, unrolls the 3x3
  accumulation, and uses an 8x8 tile for small 8x8 layers.
- A first version of `optimized_v2` was faster but damaged full training
  quality because its backward-input kernel indexing used the wrong mapping.
  The fixed mapping is `oh = ih + pad_h - kh` and
  `ow = iw + pad_w - kw`; non-uniform MiniVGG-shape and boundary-sensitive
  parity tests now cover this path.

Measured local before/after after grouped3x3 grad-weight:

| Profile | backward | Conv2D backward | grad-input | grad-weight |
| --- | ---: | ---: | ---: | ---: |
| before grad-input v2 | about 0.8420s | about 0.8076s | about 0.6317s | about 0.1701s |
| grad-input v2 default | about 0.3431s | about 0.2905s | about 0.1014s | about 0.1816s |

This is about `2.45x` faster total backward, `2.78x` faster Conv2D backward,
and `6.23x` faster grad-input versus the post-grad-weight profile. From the
original profile to both Conv2D optimizations, total backward improved from
about `1.423s` to `0.343s` (`~4.15x`), and Conv2D backward improved from about
`1.387s` to `0.291s` (`~4.77x`).

Selector examples:

```powershell
$env:DAEDALUS_CUDA_CONV2D_GRAD_WEIGHT="grouped3x3"
$env:DAEDALUS_CUDA_CONV2D_GRAD_INPUT="optimized_v2"

Remove-Item Env:\DAEDALUS_CUDA_CONV2D_GRAD_WEIGHT -ErrorAction SilentlyContinue
Remove-Item Env:\DAEDALUS_CUDA_CONV2D_GRAD_INPUT -ErrorAction SilentlyContinue
```

Latest local 100-train-batch synchronized MiniVGG profile after both Conv2D
optimizations:

| Section | Time | Percent |
| --- | ---: | ---: |
| data_loading | about 1.3357s | 29.5% |
| input_conversion | about 0.0379s | 0.8% |
| forward | about 0.9372s | 20.7% |
| backward | about 1.4733s | 32.6% |
| optimizer | about 0.3813s | 8.4% |
| evaluation | about 0.3238s | 7.2% |

This run processed 100 train batches and 20 eval batches in about 4.5s.
`seconds_per_train_batch` was about `0.04197s`, and
`seconds_per_train_sample` was about `0.000328s`. Full CIFAR at batch size 128
has about 391 train batches. The completed 30-epoch full MiniVGG run measured
epochs around 19-20s after warmup. Earlier full epochs were about 47-50s, so
the observed local end-to-end improvement is about 2.4x-2.6x. The 100-batch
profile still explains the composition of the optimized epoch, but the full-run
timing is no longer only a projection.

Current bottlenecks are now balanced rather than overwhelmingly Conv2D
backward: backward about 32.6%, data loading about 29.5%, forward about 20.7%,
and optimizer/evaluation smaller. Torch-to-Daedalus input conversion was about
0.8%, so it is not currently the primary bottleneck.

## Tiny Transformer Sequence Classifier

This workload validates that `nn.TransformerEncoderBlock` composes end-to-end
with token embeddings, positional embeddings, mean pooling, and a classifier
head. The workload uses a purely synthetic balanced binary task: predict whether
a special token appears anywhere in an 8-token sequence drawn from a 32-word
vocabulary.

Run CPU:

```bash
python examples/tiny_transformer_classifier_daedalus.py --device cpu --epochs 20
```

Run CUDA:

```bash
python examples/tiny_transformer_classifier_daedalus.py --device cuda --epochs 20 --batch-size 64 --embed-dim 32 --num-heads 4 --lr 0.001
```

The model:

```text
token_embed = Embedding(vocab_size=32, embed_dim)
pos_embed   = Embedding(seq_len=8,    embed_dim)
x = token_embed(tokens) + pos_embed(positions)   # [B, T, E]
x = TransformerEncoderBlock(embed_dim, num_heads) # [B, T, E]
x = LayerNorm(embed_dim)(x)
pooled = x.mean(dim=1)                            # [B, E]
logits = Linear(embed_dim, num_classes)(pooled)   # [B, 2]
log_probs = log_softmax(logits, dim=-1)
loss = nll_loss(log_probs, targets)
```

`TransformerEncoderBlock` uses a pre-norm structure:

```text
x = x + dropout(MHA(LN(x)))
x = x + dropout(FC2(dropout(GELU(FC1(LN(x))))))
```

Implementation notes:

- `nn.Linear` supports only 2D inputs; `TransformerEncoderBlock` flattens
  `[B, T, E]` → `[B*T, E]` before each linear layer and reshapes back.
- `nn.MultiHeadSelfAttention` uses `contiguous()` after each transpose before
  reshape to materialize non-contiguous views without breaking the autograd graph.
- The Transformer path is composition-based: no fused Transformer kernels,
  no FlashAttention, and no fused LayerNorm.

Expected local results on CUDA (RTX 4080 Laptop, embed_dim=32, num_heads=4):

| epoch | tr_loss | tr_acc | te_loss | te_acc | secs |
| ---:  | ------: | -----: | ------: | -----: | ---: |
| 1     | 0.5299  | 0.758  | 0.2972  | 0.926  | 0.15s |
| 2     | 0.1036  | 0.985  | 0.0101  | 1.000  | 0.14s |
| 3+    | <0.005  | 1.000  | <0.005  | 1.000  | 0.13s |

The model reaches 100% test accuracy by epoch 2 and near-zero loss by epoch 3.
This validates the end-to-end Transformer encoder path including autograd through
attention, LayerNorm, GELU, and the residual connections.

## Tiny Causal Language Model

`examples/tiny_causal_lm_daedalus.py` is a causal next-token
predictor that trains on synthetic arithmetic progressions and generates
sequences autoregressively after training.

Run CPU:

```bash
python examples/tiny_causal_lm_daedalus.py --device cpu --epochs 30
```

Run CUDA:

```bash
python examples/tiny_causal_lm_daedalus.py --device cuda --epochs 30 \
    --batch-size 64 --embed-dim 32 --num-heads 4 --num-layers 1 --lr 0.001
```

The model:

```text
token_embed = Embedding(vocab_size, embed_dim)
pos_embed   = Embedding(block_size,  embed_dim)
x = token_embed(idx) + pos_embed(pos_ids)           # [B, T, E]
x = TransformerEncoderBlock(embed_dim, num_heads,    # [B, T, E]
                             mask=causal_mask)
x = LayerNorm(embed_dim)(x)
logits    = Linear(embed_dim, vocab_size)(x flat)    # [B*T, V]
log_probs = log_softmax(logits, dim=-1)              # [B*T, V] → reshape [B, T, V]
```

Loss: `nll_loss(log_probs.reshape([B*T, V]), targets.reshape([B*T]))`

Causal mask:

```python
make_causal_mask(seq_len, device)   # → [1, seq_len, seq_len]
# 0.0 for j <= i (allowed), -1e9 for j > i (future, masked)
# Broadcasts over [B*H, T, T] attention scores.
```

Autoregressive generation crops the context to `block_size` tokens, runs a
forward pass with a T×T causal mask, and picks the greedy argmax at the
final position via `dalus.argmax(log_probs[0][T-1]).item()` — device-resident,
no host round-trip for the full logit tensor. No sampling, temperature, top-k,
or beam search; pure greedy decoding.

Synthetic task: arithmetic progressions mod vocab_size, random start s and
step d ∈ {1, 2, 3}. The model must predict (current_token + d) % vocab_size
at each position.

Expected local results on CUDA (RTX 4080 Laptop, embed_dim=32, num_heads=4,
num_layers=1):

| epoch | tr_loss | tr_acc | te_loss | te_acc | secs |
| ---:  | ------: | -----: | ------: | -----: | ---: |
| 1     | 3.5689  | 0.091  | 3.0043  | 0.174  | 0.18s |
| 5     | 0.7622  | 0.814  | 0.6229  | 0.859  | 0.18s |
| 10    | 0.1555  | 0.957  | 0.1467  | 0.957  | 0.18s |
| 30    | 0.0806  | 0.959  | 0.0786  | 0.959  | 0.17s |

5-epoch smoke result with `--device cuda --epochs 5 --batch-size 64` (native
argmax path, RTX 4080 Laptop):

| epoch | tr_loss | tr_acc | te_loss | te_acc | secs |
| ---:  | ------: | -----: | ------: | -----: | ---: |
| 1     | 3.4364  | 0.097  | 2.8765  | 0.186  | 0.19s |
| 2     | 2.4429  | 0.291  | 1.9759  | 0.418  | 0.15s |
| 3     | 1.6117  | 0.535  | 1.2740  | 0.640  | 0.14s |
| 4     | 1.0236  | 0.736  | 0.7953  | 0.821  | 0.14s |
| 5     | 0.6267  | 0.876  | 0.4830  | 0.913  | 0.13s |

Generated sequence after 5 epochs with prompt `[3, 5, 7, 9]`:

```
Generated: [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 1, 3, 5, 7, 9]
Expected : [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 1, 3, 5, 7, 9]
```

Generation is already exact at epoch 5, including the modular wrap at 32.

Sample generated sequence after 30 epochs with prompt `[3, 5, 7, 9]`:

```
Prompt   : [3, 5, 7, 9]
Generated: [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 1, 3, 5, 7, 9]
Expected : [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 1, 3, 5, 7, 9]
```

Generation is exact, including the modular wrap at 32 (31 → 1 → 3 → ...).
The ~4% error rate in token accuracy reflects ambiguity at the first token
of each sequence: the model cannot infer the step d from a single token alone
and requires at least two tokens to identify the progression.

Implementation notes:

- The causal mask shape `[1, T, T]` broadcasts over `[B*H, T, T]` scores in
  `MultiHeadSelfAttention` without requiring `B` or `H` at mask creation time.
- `lm_head` (a 2D `Linear`) receives the flattened `[B*T, E]` representation
  and outputs `[B*T, V]`; `log_softmax` is applied there before reshaping.
- Token accuracy uses `dalus.argmax(log_probs.reshape([B*T, V]), dim=-1)` on
  device, returning a `[B*T]` Int64 tensor. Only that index tensor is brought
  to CPU for comparison; the full `[B, T, V]` float32 tensor is never
  materialised on the host.
- Generation calls `dalus.argmax(log_probs[0][T-1]).item()`: indexes to the
  last-position `[V]` slice, runs a full-reduction argmax on device, and
  returns a Python `int` via the updated `item()`. No host round-trip for the
  logit tensor.
- Generation calls `dalus.no_grad()` and `model.eval()`, so no autograd graph
  is built and no dropout is applied.
- No teacher-forcing offset is needed: the targets are naturally the inputs
  shifted by one because sequences are generated as `seq[1:]` from
  `seq[:-1]`.
- No DDP/NCCL is included; this is a single-device demo.

Current framework next-work list:

- Add CUDA-native BatchNorm per-channel reductions and exact training backward.
- Add a full framework RNG API (temperature sampling, top-k, beam search all
  require per-step sampling). Greedy argmax generation is now native;
  stochastic decoding remains absent.
- Add fused CUDA LayerNorm and profile launch-count reduction on
  Transformer blocks.
- Keep mixed precision and broader PyTorch parity as future work rather than
  current claims.

Recommended capped comparison command:

```bash
python examples/cifar10_cnn_daedalus.py --epochs 3 --max-train-batches 100 --max-test-batches 20
python examples/cifar10_cnn_torch.py --epochs 3 --max-train-batches 100 --max-test-batches 20
```

Metrics are written to:

- `examples/results/cifar10_cnn_daedalus.json`
- `examples/results/cifar10_cnn_torch.json`

Compare CIFAR results with:

```bash
python examples/compare_mnist_results.py --task cifar10
```

To export CSV:

```bash
python examples/compare_mnist_results.py --task cifar10 --csv examples/results/cifar10_comparison.csv
```

Success means CIFAR training loss stays numerically healthy, decreases over a small run, and accuracy improves above random chance, roughly 10%. This phase is a correctness and convergence check for Conv2D in an end-to-end setting; it is not expected to reach state-of-the-art accuracy or PyTorch-level speed.

For diagnosing numeric issues, add `--debug-logits` to either CIFAR script. It prints first-batch logit min, max, mean, and approximate standard deviation before training.

CUDA Conv2D forward can be benchmarked with:

```bash
python examples/benchmark_conv2d.py
```

The CIFAR Daedalus script accepts `--device cuda`, and the small CUDA training
path is validated through `Conv2D -> ReLU -> MaxPool2D -> Flatten -> Linear ->
CrossEntropy -> SGD`. This remains a narrow benchmark workload rather than a
claim of broad CUDA framework coverage.

## Mixed-Precision Training (AMP)

Daedalus includes a minimal AMP stack in `daedalus.amp` for FP16 and BF16
training on CUDA. It provides explicit model/tensor casts, FP32 master weights,
and dynamic loss scaling, but it does not provide autocast.

### dtype conversion

Convert a model's parameters in-place:

```python
import daedalus as da
from daedalus.nn import Linear
from daedalus.nn.module import Module

class MLP(Module):
    def __init__(self):
        super().__init__()
        self.fc1 = Linear(64, 64)
        self.fc2 = Linear(64, 10)
    def forward(self, x):
        return self.fc2(da.relu(self.fc1(x)))

model = MLP().to("cuda")
model.half()        # all parameters → float16
# or
model.bfloat16()    # all parameters → bfloat16
# or
model.cast("float32")  # restore to float32
```

`Module.cast(dtype)` / `Module.half()` / `Module.bfloat16()` walk the module
tree depth-first and re-assign each parameter with `requires_grad=True`
preserved.

You can also cast individual tensors:

```python
t32 = da.from_numpy(np.random.randn(4, 4).astype(np.float32)).to("cuda")
t16 = da.cast(t32, "float16")   # or t32.cast("float16")
tbf = da.cast(t32, "bfloat16")
```

CPU cast converts between any dtype pair via double. CUDA cast supports
Float32 ↔ Float16, Float32 ↔ BFloat16, and Float16 ↔ BFloat16.

### MixedPrecisionOptimizer

`MixedPrecisionOptimizer` wraps any optimizer with FP32 master weights. The
inner optimizer always steps in FP32; low-precision model params are upcast
before the step and cast back after.

```python
from daedalus.amp import MixedPrecisionOptimizer
from daedalus.optim import Adam

model = MLP().to("cuda").half()
opt = MixedPrecisionOptimizer(model, Adam, lr=1e-3)

# Standard training loop — no scaler
opt.zero_grad()
loss = da.sum(model(x))
loss.backward()
opt.step()         # grad FP16→FP32, Adam step, params FP32→FP16
```

FP32 parameters are handled transparently: the master and the model param are
the same object, so there is no copy overhead for FP32 models.

### GradScaler (FP16 typical path)

FP16 has a narrow exponent range and gradients can underflow or overflow.
Dynamic loss scaling multiplies the loss before backward, divides the FP32
master gradients before the optimizer step, skips the optimizer update when
non-finite gradients are detected, and backs off or grows the scale over time.

```python
from daedalus.amp import MixedPrecisionOptimizer, GradScaler
from daedalus.optim import Adam

model = MLP().to("cuda").half()
opt = MixedPrecisionOptimizer(model, Adam, lr=1e-3)
scaler = GradScaler(init_scale=1024.0, growth_interval=2000)

for x, y in dataloader:
    x = da.cast(x.to("cuda"), "float16")
    opt.zero_grad()
    loss = criterion(model(x), y)
    scaler.scale(loss).backward()   # loss times current scale
    scaler.step(opt)                # unscale, finite-check, maybe Adam step
    scaler.update()                 # backoff or grow the scale
```

Explicit `unscale_()` before `step()` is also supported and idempotent:

```python
scaler.scale(loss).backward()
scaler.unscale_(opt)    # divide master grads by scale now
# inspect or clip grads here if needed
scaler.step(opt)        # step only (unscale already done)
scaler.update()
```

### BFloat16 path (no scaler needed)

BFloat16 has the same exponent range as Float32, so gradient underflow is not
a concern. Use `GradScaler(enabled=False)` to disable scaling while keeping the
same loop structure:

```python
model = MLP().to("cuda").bfloat16()
opt = MixedPrecisionOptimizer(model, Adam, lr=1e-3)
scaler = GradScaler(enabled=False)   # pass-through

for x, y in dataloader:
    x = da.cast(x.to("cuda"), "bfloat16")
    opt.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()           # no scaling
    scaler.step(opt)          # delegates to opt.step()
    scaler.update()
```

### Limitations

- No autocast API. Call `model.half()`, `model.bfloat16()`, or `da.cast(...)`
  explicitly.
- AMP-DDP synchronizes finite-gradient decisions across ranks and averages FP32
  master gradients. It is not a full production DDP parity implementation.
- FP16 2D matmul uses cuBLAS Tensor Core GEMM when CUDA is enabled. Batched
  FP16 2D matmul and large supported BF16 2D GEMMs can use cuBLAS Tensor Core
  dispatch; small or batched BF16 workloads may use the custom tiled fallback.
- No fused mixed-precision kernels. The AMP stack composes existing
  dtype-specific ops (cast + multiply for scaling; cast + divide for unscaling).
- CUDA cast covers Float32 ↔ Float16 ↔ BFloat16 only. Casting to/from Int or
  Bool dtypes on CUDA is not supported.

### Smoke test results

`tests/python/test_amp_smoke.py` runs 15 CUDA-gated tests on a 3-layer SmallMLP
(8→8→4→2). All tests pass:

- **FP16 (8 tests):** params update after one step, FP16 dtype preserved after
  step, `requires_grad` preserved, params on CUDA, loss decreases over 10 steps
  at lr=0.05, 5 iterations no crash, explicit unscale then step, SGD smoke.
- **BF16 (7 tests):** params update (no scaler), BF16 dtype preserved (3 steps),
  `requires_grad` preserved, loss decreases over 10 steps at lr=0.05, BF16
  scale=1.0 params update, BF16 scale=1.0 dtype preserved, 5 iterations no crash.

For both FP16 and BF16 the sum-of-squares loss (`da.sum(da.mul(out, out))`)
decreases monotonically over 10 steps, confirming gradient flow through the
full low-precision forward/backward/optimizer cycle.
