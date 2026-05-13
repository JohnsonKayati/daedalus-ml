# Daedalus Profiling and Benchmark Results

## Systems

| System | GPU | Driver | CUDA / build | Notes |
| --- | --- | --- | --- | --- |
| Local laptop | NVIDIA GeForce RTX 4080 Laptop GPU | 596.21 | CUDA 12.6 | 12 GB VRAM |
| A100 | NVIDIA A100-SXM4-40GB | - | sm_80 | BF16 cuBLAS compute mode: `CUBLAS_COMPUTE_32F_FAST_16BF` |

## Summary

| Benchmark | Result | Comparison |
| --- | ---: | --- |
| A100 BF16 1024x1024 matmul | 0.472 ms custom tiled -> 0.030 ms cuBLAS dispatch | 15.7x faster than Daedalus custom tiled BF16 kernel on this shape |
| RTX 4080 float32 1024x1024 matmul | 1.067 ms CUDA dispatch/custom tiled | 2141.49x vs Daedalus CPU |
| RTX 4080 BF16 1024x1024 matmul | 1.012 ms custom tiled -> 0.072 ms cuBLAS dispatch | 14.08x faster than Daedalus custom tiled BF16 kernel on this shape |
| RTX 4080 softmax 2048x4096 | 0.206 ms CUDA | 103.93x vs Daedalus CPU |
| RTX 4080 cross entropy 2048x4096 | 0.066 ms CUDA | 303.69x vs Daedalus CPU |
| RTX 4080 AMP MLP | 38.679 ms FP32 -> 4.923 ms AMP | 7.857x faster than Daedalus FP32 on this synthetic MLP benchmark |
| MiniVGG CIFAR-10 | 83.84% best test accuracy | 19.5-19.7s epoch time |

## A100 BF16 Tensor Core Matmul

Command:

```bash
python benchmarks/bench_matmul.py --dtype bfloat16 --device cuda --clean-dispatch
```

BF16 2D matmul:

These are narrow microbenchmarks, not a general claim that Daedalus
outperforms PyTorch. PyTorch timings are included as reference measurements
under the same script, shape, dtype, device, warmup, and synchronization
policy.

| Shape | Daedalus custom tiled | Daedalus cuBLAS dispatch | PyTorch BF16 CUDA timing from the same benchmark script |
| --- | ---: | ---: | ---: |
| 256x256 | 0.023 ms | 0.019 ms | 0.032 ms |
| 512x512 | 0.075 ms | 0.020 ms | 0.032 ms |
| 1024x1024 | 0.472 ms | 0.030 ms | 0.039 ms |

Small batched BF16 fallback:

| Shape | Daedalus custom tiled | Daedalus dispatch path | PyTorch BF16 CUDA timing from the same benchmark script |
| --- | ---: | ---: | ---: |
| 32x64x64 batched BF16 | 0.017 ms | 0.016 ms custom fallback | 0.044 ms |

Large BF16 2D GEMMs use cuBLAS Tensor Core dispatch with
`CUBLAS_COMPUTE_32F_FAST_16BF`. The small batched BF16 case stays on the custom
tiled path because it is below the configured work threshold.

Overhead profile for 1024x1024 BF16:

| Row | Time |
| --- | ---: |
| dispatch cuBLAS | 0.030 ms |
| forced cuBLAS | 0.031 ms |
| cuBLAS event-only | 0.019 ms |
| PyTorch BF16 CUDA timing from the same benchmark script | 0.038 ms |

## Local RTX 4080 Benchmarks

| Item | Value |
| --- | --- |
| Daedalus import | `python/daedalus/__init__.py` from this repo |
| `da.cuda_enabled()` | `True` |
| GPU | NVIDIA GeForce RTX 4080 Laptop GPU |

### Matmul

Command:

```powershell
python benchmarks/bench_matmul.py --device cuda
```

1024x1024 float32 matmul:

| Backend | Device | Kernel | Time | Speedup vs Daedalus CPU |
| --- | --- | --- | ---: | ---: |
| Daedalus | CPU | plain | 2284.778 ms | 1.00x |
| Daedalus | CUDA | naive | 1.366 ms | 1672.27x |
| Daedalus | CUDA | dispatch/custom tiled float32 | 1.067 ms | 2141.49x |
| NumPy | CPU | BLAS | 4.739 ms | 482.13x |
| PyTorch | CPU | BLAS | 3.402 ms | 671.65x |
| PyTorch | CUDA | cuBLAS float32 | 0.204 ms | 11208.68x |

### BF16 Clean Dispatch

Command:

```powershell
python benchmarks/bench_matmul.py --dtype bfloat16 --device cuda --clean-dispatch
```

| Shape | Daedalus custom tiled | Daedalus cuBLAS dispatch | PyTorch BF16 CUDA timing from the same benchmark script |
| --- | ---: | ---: | ---: |
| 256x256 | 0.032 ms | 0.031 ms | 0.027 ms |
| 512x512 | 0.141 ms | 0.025 ms | 0.030 ms |
| 1024x1024 | 1.012 ms | 0.072 ms | 0.106 ms |
| 32x64x64 batched BF16 | 0.020 ms | 0.025 ms custom fallback | 0.039 ms |

### Softmax

Command:

```powershell
python benchmarks/bench_softmax_cross_entropy.py --device cuda
```

2048x4096 softmax:

| Backend | Device | Time | Speedup vs Daedalus CPU |
| --- | --- | ---: | ---: |
| Daedalus | CPU | 21.451 ms | 1.00x |
| Daedalus | CUDA | 0.206 ms | 103.93x |
| PyTorch | CPU | 1.099 ms | 19.52x |
| PyTorch | CUDA | 0.195 ms | 110.09x |

### Cross Entropy

2048x4096 cross entropy:

| Backend | Device | Time | Speedup vs Daedalus CPU |
| --- | --- | ---: | ---: |
| Daedalus | CPU | 20.136 ms | 1.00x |
| Daedalus | CUDA | 0.066 ms | 303.69x |
| PyTorch | CPU | 1.283 ms | 15.69x |
| PyTorch | CUDA | 0.209 ms | 96.18x |

### Fused Linear and ReLU

Command:

```powershell
python examples/benchmark_fusion.py --iters 100 --warmup 10
```

Average forward latency:

| Path | Device | Latency |
| --- | --- | ---: |
| separate `matmul + bias + relu` | CPU | 0.1670 ms |
| fused `linear + bias + relu` | CPU | 0.1391 ms |
| torch equivalent | CPU | 0.0460 ms |
| separate `matmul + bias + relu` | CUDA | 0.0205 ms |
| fused `linear + bias + relu` | CUDA | 0.0169 ms |
| torch equivalent | CUDA | 0.0382 ms |

## MiniVGG CIFAR-10

Architecture:

```text
Block 1: Conv2D 3->32, Conv2D 32->32, MaxPool
Block 2: Conv2D 32->64, Conv2D 64->64, MaxPool
Block 3: Conv2D 64->128, Conv2D 128->128, MaxPool
Classifier: Linear(128*4*4 -> hidden), ReLU, Linear(hidden -> 10)
```

Full training command:

```powershell
python .\examples\cifar10_cnn_daedalus.py --model minivgg --epochs 30 --batch-size 128 --device cuda --optimizer adam --lr 0.001 --adam-eps 0.00000001 --weight-decay 0.0005 --augment --lr-schedule step --lr-step-epochs 15,25 --lr-gamma 0.1 --max-train-batches 0 --max-test-batches 0
```

Best test accuracy was 83.84%, reached at epoch 26 and matched at epochs 27,
29, and 30.

| Epoch | Train Loss | Train Accuracy | Test Loss | Test Accuracy | Time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 0.3893 | 86.28% | 0.4895 | 83.84% | 19.5s |
| 30 | 0.3863 | 86.48% | 0.4891 | 83.84% | 19.7s |

100-batch profile command:

```powershell
$env:DAEDALUS_PROFILE_CONV2D="1"
python .\examples\cifar10_cnn_daedalus.py --model minivgg --epochs 1 --batch-size 128 --device cuda --optimizer adam --lr 0.001 --adam-eps 0.00000001 --weight-decay 0.0005 --augment --max-train-batches 100 --max-test-batches 20 --profile --profile-sync
```

100-batch profile:

| Section | Time | Percent |
| --- | ---: | ---: |
| data_loading | about 1.2922s | 27.0% |
| label_conversion | about 0.0010s | 0.0% |
| input_conversion | about 0.0367s | 0.8% |
| forward | about 1.4391s | 30.1% |
| loss | about 0.0169s | 0.4% |
| backward | about 1.4468s | 30.3% |
| optimizer | about 0.2154s | 4.5% |
| metrics | about 0.0153s | 0.3% |
| evaluation | about 0.3150s | 6.6% |

Profile summary: 100 train batches, 12,800 train samples, 20 eval batches, and
2,560 eval samples. `seconds_per_train_batch` was `0.044634s`;
`seconds_per_train_sample` was `0.000349s`.

Bottlenecks are forward and backward at about 30% each, data loading at about
27%, and optimizer at about 4.5%.

## Conv2D Backward

Command:

```powershell
python examples/benchmark_conv2d.py --forward-iters 50 --backward-iters 100
```

Daedalus uses `optimized_v2` grad-input and `grouped3x3` grad-weight for
eligible 3x3 stride=1 padding=1 CUDA workloads.

Average per iteration:

| Config | grad-input default | grad-weight default | grad-bias default | full backward default | Torch CUDA forward | Torch CUDA backward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cifar_conv1 | 0.017 ms | 0.048 ms | 0.022 ms | 0.112 ms | 0.035 ms | 0.318 ms |
| cifar_conv2 | 0.019 ms | 0.045 ms | 0.032 ms | 0.164 ms | 0.036 ms | 0.256 ms |
| synthetic | 0.062 ms | 0.121 ms | 0.030 ms | 0.351 ms | 0.044 ms | 0.278 ms |
| minivgg_32 | 1.063 ms | 1.982 ms | 0.110 ms | 6.087 ms | 0.188 ms | 0.676 ms |
| minivgg_64 | 1.056 ms | 1.930 ms | 0.036 ms | 5.219 ms | 0.137 ms | 1.051 ms |
| minivgg_128 | 1.066 ms | 1.990 ms | 0.038 ms | 6.457 ms | 0.187 ms | 0.574 ms |

Selector comparison:

| Config | gi naive | gi opt | gi opt_v2 | gw naive | gw opt | gw grouped | gw opt_v2 | bwd naive-gi | bwd naive-gw | bwd fused | bwd opt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cifar_conv1 | 0.029 ms | 0.031 ms | 0.013 ms | 0.453 ms | 0.051 ms | 0.048 ms | 0.030 ms | 0.165 ms | 0.574 ms | 0.141 ms | 0.112 ms |
| cifar_conv2 | 0.041 ms | 0.038 ms | 0.020 ms | 0.374 ms | 0.091 ms | 0.071 ms | 0.046 ms | 0.181 ms | 0.498 ms | 0.161 ms | 0.164 ms |
| synthetic | 0.265 ms | 0.262 ms | 0.064 ms | 0.994 ms | 0.410 ms | 0.123 ms | 0.095 ms | 0.526 ms | 1.020 ms | 0.531 ms | 0.351 ms |

For MiniVGG-shaped Conv2D workloads, PyTorch CUDA is faster in this benchmark.

MiniVGG 100-batch Conv2D aggregation:

| Shape | Calls | Total | Avg/call | grad-input | grad-weight | grad-bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N=128 C=128 H=8 W=8 O=128 K=3x3 | 100 | 0.304209s | 3.042086ms | 0.108092s | 0.191894s | 0.003813s |
| N=128 C=32 H=32 W=32 O=32 K=3x3 | 100 | 0.302587s | 3.025873ms | 0.106639s | 0.182322s | 0.013098s |
| N=128 C=64 H=16 W=16 O=64 K=3x3 | 100 | 0.294604s | 2.946038ms | 0.106142s | 0.182517s | 0.005355s |
| N=128 C=64 H=8 W=8 O=128 K=3x3 | 100 | 0.152894s | 1.528937ms | 0.055564s | 0.093933s | 0.003034s |
| N=128 C=32 H=16 W=16 O=64 K=3x3 | 100 | 0.151859s | 1.518594ms | 0.054183s | 0.092469s | 0.004874s |
| N=128 C=3 H=32 W=32 O=32 K=3x3 | 100 | 0.091817s | 0.918171ms | 0.011975s | 0.079623s | fused |

## AMP vs FP32

Command:

```powershell
python benchmarks/bench_amp_vs_fp32.py --device cuda --preset medium
```

Single-GPU, non-DDP AMP benchmark:

| Metric | FP32 | AMP |
| --- | ---: | ---: |
| ms per step | 38.679 | 4.923 |
| samples/sec | 26,474.36 | 208,015.64 |
| final loss | 0.000025 | 0.000025 |

On this synthetic MLP benchmark, Daedalus AMP measured 7.857x faster than
Daedalus FP32. This is not a general AMP speedup claim.

## Nsight Profiling

| Tool | Purpose |
| --- | --- |
| Nsight Systems (`nsys`) | kernel timeline and execution tracing |
| Nsight Compute (`ncu`) | hardware counters and roofline analysis |

Reports:

- `profiles/matmul_roofline_one.ncu-rep`
- `profiles/softmax_fused_ncu_one.ncu-rep`
- `profiles/ce_fused_ncu_one.ncu-rep`

Fused softmax and cross-entropy kernels were observed in Nsight Systems traces.

## Scope

Results are benchmark-specific and hardware-specific. PyTorch rows are reference
measurements for the same benchmark commands.

A100 BF16 and RTX 4080 results were measured on different systems. DDP/NCCL
benchmarks are not included in this file. Multi-node training is not claimed.
Conv2D MiniVGG-shaped backward is a remaining optimization target.
