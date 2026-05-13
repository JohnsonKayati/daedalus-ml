# CUDA Coverage Audit

This audit covers the current public Python API across `daedalus`,
`daedalus.nn`, `daedalus.functional`, optimizers, and serialization. It is a
framework capability matrix, not a PyTorch parity claim.

Status meanings:

- `complete`: CPU/CUDA forward and backward are implemented and tested for the
  supported API scope.
- `partial`: useful today, but limited by implementation scope, host
  materialization, or indirect backward behavior.
- `CPU-only`: public API exists without native CUDA execution.
- `forward-only`: forward exists but autograd is not exposed or not complete.
- `missing CUDA`: CPU support exists but CUDA support is absent.
- `missing tests`: implementation likely exists but coverage is thin.

Distributed note: `daedalus.distributed` has a correctness-first local backend
and a limited single-node NCCL backend. The NCCL path is validated for
GPU-resident contiguous CUDA `float32`/`float16`/`bfloat16` collectives,
launcher/env-rank setup, parameter broadcast, explicit and autograd-hooked DDP
gradient synchronization, gradient buckets, async work handles, and a limited
bucket overlap mode. It is not production DDP: no multi-node support,
production fault tolerance, sharded checkpointing, or broad communication/
compute overlap across arbitrary model graphs. AMP-DDP synchronizes
finite-gradient decisions and FP32 master gradients. Regular DDP gradient
synchronization remains `float32`/`float64` only.

| API name | CPU forward | CUDA forward | CPU backward | CUDA backward | Tests | Status | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `empty`, `zeros`, `ones`, `full` | yes | via `.to("cuda")` | n/a | n/a | yes | partial | CPU-first creation with optional `dtype=` keyword. All nine dtypes (Float32, Float64, Float16, BFloat16, Int32, Int64, UInt8, Int8, Bool) are supported for allocation and zero-fill; `full` uses bit-conversion helpers for Float16/BFloat16. CUDA tensors created by transfer. |
| `from_numpy` | yes | via `.to("cuda")` | n/a | n/a | yes | partial | Accepts all nine dtypes via numpy `kind`+`itemsize` dispatch. Float16 bits are copied directly (IEEE 754 layout matches `__half`). Float64 CPU compute and Float16/BFloat16 CUDA compute are supported; Int/Bool remain storage-only. |
| `Tensor.to`, `daedalus.to` | yes | yes | n/a | n/a | yes | complete | Device movement supports CPU/CUDA transfer for all nine supported dtypes; mixed-device ops raise. Non-contiguous CPU copies use a dtype-generic `char*`+`dtype_size` walk. |
| `cuda_synchronize` | n/a | yes | n/a | n/a | yes through CUDA tests | complete | Synchronization helper for timing/profiling. |
| `add`, `Tensor.__add__`, `Tensor.add_` | yes | yes | yes | yes | yes | complete | Broadcasting and CUDA backward are covered for current tensor shapes. |
| `mul`, `Tensor.__mul__`, `Tensor.mul_` | yes | yes | yes | yes | yes | complete | Used by optimizers and composite layer backward paths. |
| `neg`, unary `-` | yes | yes | no explicit node | no explicit node | partial | partial | CUDA forward exists (`cuda_neg`); no explicit autograd node on either device, so backward is not differentiable. Float32 and Float16 CUDA forward supported. |
| `sqrt` | yes | yes | yes | yes | yes | complete | Used by Adam and composite normalization layers; CUDA large-tensor tests cover the prior length overflow bug. |
| `reciprocal` | yes | yes | yes | yes | yes | complete | Used by Adam denominator updates and composite normalization layers. |
| `relu`, `Tensor.relu`, `functional.relu`, `nn.ReLU` | yes | yes | yes | yes | yes | complete | Existing activation baseline. |
| `sigmoid`, `Tensor.sigmoid`, `functional.sigmoid`, `nn.Sigmoid` | yes | yes | yes | yes | yes | complete | Added CPU/CUDA forward and backward parity tests vs PyTorch. |
| `tanh`, `Tensor.tanh`, `functional.tanh`, `nn.Tanh` | yes | yes | yes | yes | yes | complete | CPU path supports non-contiguous input; CUDA path requires contiguous input. |
| `leaky_relu`, `Tensor.leaky_relu`, `functional.leaky_relu`, `nn.LeakyReLU` | yes | yes | yes | yes | yes | complete | Supports configurable `negative_slope`; CUDA path requires contiguous input. |
| `gelu`, `Tensor.gelu`, `functional.gelu`, `nn.GELU` | yes | yes | yes | yes | yes | complete | Exact GELU, matching PyTorch `approximate="none"` within float32 tolerance. |
| `sum`, `Tensor.sum`, `functional.sum` | yes | yes | yes | yes | yes | complete | Returns Tensor scalars for full reductions and supports `dim`, negative dims, and `keepdim`. Non-contiguous CUDA inputs are made contiguous before reduction. |
| `mean`, `Tensor.mean`, `functional.mean` | yes | yes | yes | yes | yes | complete | Returns Tensor scalars for full reductions and supports `dim`, negative dims, and `keepdim`. Backward divides by the reduced element count. |
| `max`, `Tensor.max`, `functional.max`, `daedalus.max` | yes | yes | yes | yes | yes | complete | Full/dim reduction; optional `dim`, negative dims, `keepdim`. Gradient scatters to the argmax position (no tie-sharing). CPU: stride-based walk. CUDA: contiguous copy then two-pass global or per-output-element kernel. |
| `argmax`, `Tensor.argmax`, `functional.argmax`, `daedalus.argmax` | yes | yes | n/a | n/a | yes | complete | Returns Int64 index tensor; no autograd. Same kernel path as `max`; only the index half of the pair is returned. Tie policy: first-encountered element wins. |
| `reshape`, `Tensor.reshape` | yes | yes | yes | yes | yes | complete | Metadata/view-style op with reshape backward. |
| `transpose`, `Tensor.transpose` | yes | yes | partial | partial | yes | partial | View behavior exists; more focused CUDA backward tests would strengthen coverage. |
| `flatten`, `Tensor.flatten`, `functional.flatten`, `nn.Flatten` | yes | yes | yes | yes | yes | complete | Implemented through reshape, so autograd/device behavior follows reshape. |
| `matmul`, `Tensor.__matmul__`, `Tensor.matmul` | yes | yes | yes | yes | yes | complete | CPU path supports Float32 and Float64. CUDA path expects contiguous 2-D inputs and supports Float32, Float16, and BFloat16 (FP16/BF16 storage, FP32 tile accumulation). |
| Batched 3D `matmul` | yes | yes | yes | yes | yes | partial | Supports `[B, M, K] @ [B, K, N]` for attention. It is not a full NumPy/PyTorch batched matmul generalization. CUDA materializes non-contiguous inputs before launch while preserving the autograd graph. |
| `nn.Linear` | yes | yes | yes | yes | yes | complete | Uses matmul/add; covered in CPU and CUDA graph tests. |
| `conv2d`, `nn.Conv2D` | yes | yes | yes | yes | yes | complete | CUDA optimized defaults (tiled forward, 3x3 grad_input, grouped3x3/fused grad_weight+bias) are Float32-only. Float16 and BFloat16 CUDA use generic kernels (FP16/BF16 storage, FP32 accumulation) for all forward and backward paths. |
| `maxpool2d`, `nn.MaxPool2D` | yes | yes | yes | yes | yes | complete | Forward/backward CUDA tests exist. |
| `nn.Dropout` | yes | yes | yes via saved scaled mask | yes via saved scaled mask | yes | complete | Inverted dropout uses native CPU/CUDA mask generation. CUDA masks are generated on device with a simple stateless SplitMix64-style RNG; no global RNG system yet. |
| `nn.BatchNorm1d`, `nn.BatchNorm2d` | partial | partial | partial | partial | yes | partial | Statistics are host-materialized through `tolist()`/NumPy; CUDA-native per-channel reductions and exact custom backward are missing. |
| `nn.LayerNorm`, `functional.layer_norm`, `daedalus.layer_norm` | yes | yes | yes | yes | yes | complete | Composition-based implementation over tensor reductions and elementwise ops; no fused CUDA LayerNorm kernel yet. |
| `nn.Embedding`, `functional.embedding`, `daedalus.embedding` | yes | yes | n/a for indices, yes for weight | n/a for indices, yes for weight | yes | complete | Gathers int32/int64 token IDs and accumulates weight gradients. CUDA backward uses `atomicAdd` scatter-add for repeated indices; CUDA indices are expected to be in range. |
| `functional.scaled_dot_product_attention`, `daedalus.scaled_dot_product_attention` | yes | yes | yes | yes | yes | partial | Composition-based single-head `[B, T, D]` attention using batched matmul, `log_softmax` + `exp`, optional additive mask, and optional dropout. No fused/FlashAttention kernel. |
| `nn.SelfAttention` | yes | yes | yes | yes | yes | complete | Single-head self-attention module with q/k/v/out projections. |
| `nn.MultiHeadSelfAttention` | yes | yes | yes | yes | yes | complete | Multi-head self-attention with per-head projections. Uses 3D batched matmul and `contiguous()` after transpose to feed reshape. CUDA backward tested end-to-end. |
| `Tensor.contiguous`, `daedalus.contiguous` | yes | yes | yes | yes | yes | complete | Materializes non-contiguous views into contiguous storage while preserving the autograd graph. CPU stride-aware walk is dtype-generic (all nine dtypes); CUDA uses the existing gather kernel. Backward is an identity pass-through; upstream nodes handle gradient transposition. |
| `nn.TransformerEncoderBlock` | yes | yes | yes | yes | yes | complete | Pre-norm encoder block composed from LayerNorm, MultiHeadSelfAttention, Dropout, Linear, and GELU. Composition-based; no fused Transformer kernel. No FlashAttention or fused LayerNorm. |
| `fused_linear_relu`, `nn.FusedLinearReLU` | yes | yes | yes | yes indirectly | yes | partial | Forward is fused; backward reuses existing matmul/ReLU/broadcast-gradient paths rather than a custom fused kernel. |
| `softmax` | yes | yes | partial | partial | yes | partial | Stable 2D row-wise forward exists; public API has no dim argument. Use `log_softmax` for explicit dim/autograd classification paths. |
| `log_softmax` | yes | yes | yes | yes | yes | complete | Supports contiguous float32 tensors with explicit `dim` and negative dims. |
| `nll_loss`, `nn.NLLLoss` | yes | yes | yes | yes | yes | complete | Supports `[N, C]` log-probabilities, int32/int64 class-index targets, and `mean`/`sum`/`none` reductions. CPU validates target ranges; CUDA assumes indices are in range. |
| `cross_entropy` | yes | yes | yes | yes | yes | complete | Fused logits + class-index target loss. Equivalent to `nll_loss(log_softmax(logits, dim=-1), targets)` for the supported `[N, C]` case, but kept fused for existing CIFAR/training speed. |
| `nn.Module`, `nn.Parameter`, `nn.Sequential` | yes | device moves supported | n/a | n/a | yes | complete | Core module tree and parameter registration are covered. `Module.cast(dtype)`, `Module.half()`, and `Module.bfloat16()` recursively convert all parameters in-place while preserving `requires_grad`. |
| `da.cast`, `Tensor.cast` | yes | yes (Float32↔Float16↔BFloat16) | n/a | n/a | yes | partial | CPU path converts between any dtype pair via double as intermediate. CUDA path supports Float32↔Float16, Float32↔BFloat16, and Float16↔BFloat16. No autograd through cast. |
| `amp.MixedPrecisionOptimizer` | yes | yes | n/a | n/a | yes | complete | Wraps any optimizer with FP32 master weights. Low-precision (FP16/BF16) params are upcast to FP32 for the optimizer step, then cast back. FP32 params pass through unchanged. |
| `amp.GradScaler` | yes | yes | n/a | n/a | yes | partial | Dynamic loss scaling. `scale(loss)` multiplies by the current scale; `unscale_(opt)` divides FP32 master grads and checks finiteness; `step(opt)` skips optimizer updates on non-finite gradients; `update()` backs off or grows the scale. Disabled mode is the BF16-safe path. No autocast. |
| `optim.SGD` | yes | yes | n/a | n/a | yes | complete | Decoupled weight decay support exists. |
| `optim.Adam` | yes | yes | n/a | n/a | yes | complete | Large-shape CPU/CUDA parity covers the prior CUDA sqrt overflow failure. |
| `no_grad`, `set_grad_enabled`, `is_grad_enabled` | yes | yes | n/a | n/a | yes | complete | Graph suppression works for CPU/CUDA paths covered by tests. |
| `state_dict`, `load_state_dict`, `save_state_dict` | yes | CPU materialization | n/a | n/a | yes | partial | Public serialization works through host lists/pickle; no binary tensor format. |
| `save_checkpoint`, `load_checkpoint` | yes | CUDA-safe load into existing CUDA params | n/a | n/a | yes | partial | Trusted local pickle checkpoint API for model state, optimizer state, and metadata. Covers deterministic parameter round-trip, Adam state restore, SGD config restore, metadata round-trip, CUDA-safe parameter loading, and resume-training tests. Not sharded, distributed, cloud-native, or safe for untrusted inputs. |
| Memory pool controls | yes | yes | n/a | n/a | yes | partial | CPU/CUDA tensor allocations use 64-byte size-class bins, configurable cache limits with eviction, and allocation/reuse/current/peak/cached-byte stats. Scratch workspaces are separate per-device bump-pointer buffers with reserved/used/peak-used stats. Full CUDA reductions use scratch for temporary partial buffers. No block splitting/coalescing or stream-aware CUDA allocator behavior. |

## Current Support

- Added Sigmoid, Tanh, LeakyReLU, and exact GELU as top-level ops, tensor
  methods, functional API helpers, and `nn.Module` wrappers.
- Added CPU and CUDA forward kernels for those activations.
- Added CPU and CUDA autograd backward support for those activations.
- Added `Tensor.flatten`, `daedalus.flatten`, `functional.flatten`, and
  `nn.Flatten`, implemented through reshape so CPU/CUDA autograd works through
  the existing reshape node.
- Replaced Dropout's NumPy mask generation path with native CPU/CUDA mask
  generation. CUDA tensors now create the scaled dropout mask on CUDA and keep
  forward/backward CUDA-resident.
- Replaced Python-float full reductions with tensor-valued `sum`/`mean`,
  including CPU/CUDA kernels, dim/keepdim support, and autograd backward.
- Added `nn.LayerNorm`, `functional.layer_norm`, and `daedalus.layer_norm` as a
  CPU/CUDA/autograd composition over reductions, `sqrt`, `reciprocal`, and
  broadcasting. This validates the reduction path for MLP/Transformer-style
  normalization without claiming a fused kernel.
- Added minimal int32/int64 index tensor ingestion through `from_numpy` and
  device transfer support for contiguous index tensors.
- Added `nn.Embedding`, `functional.embedding`, and `daedalus.embedding` with
  CPU/CUDA row gather, autograd weight-gradient scatter-add, repeated-index
  accumulation, and `padding_idx` gradient skipping.
- Added `daedalus.log_softmax`, `functional.log_softmax`, and
  `Tensor.log_softmax` with explicit `dim` support and CPU/CUDA autograd.
- Added `daedalus.nll_loss`, `functional.nll_loss`, and `nn.NLLLoss` for
  `[N, C]` log-probabilities with `mean`, `sum`, and `none` reductions.
- Added batched 3D matmul and transpose autograd support needed by attention.
- Added `exp` as a CPU/CUDA/autograd unary op so attention can compose
  differentiable softmax weights as `exp(log_softmax(scores))`.
- Added `functional.scaled_dot_product_attention`,
  `daedalus.scaled_dot_product_attention`, and `nn.SelfAttention`, plus a tiny
  synthetic text-classification demo.
- Added PyTorch parity tests for activation forward/backward on CPU and CUDA,
  Flatten shape/device/backward tests, reduction forward/backward tests, and
  LayerNorm, Embedding, log_softmax, NLLLoss, and attention forward/backward
  tests.

## Transformer Block Support

- Added `nn.MultiHeadSelfAttention` with per-head q/k/v/out projections,
  3D batched matmul, and autograd-safe `contiguous()` materialization.
- Added `Tensor.contiguous()` and `daedalus.contiguous()`. CPU path reuses
  `make_contiguous_copy`; CUDA path reuses `cuda_make_contiguous`. The autograd
  backward is an identity pass-through; the gradient flows to the upstream node
  (e.g. TransposeNode) unchanged.
- Added `nn.TransformerEncoderBlock`: pre-norm encoder block composed from
  LayerNorm, MultiHeadSelfAttention, Dropout, Linear, and GELU. Tested on
  CPU/CUDA for forward shape and full backward (x.grad and all parameter grads).
- Added `examples/tiny_transformer_classifier_daedalus.py`: balanced synthetic
  binary task (detect a special token), token + positional embeddings,
  TransformerEncoderBlock, mean pooling, classifier head. Reaches 100% test
  accuracy by epoch 2 on CUDA.

## Remaining Highest-Priority Framework Gaps

1. CUDA-native BatchNorm statistics and backward. This likely needs per-channel
   reductions, saved training statistics, and exact backward formulas for
   `BatchNorm1d` and `BatchNorm2d`.

2. A full RNG API. Dropout supports per-module deterministic seeding, but there
   is no global torch-like generator, stream-aware RNG state, or production RNG.
   Greedy argmax generation is native; top-k filtering, nucleus sampling,
   temperature scaling, and beam search are not implemented.

3. Fused CUDA LayerNorm. LayerNorm is available as a composition-based layer;
   a fused kernel would reduce launches for Transformer-style blocks.

4. ~~Float64 CPU arithmetic~~ — **Done.** Unary, binary, reductions, max,
   matmul, and autograd backward are all templatized on `T` and support both
   Float32 and Float64. The backward seed uses `input.dtype()`.

5. ~~Float16 CUDA compute kernels~~ — **Done** for unary, add/mul (broadcast
   forward and backward), reductions/max/argmax, matmul, contiguous copy, and
   Conv2D forward/backward. All Float16 kernels use FP16 storage with FP32
   accumulation. ~~BFloat16 CUDA compute~~ — **Done** with the same op coverage
   using `__nv_bfloat16` (requires sm_80+). `da.cast`/`Tensor.cast`, and the
   full `daedalus.amp` stack (`MixedPrecisionOptimizer`, dynamic `GradScaler`)
   are also implemented. FP16 2D matmul dispatches through cuBLAS Tensor Core
   GEMM when CUDA is enabled. Large supported BF16 2D GEMMs can dispatch to the
   guarded cuBLAS Tensor Core path; small or batched BF16 workloads may use the
   custom tiled fallback.

## Causal LM Support

- Added `examples/tiny_causal_lm_daedalus.py`: causal next-token predictor
  on arithmetic progressions. Uses `TransformerEncoderBlock` with a
  `make_causal_mask` additive mask, token+positional embeddings, a 2D
  `lm_head`, and greedy autoregressive generation. CUDA forward/backward
  tested; reaches ~96% token accuracy and perfect generation by epoch 30.
- Added `tests/python/test_tiny_causal_lm.py` covering causal mask shape and
  values, forward output shape, all-parameters backward, CUDA forward/backward,
  and generation smoke tests.

## Max/Argmax Support

- Added `reduce_max` / `max` and `argmax` as public CPU/CUDA reductions.
- CPU: two helpers (`cpu_max_all` for full reduction, `cpu_max_dim` for dim
  reduction) return `(Float32 values, Int64 indices)` pairs using a
  stride-based walk that handles non-contiguous inputs.
- CUDA: `reduce_max_kernel` + `reduce_max_partials_kernel` (two-pass global
  reduction with shared-memory `(float, int64_t)` pairs),
  `reduce_max_dim_kernel` (per-output-element dim reduction), and
  `max_scatter_grad_kernel` (scatter-based backward). Int64 index tensors
  are allocated directly via `TensorImpl` because `fill_ops` is float32-only.
- `MaxNode` backward scatters the upstream gradient to the argmax position
  only. Full-reduction backward materialises the flat index and scalar
  gradient to CPU, creates a zero gradient tensor, sets one element, and
  moves back to device. Dim-reduction CUDA backward calls
  `cuda_max_scatter_grad`; CPU backward loops over `outer × inner` output
  positions.
- Exposed as `daedalus.max`, `daedalus.argmax`, `Tensor.max`, `Tensor.argmax`,
  `functional.max`, and `functional.argmax`.
- Updated `Tensor.item()` to return `py::object` so Int64 scalars return a
  Python `int` rather than raising.
- Updated `examples/tiny_causal_lm_daedalus.py`: token accuracy now calls
  `dalus.argmax(log_probs.reshape([B*T, V]), dim=-1)` on device and brings
  only the `[B*T]` Int64 index tensor to CPU. Generation now calls
  `dalus.argmax(log_probs[0][T-1]).item()` — one device-side scalar, no
  host round-trip for the full logit tensor.
- 5-epoch CUDA smoke result (`--device cuda --epochs 5 --batch-size 64`):
  91.3% test accuracy, perfect step-2 generation after 5 epochs.
- Added `tests/python/test_max_argmax.py`: 48 tests covering full/dim
  reduction values, keepdim, negative dims, backward scatter, non-contiguous
  inputs, argmax dtype/no-grad, CUDA forward, and CUDA backward.

## Dtype Plumbing

- Expanded `DType` enum from four values (Float32, Float64, Int32, Int64) to
  nine: added Float16, BFloat16, UInt8, Int8, and Bool. `dtype_size()` and
  `dtype_str()` cover all nine; `DType` Python enum updated with all values.
- Lifted the float32-only restriction from `fill_ops`: `empty`/`zeros`/`ones`/
  `full` now work for all nine CPU dtypes. `zeros` uses `memset(0)` for
  dtype-agnostic zeroing; `full` dispatches via switch, with IEEE 754
  bit-conversion helpers (`f32_to_f16_bits`, `f32_to_bf16_bits`) for
  Float16/BFloat16. `fill_` remains float32-only (mutation API).
- Python `dalus.empty/zeros/ones/full` accept an optional `dtype=` string
  keyword (default `"float32"`), parsed by a `dtype_from_string` helper in
  `ops_bindings.cpp`.
- `from_numpy` now dispatches on numpy `kind`+`itemsize` instead of
  `py::dtype::of<T>()` comparisons. Float16 bits copy directly (IEEE 754
  layout matches `__half`/`uint16_t`). Bool uses numpy's 1-byte `bool_`
  layout, stored as `uint8_t`.
- `Tensor.item()` and `Tensor.tolist()` handle all nine dtypes.
  Float16/BFloat16 read-back uses `f16_bits_to_f32`/`bf16_bits_to_f32`
  helpers so Python receives a regular Python float.
- `make_contiguous_copy` non-contiguous stride walk replaced the hard-coded
  `float*` cast with a `char*`+`dtype_size` `memcpy`-per-element loop, making
  `Tensor.contiguous()` and same-device `Tensor.to()` dtype-generic. The
  `fill_ops` float32 workaround that forced direct `TensorImpl` construction
  for Int64 zero buffers (noted in the Max/Argmax pass) is now resolved.
- CPU/CUDA transfer (`Tensor.to`) already used `dtype_size` for byte counts
  and `cudaMemcpy` for raw bytes, so it required no changes; all nine dtypes
  transfer correctly without modification.
- Compute kernels (math, activations, reductions, matmul, attention) are
  unchanged and remain float32-only. Float16/BFloat16 CUDA compute and Float64
  CPU arithmetic are the next logical dtype phases.
- Added `tests/python/test_dtype_plumbing.py`: 51 tests covering `from_numpy`
  for all nine dtypes, fill ops with `dtype=` keyword, `tolist`/`item`
  correctness, CPU→CUDA→CPU round-trips for Float64/Float16/UInt8/Int8/Bool,
  and non-contiguous `contiguous()` copies for Int32, Int64, Float64, UInt8,
  Bool, and Float16.

## Float64 CPU And Float16 CUDA Compute

- **Float64 CPU arithmetic:** Templatized all CPU op files
  (`unary_ops.cpp`, `binary_ops.cpp`, `reduce_ops.cpp`, `matmul_ops.cpp`) on
  `T` using generic lambdas and `broadcast_apply_typed<T>` / `elementwise_typed<T>`
  / `cpu_reduce_all<T>` / `cpu_matmul<T>` helpers. Autograd backward seed uses
  `input.dtype()` rather than hardcoded Float32. Float64 is tested in
  `tests/python/test_float64.py` (32 tests) covering forward/backward for all
  core ops parity with PyTorch float64.

- **Float16 CUDA unary forward + backward:** Added `_half`
  kernel variants for neg, relu, sigmoid, tanh, leaky_relu, gelu, exp, sqrt,
  and reciprocal. All use `__half2float()`/`__float2half()` upcast-compute-
  downcast with FP32 math. Backward kernels follow the same pattern. CUDA
  `make_contiguous` (`cuda_gather_contiguous`) dispatches on dtype for Float16.

- **Float16 CUDA reductions/max:** Added `_half` variants for all
  sum, mean, max (forward + scatter-grad backward) kernels. `ReduceNode` mean
  backward replaces `mul_` (Float32-only) with a broadcast `mul` using a
  `full({}, scale, dtype)` scalar tensor. `MaxNode` backward handles Float16 via
  a raw `uint16_t` copy for the full-reduction case.

- **Float16 CUDA matmul:** Added `matmul_tiled_kernel_half` and
  `batched_matmul_tiled_kernel_half` using float32 shared-memory tiles and
  `__half` global I/O. Both 2D and batched 3D paths dispatch on dtype.

- **Float16 CUDA broadcast backward:** Added `unbroadcast_kernel_half`
  that reads `__half` and atomicAdds to a float32 intermediate buffer (avoiding
  `atomicAdd(__half*)` which requires sm_70+). A separate `cast_f32_to_f16_kernel`
  converts the result. All broadcast add/mul backward paths route through this.

- **Float16 CUDA Conv2D:** Added eight `_half` kernel variants:
  naive and tiled forward, naive and tiled grad_input, naive grad_weight,
  reduction grad_weight, naive grad_bias, and reduction grad_bias. All use FP16
  global I/O with FP32 shared-memory tiles and FP32 block-sum accumulation.
  Specialized Float32 paths (optimized_v2 grad_input, grouped3x3/v2 grad_weight,
  fused weight+bias) are bypassed for Float16 via dtype guards. The
  `conv2d_ops.cpp` dtype guard was restructured to allow Float16 on the CUDA
  branch only.

- **Tests:** `tests/python/test_float16_cuda.py` grew to 52 tests across all
  areas: 1 dtype tag, 4 binary forward/backward, 9 unary forward, 10 unary
  backward, 7 reduction backward, 3 matmul, 3 broadcast backward, and 6 Conv2D.
  All compared against PyTorch float16 on CUDA with `atol=5e-3` (pointwise) or
  `atol=0.1` (Conv2D).

## BFloat16 CUDA Compute And AMP Stack

- **BFloat16 CUDA compute:** Added `__nv_bfloat16` kernel variants for unary
  ops (neg, relu, sigmoid, tanh, leaky_relu, gelu, exp, sqrt, reciprocal),
  binary ops (add/mul including broadcast backward), reductions/max/argmax,
  matmul (2D and batched 3D), contiguous copy, and Conv2D forward/backward. All
  BF16 kernels use BF16 storage with FP32 accumulation. Op coverage matches
  Float16. Specialized Float32 Conv2D paths are bypassed for BFloat16 via dtype
  guards.

- **`da.cast` / `Tensor.cast`:** CPU path converts between any dtype pair via
  double as a universal intermediate, implemented in `src/ops/cpu/cast_ops.cpp`.
  CUDA path (`src/ops/cuda/cast_kernels.cu`) supports Float32↔Float16,
  Float32↔BFloat16, and Float16↔BFloat16. Kernel names use a `castop_` prefix
  to avoid ODR conflicts with `binary_kernels.cu`. Exposed as `da.cast(t, dtype)`
  and `t.cast(dtype)` via pybind11.

- **`Module.cast(dtype)`, `Module.half()`, `Module.bfloat16()`:** Recursive
  in-place parameter dtype conversion. Each parameter is re-cast and re-assigned
  with `requires_grad=True`. Children are walked depth-first. Implemented in
  `python/daedalus/nn/module.py`.

- **`amp.MixedPrecisionOptimizer`:** Maintains FP32 master weights alongside
  FP16/BF16 model params. At init, low-precision params are upcast and handed to
  the inner optimizer. `step()` casts low-precision grads to FP32, runs the
  inner optimizer, then calls `sync_to_model()` to cast masters back. FP32 params
  use the model param directly as master. `state_dict()` / `load_state_dict()`
  preserve FP32 master weights and the wrapped optimizer state for checkpoint
  resume.

- **`amp.GradScaler`:** Dynamic loss scaler. `scale(loss)` multiplies the loss
  by the current scale using a dtype-matched scale tensor.
  `unscale_(mp_optimizer)` casts low-precision grads to FP32, divides by scale,
  and records whether gradients are finite (idempotent, guarded by `_unscaled`).
  `step(mp_optimizer)` skips the optimizer update when non-finite gradients were
  found; otherwise it steps FP32 master weights and syncs them back to the
  model. `update()` applies scale backoff/growth. `GradScaler(enabled=False)`
  is the typical BF16 path (no scaling needed). The scaler exposes
  `state_dict()` / `load_state_dict()` so scale, growth tracker, and dynamic
  scaling hyperparameters can be checkpointed.

- **AMP smoke tests:** `tests/python/test_amp_smoke.py` — 15 CUDA-gated tests
  (8 FP16, 7 BF16) on a 3-layer SmallMLP. Verify params update, dtypes
  preserved, `requires_grad` preserved, loss decreases over 10 steps (lr=0.05),
  SGD path, explicit `unscale_()` before `step()`, and BF16 disabled-scaler path.
  `tests/python/test_grad_scaler.py` — 36 tests covering GradScaler property,
  dynamic scale backoff/growth, optimizer-step skipping, scale/unscale, and
  full-cycle behavior on CPU (FP32) and CUDA (FP16/BF16).
