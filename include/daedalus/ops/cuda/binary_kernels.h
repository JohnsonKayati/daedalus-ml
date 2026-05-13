#pragma once
#include <daedalus/core/tensor.h>
#include <vector>

// CUDA add with NumPy-style broadcasting.
// Preconditions (caller must verify): both tensors are contiguous float32 on
// the same CUDA device. Handles shape broadcasting; throws on shape mismatch.
Tensor cuda_add(const Tensor& a, const Tensor& b);

// CUDA element-wise multiply with NumPy-style broadcasting.
// Same preconditions as cuda_add.
Tensor cuda_mul(const Tensor& a, const Tensor& b);

// Reduce `grad` to `target_shape` by summing over broadcast dimensions.
// Returns grad unchanged (zero-copy) when shapes already match.
// Accepts float32 or float16; float16 accumulates in float32 internally.
Tensor cuda_unbroadcast(const Tensor& grad,
                        const std::vector<int64_t>& target_shape);

// In-place: a[i] += alpha * b[i].  Both tensors must be contiguous float32
// on the same CUDA device with identical shapes (no broadcasting).
void cuda_add_(Tensor& a, const Tensor& b, float alpha);

// In-place: a[i] *= alpha.  Tensor must be contiguous float32 on CUDA.
void cuda_mul_(Tensor& a, float alpha);
