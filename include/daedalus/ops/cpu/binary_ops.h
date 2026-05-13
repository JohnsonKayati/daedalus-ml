#pragma once
#include <cstdint>
#include <vector>
#include <daedalus/core/tensor.h>

// Throw std::runtime_error on mismatch.
void check_same_shape (const Tensor& a, const Tensor& b);
void check_same_dtype (const Tensor& a, const Tensor& b);
void check_same_device(const Tensor& a, const Tensor& b);

// Returns the broadcasted output shape (NumPy/PyTorch semantics).
std::vector<int64_t> broadcast_shape(const std::vector<int64_t>& a,
                                     const std::vector<int64_t>& b);

Tensor add(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);

// In-place: a += alpha * b.  Does NOT touch autograd metadata.
// Requires identical shapes, float32, contiguous, CPU.
void add_(Tensor& a, const Tensor& b, float alpha = 1.0f);

// In-place: a *= alpha.  Does NOT touch autograd metadata.
void mul_(Tensor& a, float alpha);
