#pragma once
#include <daedalus/core/tensor.h>

// Row-wise (last-dim) numerically stable softmax.
// Supports 2D float32 tensors only. CUDA and CPU paths both require
// contiguous input.
Tensor softmax(const Tensor& t);

// Numerically stable log_softmax along `dim`.
// Supports contiguous float32 tensors on CPU and CUDA.
Tensor log_softmax(const Tensor& t, int64_t dim = -1);

// Backward for log_softmax:
// grad_input = grad_output - softmax(input) * sum(grad_output, dim, keepdim=True)
Tensor log_softmax_backward(const Tensor& input,
                            const Tensor& grad_output,
                            int64_t dim);
