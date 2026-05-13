#pragma once
#include <daedalus/core/tensor.h>
#include <cstdint>

// 2-D max pooling (CPU, float32, contiguous).
//   input : [N, C, H, W]
// Returns [N, C, H_out, W_out] where
//   H_out = (H + 2*pad_h - kernel_h) / stride_h + 1
//   W_out = (W + 2*pad_w - kernel_w) / stride_w + 1
Tensor maxpool2d(const Tensor& input,
                 int64_t kernel_h, int64_t kernel_w,
                 int64_t stride_h, int64_t stride_w,
                 int64_t pad_h = 0, int64_t pad_w = 0);
