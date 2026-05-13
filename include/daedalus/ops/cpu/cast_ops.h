#pragma once
#include <daedalus/core/dtype.h>
#include <daedalus/core/tensor.h>

// Return a new contiguous tensor with the same shape and device as `src` but
// with dtype `dst_dtype`.  Values are converted element-wise.
//
// CPU: all DType pairs supported.
// CUDA: Float32<->Float16 and Float32<->BFloat16; same-dtype is a no-op copy.
Tensor cast(const Tensor& src, DType dst_dtype);
