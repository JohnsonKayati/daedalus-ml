#pragma once
#include <daedalus/core/dtype.h>
#include <daedalus/core/tensor.h>

// Cast src to dst_dtype on CUDA.
// Supported: Float32<->Float16, Float32<->BFloat16, same-dtype (copy).
// Unsupported pairs throw std::runtime_error.
Tensor cuda_cast(const Tensor& src, DType dst_dtype);

// Copy src float32 values into an existing CUDA destination, casting in-place.
// Supported destinations: Float16, BFloat16, Float32.
void cuda_copy_cast_float32_to_(Tensor& dst, const Tensor& src);
