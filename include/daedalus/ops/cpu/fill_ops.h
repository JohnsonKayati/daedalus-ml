#pragma once
#include <cstdint>
#include <vector>

#include <daedalus/device/device.h>
#include <daedalus/core/dtype.h>
#include <daedalus/core/tensor.h>

Tensor empty(const std::vector<int64_t>& shape,
             DType  dtype  = DType::Float32,
             Device device = Device{});

Tensor zeros(const std::vector<int64_t>& shape,
             DType  dtype  = DType::Float32,
             Device device = Device{});

Tensor ones(const std::vector<int64_t>& shape,
            DType  dtype  = DType::Float32,
            Device device = Device{});

Tensor full(const std::vector<int64_t>& shape,
            float  value,
            DType  dtype  = DType::Float32,
            Device device = Device{});

// In-place fill: writes `value` into every logical element of `t`.
// Supports both contiguous and non-contiguous (stride-based) tensors.
void fill_(Tensor& t, float value);
