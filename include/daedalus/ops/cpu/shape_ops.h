#pragma once
#include <cstdint>
#include <vector>

#include <daedalus/core/tensor.h>

Tensor reshape    (const Tensor& input, const std::vector<int64_t>& new_shape);
Tensor transpose  (const Tensor& input, int64_t dim0, int64_t dim1);
Tensor contiguous (const Tensor& input);
