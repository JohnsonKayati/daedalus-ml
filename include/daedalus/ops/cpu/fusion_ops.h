#pragma once
#include <daedalus/core/tensor.h>

// Prototype forward-only fused op:
//   relu(x @ weight + bias)
// Supports 2-D x/weight and 1-D bias.
Tensor fused_linear_relu(const Tensor& x, const Tensor& weight, const Tensor& bias);
