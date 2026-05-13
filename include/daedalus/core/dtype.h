#pragma once
#include <cstddef>

enum class DType {
    Float32,
    Float64,
    Float16,
    BFloat16,
    Int32,
    Int64,
    UInt8,
    Int8,
    Bool,
};

size_t dtype_size(DType dtype);