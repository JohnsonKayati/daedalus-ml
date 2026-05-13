#include <daedalus/ops/cpu/fill_ops.h>
#include <daedalus/core/tensor_impl.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>

static void require_cpu(const Device& device) {
    if (!device.is_cpu())
        throw std::runtime_error("fill ops: only CPU supported");
}

// float32 → IEEE 754 float16 bit pattern.
static uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign  = (x >> 31) & 0x1u;
    const int32_t  exp32 = static_cast<int32_t>((x >> 23) & 0xFFu) - 127;
    const uint32_t mant  = x & 0x7FFFFFu;
    if ((x & 0x7FFFFFFFu) == 0u) return static_cast<uint16_t>(sign << 15);   // ±0
    if (exp32 > 15)               return static_cast<uint16_t>((sign << 15) | 0x7C00u); // ±inf
    if (exp32 < -24)              return static_cast<uint16_t>(sign << 15);   // underflow → 0
    if (exp32 < -14) {
        // Subnormal float16
        const uint32_t shift = static_cast<uint32_t>(1 - exp32 - 14 + 13);
        return static_cast<uint16_t>((sign << 15) | ((mant | 0x800000u) >> shift));
    }
    return static_cast<uint16_t>((sign << 15)
                                 | (static_cast<uint32_t>(exp32 + 15) << 10)
                                 | (mant >> 13));
}

// float32 → bfloat16 bit pattern (truncate lower 16 mantissa bits).
static uint16_t f32_to_bf16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    return static_cast<uint16_t>(x >> 16);
}

Tensor empty(const std::vector<int64_t>& shape, DType dtype, Device device) {
    require_cpu(device);
    return Tensor(std::make_shared<TensorImpl>(shape, dtype, device));
}

Tensor zeros(const std::vector<int64_t>& shape, DType dtype, Device device) {
    Tensor t = empty(shape, dtype, device);
    std::memset(t.data(), 0, static_cast<size_t>(t.numel()) * dtype_size(dtype));
    return t;
}

Tensor ones(const std::vector<int64_t>& shape, DType dtype, Device device) {
    return full(shape, 1.0f, dtype, device);
}

Tensor full(const std::vector<int64_t>& shape, float value, DType dtype, Device device) {
    Tensor t = empty(shape, dtype, device);
    const int64_t n = t.numel();
    switch (dtype) {
        case DType::Float32: {
            auto* p = static_cast<float*>(t.data());
            for (int64_t i = 0; i < n; ++i) p[i] = value;
            break;
        }
        case DType::Float64: {
            auto* p = static_cast<double*>(t.data());
            for (int64_t i = 0; i < n; ++i) p[i] = static_cast<double>(value);
            break;
        }
        case DType::Float16: {
            auto* p    = static_cast<uint16_t*>(t.data());
            const uint16_t bits = f32_to_f16_bits(value);
            for (int64_t i = 0; i < n; ++i) p[i] = bits;
            break;
        }
        case DType::BFloat16: {
            auto* p    = static_cast<uint16_t*>(t.data());
            const uint16_t bits = f32_to_bf16_bits(value);
            for (int64_t i = 0; i < n; ++i) p[i] = bits;
            break;
        }
        case DType::Int64: {
            auto* p = static_cast<int64_t*>(t.data());
            for (int64_t i = 0; i < n; ++i) p[i] = static_cast<int64_t>(value);
            break;
        }
        case DType::Int32: {
            auto* p = static_cast<int32_t*>(t.data());
            for (int64_t i = 0; i < n; ++i) p[i] = static_cast<int32_t>(value);
            break;
        }
        case DType::UInt8: {
            auto* p = static_cast<uint8_t*>(t.data());
            for (int64_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>(value);
            break;
        }
        case DType::Int8: {
            auto* p = static_cast<int8_t*>(t.data());
            for (int64_t i = 0; i < n; ++i) p[i] = static_cast<int8_t>(value);
            break;
        }
        case DType::Bool: {
            auto* p = static_cast<uint8_t*>(t.data());
            const uint8_t bv = (value != 0.0f) ? 1u : 0u;
            for (int64_t i = 0; i < n; ++i) p[i] = bv;
            break;
        }
    }
    return t;
}

void fill_(Tensor& t, float value) {
    if (t.dtype() != DType::Float32)
        throw std::runtime_error("fill_: only float32 supported");
    if (!t.device().is_cpu())
        throw std::runtime_error("fill_: only CPU supported");

    float* base = static_cast<float*>(t.data());
    const int64_t n = t.numel();

    if (t.is_contiguous()) {
        for (int64_t i = 0; i < n; ++i) base[i] = value;
        return;
    }

    const auto& shape   = t.shape();
    const auto& strides = t.strides();
    const int ndim = static_cast<int>(shape.size());

    if (ndim == 0) { *base = value; return; }

    std::vector<int64_t> idx(ndim, 0);
    for (int64_t elem = 0; elem < n; ++elem) {
        int64_t offset = 0;
        for (int d = 0; d < ndim; ++d) offset += idx[d] * strides[d];
        base[offset] = value;

        for (int d = ndim - 1; d >= 0; --d) {
            if (++idx[d] < shape[d]) break;
            idx[d] = 0;
        }
    }
}
