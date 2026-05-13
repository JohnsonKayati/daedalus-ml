#include <daedalus/ops/cpu/cast_ops.h>
#include <daedalus/ops/cpu/fill_ops.h>
#include <daedalus/ops/cpu/shape_ops.h>
#include <daedalus/core/tensor_impl.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#ifdef WITH_CUDA
#include <daedalus/ops/cuda/cast_kernels.h>
#endif

// Bit-level conversion helpers.

static float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp5 = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp5 == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal half → normalised float
            uint32_t m = mant, e = 127u - 14u;
            while (!(m & 0x400u)) { m <<= 1; --e; }
            bits = sign | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp5 == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);   // ±inf or NaN
    } else {
        bits = sign | ((exp5 + 127u - 15u) << 23) | (mant << 13);
    }
    float f; std::memcpy(&f, &bits, 4); return f;
}

static float bf16_bits_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f; std::memcpy(&f, &bits, 4); return f;
}

static uint16_t f32_to_f16_bits(float val) {
    uint32_t x; std::memcpy(&x, &val, 4);
    const uint32_t sign  = (x >> 31) & 0x1u;
    const int32_t  exp32 = static_cast<int32_t>((x >> 23) & 0xffu) - 127;
    const uint32_t mant  = x & 0x7fffffu;
    if ((x & 0x7fffffffu) == 0u) return static_cast<uint16_t>(sign << 15);
    if (exp32 > 15)              return static_cast<uint16_t>((sign << 15) | 0x7c00u);
    if (exp32 < -24)             return static_cast<uint16_t>(sign << 15);
    if (exp32 < -14) {
        const uint32_t shift = static_cast<uint32_t>(1 - exp32 - 14 + 13);
        return static_cast<uint16_t>((sign << 15) | ((mant | 0x800000u) >> shift));
    }
    return static_cast<uint16_t>((sign << 15)
                                 | (static_cast<uint32_t>(exp32 + 15) << 10)
                                 | (mant >> 13));
}

static uint16_t f32_to_bf16_bits(float val) {
    uint32_t x; std::memcpy(&x, &val, 4);
    // Round-to-nearest, ties-to-even
    uint32_t rounding = 0x7fffu + ((x >> 16) & 1u);
    x += rounding;
    return static_cast<uint16_t>(x >> 16);
}

// Universal element read/write helpers for contiguous buffers.

static double read_elem(const void* data, DType dt, int64_t i) {
    switch (dt) {
        case DType::Float32:  return static_cast<double>(static_cast<const float*>   (data)[i]);
        case DType::Float64:  return                     static_cast<const double*>  (data)[i];
        case DType::Float16:  return static_cast<double>(f16_bits_to_f32(static_cast<const uint16_t*>(data)[i]));
        case DType::BFloat16: return static_cast<double>(bf16_bits_to_f32(static_cast<const uint16_t*>(data)[i]));
        case DType::Int32:    return static_cast<double>(static_cast<const int32_t*> (data)[i]);
        case DType::Int64:    return static_cast<double>(static_cast<const int64_t*> (data)[i]);
        case DType::UInt8:    return static_cast<double>(static_cast<const uint8_t*> (data)[i]);
        case DType::Int8:     return static_cast<double>(static_cast<const int8_t*>  (data)[i]);
        case DType::Bool:     return static_cast<double>(static_cast<const uint8_t*> (data)[i] ? 1 : 0);
    }
    return 0.0;
}

static void write_elem(void* data, DType dt, int64_t i, double v) {
    switch (dt) {
        case DType::Float32:  static_cast<float*>   (data)[i] = static_cast<float>(v);           break;
        case DType::Float64:  static_cast<double*>  (data)[i] = v;                               break;
        case DType::Float16:  static_cast<uint16_t*>(data)[i] = f32_to_f16_bits(static_cast<float>(v)); break;
        case DType::BFloat16: static_cast<uint16_t*>(data)[i] = f32_to_bf16_bits(static_cast<float>(v)); break;
        case DType::Int32:    static_cast<int32_t*> (data)[i] = static_cast<int32_t>(v);         break;
        case DType::Int64:    static_cast<int64_t*> (data)[i] = static_cast<int64_t>(v);         break;
        case DType::UInt8:    static_cast<uint8_t*> (data)[i] = static_cast<uint8_t>(v);         break;
        case DType::Int8:     static_cast<int8_t*>  (data)[i] = static_cast<int8_t>(v);          break;
        case DType::Bool:     static_cast<uint8_t*> (data)[i] = (v != 0.0) ? 1u : 0u;            break;
    }
}

// Public cast operation.

Tensor cast(const Tensor& src, DType dst_dtype) {
    if (src.device().is_cuda()) {
#ifdef WITH_CUDA
        return cuda_cast(src, dst_dtype);
#else
        throw std::runtime_error("cast: CUDA tensor requires a CUDA build");
#endif
    }

    // Same-dtype: return a contiguous copy.
    if (src.dtype() == dst_dtype)
        return contiguous(src);

    // Ensure source is contiguous before reading linearly.
    const Tensor s = src.is_contiguous() ? src : contiguous(src);
    const int64_t n = s.numel();

    Tensor dst(std::make_shared<TensorImpl>(s.shape(), dst_dtype, s.device()));
    const void* src_data = s.data();
    void*       dst_data = dst.data();

    for (int64_t i = 0; i < n; ++i)
        write_elem(dst_data, dst_dtype, i, read_elem(src_data, s.dtype(), i));

    return dst;
}
