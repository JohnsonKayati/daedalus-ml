#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <daedalus/core/tensor.h>
#include <daedalus/core/tensor_impl.h>
#include <daedalus/core/dtype.h>
#include <daedalus/ops/cpu/binary_ops.h>
#include <daedalus/ops/cpu/shape_ops.h>
#include <daedalus/ops/cpu/fill_ops.h>
#include <daedalus/ops/cpu/reduce_ops.h>
#include <daedalus/ops/cpu/unary_ops.h>
#include <daedalus/ops/cpu/matmul_ops.h>
#include <daedalus/ops/cpu/softmax_ops.h>
#include <daedalus/ops/cpu/cast_ops.h>
#include <daedalus/utils/logging.h>

#include <cstring>
#include <cmath>
#include <sstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef WITH_CUDA
#include <cuda_runtime_api.h>
#include <daedalus/ops/cuda/cast_kernels.h>
#include <daedalus/ops/cuda/unary_kernels.h>
#endif

namespace py = pybind11;

struct PyNumel {
    int64_t value;
    int64_t operator()() const { return value; }
    bool operator==(int64_t other) const { return value == other; }
};

static std::string dtype_str(DType d) {
    switch (d) {
        case DType::Float32:  return "float32";
        case DType::Float64:  return "float64";
        case DType::Float16:  return "float16";
        case DType::BFloat16: return "bfloat16";
        case DType::Int32:    return "int32";
        case DType::Int64:    return "int64";
        case DType::UInt8:    return "uint8";
        case DType::Int8:     return "int8";
        case DType::Bool:     return "bool";
    }
    return "unknown";
}

static DType dtype_from_string(const std::string& s) {
    if (s == "float32")  return DType::Float32;
    if (s == "float64")  return DType::Float64;
    if (s == "float16")  return DType::Float16;
    if (s == "bfloat16") return DType::BFloat16;
    if (s == "int32")    return DType::Int32;
    if (s == "int64")    return DType::Int64;
    if (s == "uint8")    return DType::UInt8;
    if (s == "int8")     return DType::Int8;
    if (s == "bool")     return DType::Bool;
    throw std::invalid_argument("unknown dtype: " + s);
}

static void copy_flat_range(Tensor& dst, int64_t dst_offset, const Tensor& src) {
    if (!dst.is_contiguous() || !src.is_contiguous())
        throw std::runtime_error("copy_flat_range: tensors must be contiguous");
    if (dst.dtype() != src.dtype())
        throw std::runtime_error("copy_flat_range: dtype mismatch");
    if (dst.device() != src.device())
        throw std::runtime_error("copy_flat_range: device mismatch");
    if (dst_offset < 0 || dst_offset + src.numel() > dst.numel())
        throw std::out_of_range("copy_flat_range: destination range out of bounds");

    const size_t esz = dtype_size(dst.dtype());
    char* dst_ptr = static_cast<char*>(dst.data()) + dst_offset * static_cast<int64_t>(esz);
    const char* src_ptr = static_cast<const char*>(src.data());
    const size_t nbytes = static_cast<size_t>(src.numel()) * esz;
    if (nbytes == 0) return;

    if (dst.device().is_cuda()) {
#ifdef WITH_CUDA
        cudaError_t err = cudaSetDevice(dst.device().index);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
        err = cudaMemcpy(dst_ptr, src_ptr, nbytes, cudaMemcpyDeviceToDevice);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
#else
        throw std::runtime_error("copy_flat_range: CUDA is not available in this build");
#endif
    } else {
        std::memcpy(dst_ptr, src_ptr, nbytes);
    }
}

static void copy_flat_range_to(const Tensor& src, int64_t src_offset, Tensor& dst) {
    if (!src.is_contiguous() || !dst.is_contiguous())
        throw std::runtime_error("copy_flat_range_to: tensors must be contiguous");
    if (src.dtype() != dst.dtype())
        throw std::runtime_error("copy_flat_range_to: dtype mismatch");
    if (src.device() != dst.device())
        throw std::runtime_error("copy_flat_range_to: device mismatch");
    if (src_offset < 0 || src_offset + dst.numel() > src.numel())
        throw std::out_of_range("copy_flat_range_to: source range out of bounds");

    const size_t esz = dtype_size(src.dtype());
    const char* src_ptr = static_cast<const char*>(src.data()) + src_offset * static_cast<int64_t>(esz);
    char* dst_ptr = static_cast<char*>(dst.data());
    const size_t nbytes = static_cast<size_t>(dst.numel()) * esz;
    if (nbytes == 0) return;

    if (src.device().is_cuda()) {
#ifdef WITH_CUDA
        cudaError_t err = cudaSetDevice(src.device().index);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
        err = cudaMemcpy(dst_ptr, src_ptr, nbytes, cudaMemcpyDeviceToDevice);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
#else
        throw std::runtime_error("copy_flat_range_to: CUDA is not available in this build");
#endif
    } else {
        std::memcpy(dst_ptr, src_ptr, nbytes);
    }
}

// float16 / bfloat16 bit-pattern → float32 for host read-back.
static float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign  = (h >> 15) & 0x1u;
    const uint32_t exp16 = (h >> 10) & 0x1Fu;
    const uint32_t mant  = h & 0x3FFu;
    uint32_t x;
    if (exp16 == 0u) {
        if (mant == 0u) { x = sign << 31; }
        else {
            uint32_t e = 0u, m = mant;
            while (!(m & 0x400u)) { m <<= 1; ++e; }
            x = (sign << 31) | ((127u - 14u - e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp16 == 31u) {
        x = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        x = (sign << 31) | ((exp16 - 15u + 127u) << 23) | (mant << 13);
    }
    float f; std::memcpy(&f, &x, 4); return f;
}

static float bf16_bits_to_f32(uint16_t b) {
    uint32_t x = static_cast<uint32_t>(b) << 16;
    float f; std::memcpy(&f, &x, 4); return f;
}

static bool isfinite_all_impl(const Tensor& t) {
    const DType dt = t.dtype();
    if (dt != DType::Float32 && dt != DType::Float64 &&
        dt != DType::Float16 && dt != DType::BFloat16) {
        return true;
    }

    if (t.device().is_cuda()) {
#ifdef WITH_CUDA
        return cuda_isfinite_all(t);
#else
        throw std::runtime_error("isfinite_all: CUDA is not available in this build");
#endif
    }

    Tensor materialized = t;
    auto finite_at = [&](int64_t off) -> bool {
        if (dt == DType::Float32)
            return std::isfinite(static_cast<const float*>(materialized.data())[off]);
        if (dt == DType::Float64)
            return std::isfinite(static_cast<const double*>(materialized.data())[off]);
        if (dt == DType::Float16)
            return std::isfinite(f16_bits_to_f32(
                static_cast<const uint16_t*>(materialized.data())[off]));
        return std::isfinite(bf16_bits_to_f32(
            static_cast<const uint16_t*>(materialized.data())[off]));
    };

    const int64_t n = materialized.numel();
    if (materialized.is_contiguous()) {
        for (int64_t i = 0; i < n; ++i) {
            if (!finite_at(i)) return false;
        }
        return true;
    }

    const auto& sh = materialized.shape();
    const auto& st = materialized.strides();
    const int ndim = static_cast<int>(sh.size());
    if (ndim == 0) return finite_at(0);
    std::vector<int64_t> idx(ndim, 0);
    for (int64_t elem = 0; elem < n; ++elem) {
        int64_t off = 0;
        for (int d = 0; d < ndim; ++d) off += idx[d] * st[d];
        if (!finite_at(off)) return false;
        for (int d = ndim - 1; d >= 0; --d) {
            if (++idx[d] < sh[d]) break;
            idx[d] = 0;
        }
    }
    return true;
}

static py::tuple amp_unscale_to_float32_and_check_impl(const Tensor& grad,
                                                       float inv_scale) {
    if (!grad.device().is_cuda()) {
        throw std::runtime_error(
            "_amp_unscale_to_float32_and_check: CUDA tensor required");
    }
#ifdef WITH_CUDA
    auto result = cuda_unscale_to_float32_and_check(grad, inv_scale);
    return py::make_tuple(result.first, result.second);
#else
    throw std::runtime_error(
        "_amp_unscale_to_float32_and_check: CUDA is not available in this build");
#endif
}

static void amp_copy_master_to_model_impl(Tensor& dst, const Tensor& src) {
    if (!dst.device().is_cuda() || !src.device().is_cuda()) {
        throw std::runtime_error("_amp_copy_master_to_model_: CUDA tensors required");
    }
#ifdef WITH_CUDA
    cuda_copy_cast_float32_to_(dst, src);
#else
    throw std::runtime_error(
        "_amp_copy_master_to_model_: CUDA is not available in this build");
#endif
}

// Resolve a single dimension index (supports negative), with a clear error.
static int64_t resolve_idx(int64_t i, int64_t size, int dim) {
    const int64_t orig = i;
    if (i < 0) i += size;
    if (i < 0 || i >= size)
        throw std::out_of_range(
            "index " + std::to_string(orig) +
            " is out of bounds for dimension " + std::to_string(dim) +
            " with size " + std::to_string(size));
    return i;
}

// Compute element offset (in floats from data()) for a full N-dimensional index.
static int64_t multi_index_offset(const Tensor& t,
                                   const std::vector<int64_t>& indices) {
    const auto& sh = t.shape();
    const auto& st = t.strides();
    const int ndim = static_cast<int>(sh.size());
    if (static_cast<int>(indices.size()) != ndim)
        throw std::invalid_argument(
            "indexing: tensor has " + std::to_string(ndim) +
            " dimension(s) but " + std::to_string(indices.size()) +
            " index/indices were provided");
    int64_t offset = 0;
    for (int d = 0; d < ndim; ++d)
        offset += resolve_idx(indices[d], sh[d], d) * st[d];
    return offset;
}


// Parse a Python key (int or tuple/list of ints) into a flat index vector.
static std::vector<int64_t> parse_key(py::object key) {
    if (py::isinstance<py::int_>(key))
        return {py::cast<int64_t>(key)};
    return py::cast<std::vector<int64_t>>(key);
}

void bind_tensor(py::module_& m) {
    m.def("isfinite_all", &isfinite_all_impl, py::arg("tensor"));
    m.def("_amp_unscale_to_float32_and_check",
          &amp_unscale_to_float32_and_check_impl,
          py::arg("grad"),
          py::arg("inv_scale"));
    m.def("_amp_copy_master_to_model_",
          &amp_copy_master_to_model_impl,
          py::arg("destination"),
          py::arg("master"));

    py::class_<PyNumel>(m, "_Numel")
        .def("__call__", &PyNumel::operator())
        .def("__eq__",   &PyNumel::operator==)
        .def("__int__",  [](const PyNumel& n) { return n.value; })
        .def("__index__",[](const PyNumel& n) { return n.value; })
        .def("__repr__", [](const PyNumel& n) { return std::to_string(n.value); });

    py::class_<Tensor>(m, "Tensor")
        // Metadata properties.
        .def_property_readonly("shape", [](const Tensor& t) {
            py::list lst = py::cast(t.shape());
            return py::tuple(lst);
        })
        .def_property_readonly("strides", [](const Tensor& t) {
            py::list lst = py::cast(t.strides());
            return py::tuple(lst);
        })
        .def_property_readonly("numel",  [](const Tensor& t) { return PyNumel{t.numel()}; })
        .def_property_readonly("ndim",   &Tensor::ndim)
        .def_property_readonly("is_contiguous", &Tensor::is_contiguous)
        .def_property_readonly("dtype", [](const Tensor& t) {
            return dtype_str(t.dtype());
        })
        .def_property_readonly("storage_offset", [](const Tensor& t) {
            return t.impl()->storage_offset();
        })
        .def_property_readonly("_impl_id", [](const Tensor& t) {
            return reinterpret_cast<uintptr_t>(t.impl().get());
        })
        // Autograd metadata.
        .def_property_readonly("requires_grad", &Tensor::requires_grad)
        .def("requires_grad_", [](Tensor& self, bool value) -> Tensor& {
            return self.requires_grad_(value);
        }, py::return_value_policy::reference_internal)
        .def_property_readonly("is_leaf", &Tensor::is_leaf)
        .def_property_readonly("grad", [](Tensor& self) -> py::object {
            if (!self.has_grad()) return py::none();
            return py::cast(self.grad());
        })
        .def("set_grad", &Tensor::set_grad, py::arg("grad"))
        .def("zero_grad", &Tensor::zero_grad)
        .def("isfinite_all", &isfinite_all_impl)
        .def("_register_post_accumulate_grad_hook", [](Tensor& self, py::function hook) {
            self.add_post_accumulate_grad_hook([hook]() {
                py::gil_scoped_acquire gil;
                hook();
            });
        }, py::arg("hook"))
        .def_property_readonly("_has_grad_fn", &Tensor::has_grad_fn)
        .def("backward", &Tensor::backward, py::arg("retain_graph") = false)
        // Scalar and bulk reads.
        .def("tolist", [](const Tensor& t) -> py::list {
            Tensor materialized = t;
            // For CUDA tensors, bring data to CPU first.
            if (t.device().is_cuda()) {
                daedalus_log_device_fallback("Tensor.tolist",
                    "copying CUDA tensor to CPU for host materialization");
                materialized = t.to(Device{DeviceType::CPU, 0});
            }
            const int64_t n = materialized.numel();
            auto append_at = [&](py::list& out, int64_t off) {
                const DType dt = materialized.dtype();
                if (dt == DType::Float32) {
                    out.append(static_cast<const float*>(materialized.data())[off]);
                } else if (dt == DType::Float64) {
                    out.append(static_cast<const double*>(materialized.data())[off]);
                } else if (dt == DType::Int32) {
                    out.append(static_cast<const int32_t*>(materialized.data())[off]);
                } else if (dt == DType::Int64) {
                    out.append(static_cast<const int64_t*>(materialized.data())[off]);
                } else if (dt == DType::UInt8) {
                    out.append(static_cast<int>(
                        static_cast<const uint8_t*>(materialized.data())[off]));
                } else if (dt == DType::Int8) {
                    out.append(static_cast<int>(
                        static_cast<const int8_t*>(materialized.data())[off]));
                } else if (dt == DType::Bool) {
                    out.append(static_cast<bool>(
                        static_cast<const uint8_t*>(materialized.data())[off]));
                } else if (dt == DType::Float16) {
                    out.append(f16_bits_to_f32(
                        static_cast<const uint16_t*>(materialized.data())[off]));
                } else if (dt == DType::BFloat16) {
                    out.append(bf16_bits_to_f32(
                        static_cast<const uint16_t*>(materialized.data())[off]));
                } else {
                    throw std::runtime_error("tolist() unsupported dtype");
                }
            };
            py::list out;
            if (materialized.is_contiguous()) {
                for (int64_t i = 0; i < n; ++i) append_at(out, i);
                return out;
            }
            // Non-contiguous: stride-based walk in logical row-major order.
            const auto& sh = materialized.shape();
            const auto& st = materialized.strides();
            const int ndim  = static_cast<int>(sh.size());
            if (ndim == 0) { append_at(out, 0); return out; }
            std::vector<int64_t> idx(ndim, 0);
            for (int64_t elem = 0; elem < n; ++elem) {
                int64_t off = 0;
                for (int d = 0; d < ndim; ++d) off += idx[d] * st[d];
                append_at(out, off);
                for (int d = ndim - 1; d >= 0; --d) {
                    if (++idx[d] < sh[d]) break;
                    idx[d] = 0;
                }
            }
            return out;
        })
        .def("item", [](const Tensor& t) -> py::object {
            if (t.numel() != 1)
                throw std::runtime_error(
                    "item(): tensor has " + std::to_string(t.numel()) +
                    " element(s); item() requires exactly 1");
            Tensor cpu = t;
            if (t.device().is_cuda()) {
                daedalus_log_device_fallback("Tensor.item",
                    "copying CUDA scalar to CPU for host materialization");
                cpu = t.to(Device{DeviceType::CPU, 0});
            }
            if (cpu.dtype() == DType::Float32)
                return py::cast(*static_cast<const float*>(cpu.data()));
            if (cpu.dtype() == DType::Float64)
                return py::cast(*static_cast<const double*>(cpu.data()));
            if (cpu.dtype() == DType::Int64)
                return py::cast(*static_cast<const int64_t*>(cpu.data()));
            if (cpu.dtype() == DType::Int32)
                return py::cast(*static_cast<const int32_t*>(cpu.data()));
            if (cpu.dtype() == DType::UInt8)
                return py::cast(static_cast<int>(*static_cast<const uint8_t*>(cpu.data())));
            if (cpu.dtype() == DType::Int8)
                return py::cast(static_cast<int>(*static_cast<const int8_t*>(cpu.data())));
            if (cpu.dtype() == DType::Bool)
                return py::cast(static_cast<bool>(*static_cast<const uint8_t*>(cpu.data())));
            if (cpu.dtype() == DType::Float16)
                return py::cast(f16_bits_to_f32(*static_cast<const uint16_t*>(cpu.data())));
            if (cpu.dtype() == DType::BFloat16)
                return py::cast(bf16_bits_to_f32(*static_cast<const uint16_t*>(cpu.data())));
            throw std::runtime_error("item(): unsupported dtype");
        })
        // get_item: multi-dimensional index → scalar float
        .def("get_item", [](const Tensor& t, std::vector<int64_t> indices) -> float {
            if (t.dtype() != DType::Float32)
                throw std::runtime_error("get_item: only float32 supported");
            return static_cast<const float*>(t.data())[multi_index_offset(t, indices)];
        }, py::arg("indices"))
        // Mutation helpers.
        .def("fill_", [](Tensor& t, float value) -> Tensor& {
            fill_(t, value);
            return t;
        }, py::arg("value"))
        // In-place: self += alpha * other.  Does not touch autograd metadata.
        .def("add_", [](Tensor& self, const Tensor& other, float alpha) -> Tensor& {
            add_(self, other, alpha);
            return self;
        }, py::arg("other"), py::arg("alpha") = 1.0f,
           py::return_value_policy::reference_internal)
        // In-place: self *= alpha.  Does not touch autograd metadata.
        .def("mul_", [](Tensor& self, float alpha) -> Tensor& {
            mul_(self, alpha);
            return self;
        }, py::arg("alpha"), py::return_value_policy::reference_internal)
        .def("_copy_flat_range_from", [](Tensor& self, int64_t offset, const Tensor& source) -> Tensor& {
            copy_flat_range(self, offset, source);
            return self;
        }, py::arg("offset"), py::arg("source"), py::return_value_policy::reference_internal)
        .def("_copy_flat_range_to", [](const Tensor& self, int64_t offset, Tensor& destination) {
            copy_flat_range_to(self, offset, destination);
        }, py::arg("offset"), py::arg("destination"))
        // set_item: multi-dimensional index → write scalar float in-place
        .def("set_item", [](Tensor& t, std::vector<int64_t> indices, float value) {
            if (t.dtype() != DType::Float32)
                throw std::runtime_error("set_item: only float32 supported");
            static_cast<float*>(t.data())[multi_index_offset(t, indices)] = value;
        }, py::arg("indices"), py::arg("value"))
        // Shape and view ops.
        .def("reshape", [](const Tensor& t, std::vector<int64_t> new_shape) {
            return reshape(t, new_shape);
        }, py::arg("shape"))
        .def("flatten", [](const Tensor& t, int64_t start_dim, int64_t end_dim) {
            const int64_t ndim = t.ndim();
            if (ndim == 0)
                throw std::runtime_error("flatten: scalar tensors cannot be flattened");
            if (start_dim < 0) start_dim += ndim;
            if (end_dim < 0) end_dim += ndim;
            if (start_dim < 0 || start_dim >= ndim || end_dim < 0 || end_dim >= ndim)
                throw std::out_of_range("flatten: dimension out of range");
            if (start_dim > end_dim)
                throw std::runtime_error("flatten: start_dim must be <= end_dim");

            std::vector<int64_t> new_shape;
            const auto& sh = t.shape();
            for (int64_t i = 0; i < start_dim; ++i)
                new_shape.push_back(sh[static_cast<size_t>(i)]);
            int64_t flat = 1;
            for (int64_t i = start_dim; i <= end_dim; ++i)
                flat *= sh[static_cast<size_t>(i)];
            new_shape.push_back(flat);
            for (int64_t i = end_dim + 1; i < ndim; ++i)
                new_shape.push_back(sh[static_cast<size_t>(i)]);
            return reshape(t, new_shape);
        }, py::arg("start_dim") = 0, py::arg("end_dim") = -1)
        .def("transpose", [](const Tensor& t, int64_t dim0, int64_t dim1) {
            return transpose(t, dim0, dim1);
        }, py::arg("dim0"), py::arg("dim1"))
        .def("contiguous", [](const Tensor& t) {
            return contiguous(t);
        })
        // Python operators.
        // __getitem__: int → lower-dim view; tuple/list → chained views.
        .def("__getitem__", [](const Tensor& t, py::object key) -> Tensor {
            if (py::isinstance<py::int_>(key))
                return t[py::cast<int64_t>(key)];
            auto seq = py::cast<std::vector<int64_t>>(key);
            if (seq.empty())
                throw std::invalid_argument("__getitem__: index sequence is empty");
            Tensor cur = t;
            for (size_t i = 0; i < seq.size(); ++i) {
                if (cur.ndim() == 0)
                    throw std::out_of_range(
                        "too many indices: index " + std::to_string(i) +
                        " applied to a 0-dimensional tensor");
                cur = cur[seq[i]];
            }
            return cur;
        })
        // __setitem__: full index writes one element; partial index fills the sub-view.
        .def("__setitem__", [](Tensor& t, py::object key, float value) {
            if (t.dtype() != DType::Float32)
                throw std::runtime_error("__setitem__: only float32 supported");
            auto indices = parse_key(key);
            const int ndim = static_cast<int>(t.shape().size());
            if (static_cast<int>(indices.size()) > ndim)
                throw std::out_of_range(
                    "too many indices: tensor has " + std::to_string(ndim) +
                    " dimension(s) but " + std::to_string(indices.size()) +
                    " were provided");
            if (static_cast<int>(indices.size()) == ndim) {
                static_cast<float*>(t.data())[multi_index_offset(t, indices)] = value;
            } else {
                // Partial index: navigate to the sub-view and fill_ it.
                Tensor sub = t;
                for (int64_t i : indices) sub = sub[i];
                fill_(sub, value);
            }
        })
        // Device metadata.
        .def_property_readonly("device", &Tensor::device)
        // Device transfer.
        .def("to", [](const Tensor& t, const Device& dev) { return t.to(dev); },
             py::arg("device"))
        .def("to", [](const Tensor& t, const std::string& s) {
             return t.to(device_from_string(s));
        }, py::arg("device"))
        .def("cast", [](const Tensor& t, const std::string& dtype_s) {
            return cast(t, dtype_from_string(dtype_s));
        }, py::arg("dtype"))
        // Reductions.
        .def("sum",  [](const Tensor& t, py::object dim, bool keepdim) {
            std::optional<int64_t> d = std::nullopt;
            if (!dim.is_none()) d = dim.cast<int64_t>();
            return sum(t, d, keepdim);
        }, py::arg("dim") = py::none(), py::arg("keepdim") = false)
        .def("mean", [](const Tensor& t, py::object dim, bool keepdim) {
            std::optional<int64_t> d = std::nullopt;
            if (!dim.is_none()) d = dim.cast<int64_t>();
            return mean(t, d, keepdim);
        }, py::arg("dim") = py::none(), py::arg("keepdim") = false)
        .def("max", [](const Tensor& t, py::object dim, bool keepdim) {
            std::optional<int64_t> d = std::nullopt;
            if (!dim.is_none()) d = dim.cast<int64_t>();
            return reduce_max(t, d, keepdim);
        }, py::arg("dim") = py::none(), py::arg("keepdim") = false)
        .def("argmax", [](const Tensor& t, py::object dim, bool keepdim) {
            std::optional<int64_t> d = std::nullopt;
            if (!dim.is_none()) d = dim.cast<int64_t>();
            return argmax(t, d, keepdim);
        }, py::arg("dim") = py::none(), py::arg("keepdim") = false)
        // Unary ops.
        .def("neg",  [](const Tensor& t) { return neg(t); })
        .def("relu", [](const Tensor& t) { return relu(t); })
        .def("sigmoid", [](const Tensor& t) { return sigmoid(t); })
        .def("tanh", [](const Tensor& t) { return tanh_t(t); })
        .def("leaky_relu", [](const Tensor& t, float negative_slope) {
            return leaky_relu(t, negative_slope);
        }, py::arg("negative_slope") = 0.01f)
        .def("gelu", [](const Tensor& t) { return gelu(t); })
        .def("exp", [](const Tensor& t) { return exp_t(t); })
        .def("log_softmax", [](const Tensor& t, int64_t dim) {
            return log_softmax(t, dim);
        }, py::arg("dim") = (int64_t)-1)
        // Python operators.
        .def("matmul",    [](const Tensor& a, const Tensor& b) { return matmul(a, b); },
             py::arg("other"))
        .def("__neg__",   [](const Tensor& t) { return neg(t); })
        .def("__add__",   [](const Tensor& a, const Tensor& b) { return add(a, b); })
        .def("__mul__",   [](const Tensor& a, const Tensor& b) { return mul(a, b); })
        .def("__matmul__",[](const Tensor& a, const Tensor& b) { return matmul(a, b); })
        .def("__repr__", [](const Tensor& t) {
            std::ostringstream oss;
            oss << "Tensor(shape=(";
            const auto& sh = t.shape();
            for (size_t i = 0; i < sh.size(); ++i) {
                if (i) oss << ", ";
                oss << sh[i];
            }
            if (sh.size() == 1) oss << ",";
            oss << "), dtype=" << dtype_str(t.dtype()) << ")";
            return oss.str();
        });
}
