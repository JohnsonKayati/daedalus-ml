#include <pybind11/pybind11.h>
#include <daedalus/autograd/grad_mode.h>
#include <daedalus/core/memory_pool.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#ifdef WITH_CUDA
#include <cuda_runtime.h>
#endif

namespace py = pybind11;

static Device parse_memory_pool_device(const std::string& device) {
    if (device == "cpu") return Device(DeviceType::CPU, 0);
    if (device == "cuda") return Device(DeviceType::CUDA, 0);
    const std::string prefix = "cuda:";
    if (device.rfind(prefix, 0) == 0) {
        return Device(DeviceType::CUDA, std::stoi(device.substr(prefix.size())));
    }
    throw std::runtime_error("memory_pool: unsupported device string");
}

void bind_dtype(py::module_& m);
void bind_device(py::module_& m);
void bind_tensor(py::module_& m);
void bind_ops(py::module_& m);
void bind_nccl(py::module_& m);

PYBIND11_MODULE(_C, m) {
    m.doc() = "Daedalus C++ tensor engine";
    bind_dtype(m);
    bind_device(m);
    bind_tensor(m);
    bind_ops(m);
    bind_nccl(m);

    // Build-time CUDA flag so Python can verify the compiled-in state.
    m.def("cuda_enabled", []() -> bool {
#ifdef WITH_CUDA
        return true;
#else
        return false;
#endif
    });

    // No-op in CPU builds; blocks until all GPU work completes in CUDA builds.
    // Used by benchmarks to get accurate CUDA kernel timing.
    m.def("cuda_synchronize", []() {
#ifdef WITH_CUDA
        cudaDeviceSynchronize();
#endif
    });

    m.def("_memory_pool_set_enabled", &memory_pool_set_enabled);
    m.def("_memory_pool_enabled", &memory_pool_enabled);
    m.def("_memory_pool_set_max_cached_bytes", &memory_pool_set_max_cached_bytes);
    m.def("_memory_pool_max_cached_bytes", &memory_pool_max_cached_bytes);
    m.def("_memory_pool_scratch_allocate", [](size_t n_bytes, const std::string& device) {
        void* ptr = memory_pool_scratch_allocate(n_bytes, parse_memory_pool_device(device));
        return reinterpret_cast<uintptr_t>(ptr);
    }, py::arg("n_bytes"), py::arg("device") = "cpu");
    m.def("_memory_pool_reset_scratch", [](const std::string& device) {
        memory_pool_reset_scratch(parse_memory_pool_device(device));
    }, py::arg("device") = "cpu");
    m.def("_memory_pool_scratch_stats", [](const std::string& device) {
        ScratchPoolStats s = memory_pool_scratch_stats(parse_memory_pool_device(device));
        py::dict d;
        d["reserved_bytes"] = s.reserved_bytes;
        d["used_bytes"] = s.used_bytes;
        d["peak_used_bytes"] = s.peak_used_bytes;
        return d;
    }, py::arg("device") = "cpu");
    m.def("_memory_pool_reset_stats", &memory_pool_reset_stats);
    m.def("_memory_pool_clear_cache", &memory_pool_clear_cache);
    m.def("_memory_pool_stats", []() {
        MemoryPoolStats s = memory_pool_stats();
        py::dict d;
        d["total_allocations"] = s.total_allocations;
        d["raw_allocations"] = s.raw_allocations;
        d["reused_allocations"] = s.reused_allocations;
        d["current_bytes"] = s.current_bytes;
        d["peak_bytes"] = s.peak_bytes;
        d["cached_bytes"] = s.cached_bytes;
        return d;
    });

    m.def("is_grad_enabled", &is_grad_enabled);
    m.def("set_grad_enabled", [](bool enabled) {
        set_grad_enabled(enabled);
    }, py::arg("enabled"));
}
