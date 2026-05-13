#include <daedalus/memory/allocator.h>
#include <daedalus/memory/cpu_allocator.h>
#include <daedalus/memory/cuda_allocator.h>
#include <stdexcept>

Allocator* get_allocator(const Device& device) {
    static CPUAllocator  cpu_allocator;
    static CUDAAllocator cuda_allocator;
    if (device.is_cpu())  return &cpu_allocator;
    if (device.is_cuda()) return &cuda_allocator;
    throw std::runtime_error("get_allocator: unsupported device type");
}