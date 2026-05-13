#include <daedalus/memory/cuda_allocator.h>
#include <daedalus/core/memory_pool.h>
#include <stdexcept>

void* CUDAAllocator::allocate(size_t num_bytes) {
    return memory_pool_allocate(num_bytes, device());
}

void CUDAAllocator::free(void* ptr) {
    memory_pool_deallocate(ptr, device());
}

Device CUDAAllocator::device() const {
    return Device(DeviceType::CUDA, 0);
}
