#include <daedalus/memory/cpu_allocator.h>
#include <daedalus/core/memory_pool.h>
#include <daedalus/device/device.h>

void* CPUAllocator::allocate(size_t num_bytes) {
    return memory_pool_allocate(num_bytes, device());
}

void CPUAllocator::free(void* ptr){
    memory_pool_deallocate(ptr, device());
}

Device CPUAllocator::device() const{
    return Device(DeviceType::CPU, 0);
}
