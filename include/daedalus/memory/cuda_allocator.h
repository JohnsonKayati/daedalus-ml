#pragma once
#include <cstddef>
#include <daedalus/device/device.h>
#include <daedalus/memory/allocator.h>

class CUDAAllocator : public Allocator{
    public:
        void* allocate(size_t num_bytes) override;
        void free(void* ptr) override;
        Device device() const override;
};
