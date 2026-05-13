#pragma once
#include <daedalus/device/device.h>

class Allocator{
    public:
        virtual ~ Allocator() = default;

        virtual void* allocate(size_t n_bytes) = 0;
        virtual void free(void* ptr) = 0;
        virtual Device device() const = 0;

};

Allocator* get_allocator(const Device& device);