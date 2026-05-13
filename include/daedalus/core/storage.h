#pragma once
#include <cstddef>
#include <daedalus/device/device.h>
#include <daedalus/core/dtype.h>
#include <daedalus/memory/allocator.h>

class Storage{
    public:
        Storage(size_t n_bytes, DType dtype, Device device);
        ~Storage();
        Storage(const Storage&) = delete;
        Storage& operator=(const Storage&) = delete;

        void* data() const;
        size_t nbytes() const;
        DType datatype() const;
        Device device() const;

    private:
        void* ptr;
        size_t n_bytes;
        DType dtype;
        Device d;
        Allocator* alloc;
};