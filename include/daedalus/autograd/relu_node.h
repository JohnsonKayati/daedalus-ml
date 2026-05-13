#pragma once
#include <daedalus/autograd/node.h>
#include <daedalus/ops/cpu/binary_ops.h>
#include <daedalus/ops/cpu/fill_ops.h>
#include <daedalus/core/dtype.h>
#include <vector>
#include <cstdint>

#ifdef WITH_CUDA
#include <daedalus/ops/cuda/unary_kernels.h>
#endif

class ReluNode : public Node {
public:
    explicit ReluNode(const Tensor& input) {
        inputs = {input};
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        const Tensor& input = inputs[0];

#ifdef WITH_CUDA
        if (input.device().is_cuda()) {
            return {cuda_relu_backward(input, grad_output)};
        }
#endif

        const int64_t n = input.numel();
        const DType dt  = input.dtype();
        Tensor mask     = empty(input.shape(), dt, input.device());

        auto fill_mask = [&](auto zero, auto one) {
            using T = decltype(zero);
            const T* src = static_cast<const T*>(input.data());
            T*       dst = static_cast<T*>(mask.data());
            if (input.is_contiguous()) {
                for (int64_t i = 0; i < n; ++i)
                    dst[i] = src[i] > zero ? one : zero;
            } else {
                const auto& sh  = input.shape();
                const auto& st  = input.strides();
                const int ndim  = static_cast<int>(sh.size());
                std::vector<int64_t> idx(ndim, 0);
                for (int64_t elem = 0; elem < n; ++elem) {
                    int64_t off = 0;
                    for (int d = 0; d < ndim; ++d) off += idx[d] * st[d];
                    dst[elem] = src[off] > zero ? one : zero;
                    for (int d = ndim - 1; d >= 0; --d) {
                        if (++idx[d] < sh[d]) break;
                        idx[d] = 0;
                    }
                }
            }
        };

        if (dt == DType::Float64)
            fill_mask(0.0, 1.0);
        else
            fill_mask(0.0f, 1.0f);

        return {mul(grad_output, mask)};
    }
};
