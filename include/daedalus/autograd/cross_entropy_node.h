#pragma once
#include <daedalus/autograd/node.h>
#include <daedalus/ops/cpu/fill_ops.h>
#include <daedalus/ops/cpu/softmax_ops.h>
#include <stdexcept>
#include <vector>
#include <cstdint>

#ifdef WITH_CUDA
#include <daedalus/ops/cuda/cross_entropy_kernels.h>
#endif

class CrossEntropyNode : public Node {
public:
    std::vector<int64_t> targets_;

    CrossEntropyNode(const Tensor& logits, std::vector<int64_t> targets)
        : targets_(std::move(targets)) {
        inputs = {logits};
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        const Tensor& logits = inputs[0];

#ifdef WITH_CUDA
        if (logits.device().is_cuda())
            return {cuda_cross_entropy_backward(logits, targets_, grad_output)};
#endif

        if (!logits.device().is_cpu())
            throw std::runtime_error(
                "CrossEntropyNode: backward only supported on CPU and CUDA");

        const float g = static_cast<const float*>(grad_output.data())[0];

        const int64_t B   = logits.shape()[0];
        const int64_t C   = logits.shape()[1];
        const float inv_B = 1.0f / static_cast<float>(B);

        // Numerically-stable softmax probabilities in a fresh contiguous tensor.
        Tensor probs = softmax(logits);
        float* p = static_cast<float*>(probs.data());

        // grad[i,j] = g * (softmax[i,j] - one_hot[i,j]) / B
        for (int64_t i = 0; i < B; ++i) {
            for (int64_t j = 0; j < C; ++j) {
                const float oh = (j == targets_[i]) ? 1.0f : 0.0f;
                p[i * C + j] = g * (p[i * C + j] - oh) * inv_B;
            }
        }

        return {probs};
    }
};
