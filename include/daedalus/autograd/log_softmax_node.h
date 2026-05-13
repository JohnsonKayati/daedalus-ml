#pragma once

#include <daedalus/autograd/node.h>
#include <daedalus/ops/cpu/softmax_ops.h>
#include <vector>
#include <cstdint>

class LogSoftmaxNode : public Node {
public:
    int64_t dim_;

    LogSoftmaxNode(const Tensor& input, int64_t dim)
        : dim_(dim) {
        inputs = {input};
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        return {log_softmax_backward(inputs[0], grad_output, dim_)};
    }
};
