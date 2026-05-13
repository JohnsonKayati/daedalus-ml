#pragma once
#include <daedalus/autograd/node.h>
#include <daedalus/autograd/grad_utils.h>
#include <daedalus/ops/cpu/binary_ops.h>

class MulNode : public Node {
public:
    MulNode(const Tensor& a, const Tensor& b) {
        inputs = {a, b};
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        return {
            unbroadcast(mul(grad_output, inputs[1]), inputs[0].shape()),
            unbroadcast(mul(grad_output, inputs[0]), inputs[1].shape())
        };
    }
};
