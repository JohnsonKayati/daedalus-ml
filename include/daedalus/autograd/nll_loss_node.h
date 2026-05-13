#pragma once

#include <daedalus/autograd/node.h>
#include <daedalus/ops/cpu/nll_loss_ops.h>
#include <string>
#include <vector>

class NllLossNode : public Node {
public:
    std::string reduction_;

    NllLossNode(const Tensor& log_probs,
                const Tensor& targets,
                std::string reduction)
        : reduction_(std::move(reduction)) {
        inputs = {log_probs, targets};
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        return {nll_loss_backward(inputs[0], inputs[1], grad_output, reduction_)};
    }
};
