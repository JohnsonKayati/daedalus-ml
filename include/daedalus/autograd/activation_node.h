#pragma once
#include <daedalus/autograd/node.h>
#include <daedalus/ops/cpu/unary_ops.h>
#include <stdexcept>
#include <vector>

enum class ActivationKind {
    Sigmoid,
    Tanh,
    LeakyRelu,
    Gelu,
    Exp,
    Sqrt,
    Reciprocal,
};

class ActivationNode : public Node {
public:
    ActivationKind kind_;
    float alpha_;

    ActivationNode(const Tensor& input, ActivationKind kind, float alpha = 0.0f)
        : kind_(kind), alpha_(alpha) {
        inputs = {input};
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        const Tensor& input = inputs[0];
        switch (kind_) {
            case ActivationKind::Sigmoid:
                return {sigmoid_backward(input, grad_output)};
            case ActivationKind::Tanh:
                return {tanh_backward(input, grad_output)};
            case ActivationKind::LeakyRelu:
                return {leaky_relu_backward(input, grad_output, alpha_)};
            case ActivationKind::Gelu:
                return {gelu_backward(input, grad_output)};
            case ActivationKind::Exp:
                return {exp_backward(input, grad_output)};
            case ActivationKind::Sqrt:
                return {sqrt_backward(input, grad_output)};
            case ActivationKind::Reciprocal:
                return {reciprocal_backward(input, grad_output)};
        }
        throw std::runtime_error("activation backward: unsupported activation kind");
    }
};
