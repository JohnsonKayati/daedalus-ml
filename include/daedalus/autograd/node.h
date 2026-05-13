#pragma once
#include <vector>
#include <daedalus/core/tensor.h>

class Node {
public:
    std::vector<Tensor> inputs;

    virtual std::vector<Tensor> backward(const Tensor& grad_output) = 0;

    virtual ~Node() = default;
};
