#pragma once
#include <daedalus/autograd/node.h>
#include <daedalus/ops/cpu/binary_ops.h>
#include <daedalus/ops/cpu/fill_ops.h>
#include <daedalus/ops/cpu/shape_ops.h>
#include <optional>
#include <vector>

class ReduceNode : public Node {
public:
    std::optional<int64_t> dim_;
    bool keepdim_;
    bool is_mean_;
    int64_t factor_;
    std::vector<int64_t> input_shape_;

    ReduceNode(const Tensor& input,
               std::optional<int64_t> dim,
               bool keepdim,
               bool is_mean,
               int64_t factor)
        : dim_(dim),
          keepdim_(keepdim),
          is_mean_(is_mean),
          factor_(factor),
          input_shape_(input.shape()) {
        inputs = {input};
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        const Tensor& input = inputs[0];
        Tensor grad = grad_output;

        if (dim_.has_value() && !keepdim_) {
            std::vector<int64_t> grad_shape = grad_output.shape();
            grad_shape.insert(grad_shape.begin() + *dim_, 1);
            grad = reshape(grad_output, grad_shape);
        }

        Tensor ones_t = ones(input_shape_, input.dtype(), Device{});
        if (input.device().is_cuda()) {
            ones_t = ones_t.to(input.device());
        }

        Tensor expanded = mul(ones_t, grad);
        if (is_mean_) {
            // mul_ does not support Float16; use broadcast mul with a scalar tensor.
            Tensor scale = full({}, 1.0f / static_cast<float>(factor_),
                                input.dtype(), Device{});
            if (input.device().is_cuda()) scale = scale.to(input.device());
            expanded = mul(expanded, scale);
        }
        return {expanded};
    }
};
