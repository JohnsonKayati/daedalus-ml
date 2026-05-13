#pragma once

#include <optional>
#include <vector>

#include <daedalus/autograd/node.h>
#include <daedalus/ops/cpu/embedding_ops.h>

class EmbeddingNode : public Node {
public:
    Tensor indices_;
    std::vector<int64_t> weight_shape_;
    std::optional<int64_t> padding_idx_;

    EmbeddingNode(const Tensor& indices,
                  const Tensor& weight,
                  std::optional<int64_t> padding_idx)
        : indices_(indices)
        , weight_shape_(weight.shape())
        , padding_idx_(padding_idx) {
        inputs = {weight};
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        return {embedding_backward(indices_, grad_output, weight_shape_, padding_idx_)};
    }
};
