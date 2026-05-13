#include <daedalus/ops/cpu/embedding_ops.h>
#include <daedalus/core/tensor_impl.h>
#include <daedalus/core/dtype.h>
#include <daedalus/autograd/grad_mode.h>
#include <daedalus/autograd/embedding_node.h>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef WITH_CUDA
#include <daedalus/ops/cuda/embedding_kernels.h>
#endif

static bool is_index_dtype(DType dtype) {
    return dtype == DType::Int32 || dtype == DType::Int64;
}

static int64_t normalize_padding_idx(std::optional<int64_t> padding_idx,
                                     int64_t num_embeddings) {
    if (!padding_idx.has_value()) return -1;
    int64_t pad = *padding_idx;
    if (pad < 0) pad += num_embeddings;
    if (pad < 0 || pad >= num_embeddings)
        throw std::out_of_range("embedding: padding_idx out of range");
    return pad;
}

static int64_t read_index(const Tensor& indices, int64_t logical_index) {
    if (indices.dtype() == DType::Int64) {
        return static_cast<const int64_t*>(indices.data())[logical_index];
    }
    return static_cast<int64_t>(
        static_cast<const int32_t*>(indices.data())[logical_index]);
}

static void validate_embedding_inputs(const Tensor& indices,
                                      const Tensor& weight) {
    if (!is_index_dtype(indices.dtype()))
        throw std::runtime_error("embedding: indices must be int32 or int64");
    if (weight.dtype() != DType::Float32)
        throw std::runtime_error("embedding: weight must be float32");
    if (weight.ndim() != 2)
        throw std::runtime_error("embedding: weight must have shape [num_embeddings, embedding_dim]");
    if (indices.device() != weight.device())
        throw std::runtime_error("embedding: indices and weight must be on the same device");
}

Tensor embedding(const Tensor& indices,
                 const Tensor& weight,
                 std::optional<int64_t> padding_idx) {
    validate_embedding_inputs(indices, weight);
    const int64_t num_embeddings = weight.shape()[0];
    const int64_t embedding_dim = weight.shape()[1];
    const int64_t pad = normalize_padding_idx(padding_idx, num_embeddings);

#ifdef WITH_CUDA
    if (weight.device().is_cuda()) {
        Tensor out = cuda_embedding_forward(indices, weight, pad >= 0 ? std::optional<int64_t>(pad)
                                                                      : std::nullopt);
        if (is_grad_enabled() && weight.requires_grad()) {
            out.requires_grad_(true);
            out.set_is_leaf(false);
            out.set_grad_fn(std::make_shared<EmbeddingNode>(
                indices, weight, pad >= 0 ? std::optional<int64_t>(pad) : std::nullopt));
        }
        return out;
    }
#endif
    if (!indices.device().is_cpu())
        throw std::runtime_error("embedding: CUDA support not compiled");
    if (!indices.is_contiguous())
        throw std::runtime_error("embedding: CPU indices must be contiguous");

    std::vector<int64_t> out_shape = indices.shape();
    out_shape.push_back(embedding_dim);
    Tensor out(std::make_shared<TensorImpl>(out_shape, DType::Float32, weight.device()));
    const float* w = static_cast<const float*>(weight.data());
    float* y = static_cast<float*>(out.data());
    const int64_t index_count = indices.numel();

    for (int64_t i = 0; i < index_count; ++i) {
        const int64_t token = read_index(indices, i);
        if (token < 0 || token >= num_embeddings)
            throw std::out_of_range(
                "embedding: index " + std::to_string(token) + " out of range");
        const float* row = w + token * embedding_dim;
        float* dst = y + i * embedding_dim;
        std::memcpy(dst, row, static_cast<size_t>(embedding_dim) * sizeof(float));
    }

    if (is_grad_enabled() && weight.requires_grad()) {
        out.requires_grad_(true);
        out.set_is_leaf(false);
        out.set_grad_fn(std::make_shared<EmbeddingNode>(
            indices, weight, pad >= 0 ? std::optional<int64_t>(pad) : std::nullopt));
    }
    return out;
}

Tensor embedding_backward(const Tensor& indices,
                          const Tensor& grad_output,
                          const std::vector<int64_t>& weight_shape,
                          std::optional<int64_t> padding_idx) {
    if (weight_shape.size() != 2)
        throw std::runtime_error("embedding backward: weight_shape must be rank 2");
    const int64_t num_embeddings = weight_shape[0];
    const int64_t embedding_dim = weight_shape[1];
    const int64_t pad = normalize_padding_idx(padding_idx, num_embeddings);

#ifdef WITH_CUDA
    if (grad_output.device().is_cuda()) {
        return cuda_embedding_backward(indices, grad_output, weight_shape,
                                       pad >= 0 ? std::optional<int64_t>(pad)
                                                : std::nullopt);
    }
#endif
    if (!grad_output.device().is_cpu())
        throw std::runtime_error("embedding backward: CUDA support not compiled");
    if (!indices.is_contiguous())
        throw std::runtime_error("embedding backward: CPU indices must be contiguous");

    Tensor grad_weight(std::make_shared<TensorImpl>(
        weight_shape, DType::Float32, grad_output.device()));
    std::memset(grad_weight.data(), 0,
                static_cast<size_t>(grad_weight.numel()) * sizeof(float));

    const float* go = static_cast<const float*>(grad_output.data());
    float* gw = static_cast<float*>(grad_weight.data());
    const int64_t index_count = indices.numel();

    for (int64_t i = 0; i < index_count; ++i) {
        const int64_t token = read_index(indices, i);
        if (token == pad) continue;
        if (token < 0 || token >= num_embeddings)
            throw std::out_of_range(
                "embedding backward: index " + std::to_string(token) + " out of range");
        const float* src = go + i * embedding_dim;
        float* dst = gw + token * embedding_dim;
        for (int64_t j = 0; j < embedding_dim; ++j) {
            dst[j] += src[j];
        }
    }
    return grad_weight;
}
