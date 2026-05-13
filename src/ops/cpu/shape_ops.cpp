#include <daedalus/ops/cpu/shape_ops.h>
#include <daedalus/autograd/grad_mode.h>
#include <daedalus/autograd/reshape_node.h>
#include <daedalus/autograd/transpose_node.h>
#include <daedalus/autograd/contiguous_node.h>
#include <daedalus/core/tensor_impl.h>
#include <daedalus/core/shape.h>
#include <daedalus/core/strides.h>
#include <stdexcept>
#include <algorithm>
#include <string>

static std::string shape_str(const std::vector<int64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); ++i) { if (i) r += ", "; r += std::to_string(s[i]); }
    return r + "]";
}

Tensor reshape(const Tensor& input, const std::vector<int64_t>& new_shape) {
    validate_shape(new_shape);
    if (numel(new_shape) != input.numel())
        throw std::invalid_argument(
            "reshape: cannot reshape tensor of shape " + shape_str(input.shape()) +
            " (" + std::to_string(input.numel()) + " elements) into shape " +
            shape_str(new_shape) + " (" + std::to_string(numel(new_shape)) + " elements)");
    if (!input.is_contiguous())
        throw std::runtime_error("reshape: only contiguous tensors supported");

    Tensor out(std::make_shared<TensorImpl>(
        input.impl()->storage(),
        new_shape,
        compute_contiguous_strides(new_shape),
        input.impl()->storage_offset()
    ));

    if (is_grad_enabled() && input.requires_grad()) {
        out.requires_grad_(true);
        out.set_is_leaf(false);
        out.set_grad_fn(std::make_shared<ReshapeNode>(input));
    }

    return out;
}

Tensor contiguous(const Tensor& input) {
    if (input.is_contiguous()) {
        // Already contiguous: return tensor as-is, preserving its existing grad_fn.
        return input;
    }

    // Materialize a physical contiguous copy via Tensor::to(), which reuses
    // make_contiguous_copy (CPU) or cuda_make_contiguous (CUDA) internally.
    // The returned copy has no autograd metadata yet.
    Tensor out = input.to(input.device());

    if (is_grad_enabled() && input.requires_grad()) {
        out.requires_grad_(true);
        out.set_is_leaf(false);
        out.set_grad_fn(std::make_shared<ContiguousNode>(input));
    }
    return out;
}

Tensor transpose(const Tensor& input, int64_t dim0, int64_t dim1) {
    const int64_t ndim = input.ndim();
    if (dim0 < 0) dim0 += ndim;
    if (dim1 < 0) dim1 += ndim;
    if (dim0 < 0 || dim0 >= ndim || dim1 < 0 || dim1 >= ndim)
        throw std::out_of_range("transpose: dimension index out of range");

    auto new_shape   = input.shape();
    auto new_strides = input.strides();
    std::swap(new_shape[dim0],   new_shape[dim1]);
    std::swap(new_strides[dim0], new_strides[dim1]);

    Tensor out(std::make_shared<TensorImpl>(
        input.impl()->storage(),
        std::move(new_shape),
        std::move(new_strides),
        input.impl()->storage_offset()
    ));

    if (is_grad_enabled() && input.requires_grad()) {
        out.requires_grad_(true);
        out.set_is_leaf(false);
        out.set_grad_fn(std::make_shared<TransposeNode>(input, dim0, dim1));
    }

    return out;
}
