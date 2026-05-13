#include <daedalus/autograd/grad_utils.h>
#include <daedalus/ops/cpu/fill_ops.h>
#include <daedalus/ops/cpu/shape_ops.h>
#include <daedalus/core/dtype.h>

#ifdef WITH_CUDA
#include <daedalus/ops/cuda/binary_kernels.h>
#endif

Tensor unbroadcast(const Tensor& grad, const std::vector<int64_t>& target_shape) {
    if (grad.shape() == target_shape) return grad;

#ifdef WITH_CUDA
    if (grad.device().is_cuda()) {
        return cuda_unbroadcast(grad, target_shape);
    }
#endif

    const int grad_ndim = static_cast<int>(grad.shape().size());
    const int tgt_ndim  = static_cast<int>(target_shape.size());

    // Left-pad target_shape with 1s to match grad rank.
    std::vector<int64_t> padded(grad_ndim, 1);
    for (int i = 0; i < tgt_ndim; ++i)
        padded[grad_ndim - tgt_ndim + i] = target_shape[i];

    Tensor result = zeros(padded, DType::Float32, grad.device());
    float*       dst = static_cast<float*>(result.data());
    const float* src = static_cast<const float*>(grad.data());

    const int64_t n  = grad.numel();
    const auto&   gs = grad.shape();
    const auto&   gt = grad.strides();

    for (int64_t flat = 0; flat < n; ++flat) {
        // Decompose flat contiguous index into per-dim indices.
        int64_t tmp = flat;
        std::vector<int64_t> idx(grad_ndim);
        for (int d = grad_ndim - 1; d >= 0; --d) {
            idx[d] = tmp % gs[d];
            tmp   /= gs[d];
        }

        // Source offset respects non-contiguous strides.
        int64_t src_off = 0;
        for (int d = 0; d < grad_ndim; ++d)
            src_off += idx[d] * gt[d];

        // Collapse any broadcast dimension to index 0 in the result.
        int64_t res_flat = 0;
        for (int d = 0; d < grad_ndim; ++d) {
            int64_t ri = (padded[d] == 1) ? 0 : idx[d];
            res_flat   = res_flat * padded[d] + ri;
        }

        dst[res_flat] += src[src_off];
    }

    // Remove the leading 1s we inserted if target had fewer dims than grad.
    if (padded != target_shape)
        result = reshape(result, target_shape);

    return result;
}
