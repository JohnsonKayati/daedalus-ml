#include <daedalus/core/tensor.h>
#include <daedalus/core/tensor_impl.h>
#include <daedalus/core/dtype.h>
#include <daedalus/ops/cpu/fill_ops.h>
#include <daedalus/ops/cpu/binary_ops.h>
#include <daedalus/autograd/node.h>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef WITH_CUDA
#include <cuda_runtime_api.h>
#include <daedalus/ops/cuda/unary_kernels.h>
#define DAEDALUS_CUDA_CHECK(call) \
    do { \
        cudaError_t _err = (call); \
        if (_err != cudaSuccess) \
            throw std::runtime_error( \
                std::string("CUDA error: ") + cudaGetErrorString(_err)); \
    } while (0)
#endif

Tensor::Tensor(std::shared_ptr<TensorImpl> impl) : impl_(std::move(impl)) {}

const std::vector<int64_t>& Tensor::shape()   const { return impl_->shape(); }
const std::vector<int64_t>& Tensor::strides() const { return impl_->strides(); }
int64_t Tensor::numel()         const { return impl_->numel(); }
int64_t Tensor::ndim()          const { return impl_->ndim(); }
DType   Tensor::dtype()         const { return impl_->dtype(); }
Device  Tensor::device()        const { return impl_->device(); }
void*   Tensor::data()          const { return impl_->data(); }
bool    Tensor::is_contiguous() const { return impl_->is_contiguous(); }

Tensor Tensor::operator[](int64_t i) const {
    if (impl_->ndim() == 0)
        throw std::runtime_error("operator[]: cannot index a 0-d tensor");
    const auto& sh = impl_->shape();
    const auto& st = impl_->strides();
    if (i < 0) i += sh[0];
    if (i < 0 || i >= sh[0])
        throw std::out_of_range("operator[]: index out of range");

    int64_t new_offset = impl_->storage_offset() + i * st[0];
    std::vector<int64_t> new_shape (sh.begin() + 1, sh.end());
    std::vector<int64_t> new_strides(st.begin() + 1, st.end());
    return Tensor(std::make_shared<TensorImpl>(
        impl_->storage(), std::move(new_shape), std::move(new_strides), new_offset));
}

Tensor Tensor::slice(int64_t dim, int64_t start, int64_t end) const {
    const int64_t nd = impl_->ndim();
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd)
        throw std::out_of_range("slice: dim out of range");

    const auto& sh = impl_->shape();
    const auto& st = impl_->strides();
    if (start < 0) start += sh[dim];
    if (end   < 0) end   += sh[dim];
    if (start < 0 || end > sh[dim] || start > end)
        throw std::out_of_range("slice: invalid start/end");

    int64_t new_offset = impl_->storage_offset() + start * st[dim];
    std::vector<int64_t> new_shape  = sh;
    std::vector<int64_t> new_strides = st;
    new_shape[dim] = end - start;
    return Tensor(std::make_shared<TensorImpl>(
        impl_->storage(), std::move(new_shape), std::move(new_strides), new_offset));
}

// Linear (contiguous) copy of this tensor on the same device.
static Tensor make_contiguous_copy(const Tensor& src) {
    const int64_t n = src.numel();
    Tensor out(std::make_shared<TensorImpl>(src.shape(), src.dtype(), src.device()));
    if (src.is_contiguous()) {
        std::memcpy(out.data(), src.data(),
                    static_cast<size_t>(n) * dtype_size(src.dtype()));
    } else {
        const size_t esz = dtype_size(src.dtype());
        char*        dst = static_cast<char*>(out.data());
        const char*  ptr = static_cast<const char*>(src.data());
        const auto& sh = src.shape();
        const auto& st = src.strides();
        const int   nd = static_cast<int>(sh.size());
        std::vector<int64_t> idx(nd, 0);
        for (int64_t elem = 0; elem < n; ++elem) {
            int64_t off = 0;
            for (int d = 0; d < nd; ++d) off += idx[d] * st[d];
            std::memcpy(dst + elem * static_cast<int64_t>(esz),
                        ptr  + off  * static_cast<int64_t>(esz), esz);
            for (int d = nd - 1; d >= 0; --d) {
                if (++idx[d] < sh[d]) break;
                idx[d] = 0;
            }
        }
    }
    return out;
}

Tensor Tensor::to(Device target) const {
    // Same-device moves return a contiguous physical copy.
    if (device() == target) {
#ifdef WITH_CUDA
        if (device().is_cuda()) return cuda_make_contiguous(*this);
#endif
        return make_contiguous_copy(*this);
    }

    // Cross-device transfer requires CUDA support.
#ifdef WITH_CUDA
    // Linearize non-contiguous source on its current device before crossing.
    Tensor src_c = !is_contiguous() && device().is_cuda()
                       ? cuda_make_contiguous(*this)
                       : (is_contiguous() ? *this : make_contiguous_copy(*this));
    const size_t nbytes =
        static_cast<size_t>(src_c.numel()) * dtype_size(src_c.dtype());
    Tensor out(std::make_shared<TensorImpl>(src_c.shape(), src_c.dtype(), target));

    if (src_c.device().is_cpu() && target.is_cuda()) {
        DAEDALUS_CUDA_CHECK(cudaMemcpy(
            out.data(), src_c.data(), nbytes, cudaMemcpyHostToDevice));
    } else if (src_c.device().is_cuda() && target.is_cpu()) {
        DAEDALUS_CUDA_CHECK(cudaMemcpy(
            out.data(), src_c.data(), nbytes, cudaMemcpyDeviceToHost));
    } else {
        DAEDALUS_CUDA_CHECK(cudaMemcpy(
            out.data(), src_c.data(), nbytes, cudaMemcpyDeviceToDevice));
    }
    return out;
#else
    throw std::runtime_error(
        "to: CUDA is not available in this build (recompile with -DWITH_CUDA=ON)");
#endif
}

const std::shared_ptr<TensorImpl>& Tensor::impl() const { return impl_; }

bool    Tensor::requires_grad() const { return impl_->requires_grad(); }
Tensor& Tensor::requires_grad_(bool value) {
    impl_->set_requires_grad(value);
    return *this;
}
bool Tensor::is_leaf()  const { return impl_->is_leaf(); }
void Tensor::set_is_leaf(bool value) { impl_->set_is_leaf(value); }
bool Tensor::has_grad() const { return impl_->has_grad(); }

Tensor Tensor::grad() const {
    if (!impl_->has_grad())
        throw std::runtime_error("grad(): tensor has no gradient");
    return Tensor(impl_->grad_impl());
}

void Tensor::set_grad(const Tensor& grad) {
    impl_->set_grad_impl(grad.impl());
}

void Tensor::zero_grad() { impl_->zero_grad(); }

void Tensor::add_post_accumulate_grad_hook(std::function<void()> hook) {
    impl_->add_post_accumulate_grad_hook(std::move(hook));
}

bool                  Tensor::has_grad_fn() const { return impl_->has_grad_fn(); }
std::shared_ptr<Node> Tensor::grad_fn()     const { return impl_->grad_fn(); }
void                  Tensor::set_grad_fn(std::shared_ptr<Node> fn) { impl_->set_grad_fn(std::move(fn)); }
void                  Tensor::clear_grad_fn() { impl_->clear_grad_fn(); }

static void build_topo(const Tensor& t,
                        std::vector<Tensor>& topo,
                        std::unordered_set<TensorImpl*>& visited) {
    if (!visited.insert(t.impl().get()).second) return;
    if (t.has_grad_fn()) {
        for (const Tensor& inp : t.grad_fn()->inputs)
            build_topo(inp, topo, visited);
    }
    topo.push_back(t);
}

void Tensor::backward(bool retain_graph) {
    if (!requires_grad())
        throw std::runtime_error("backward(): tensor does not require grad");
    if (!is_leaf() && !has_grad_fn())
        throw std::runtime_error(
            "Cannot call backward twice on a freed graph. Use retain_graph=True.");

    // Collect nodes in post-order DFS; reverse gives output-first topo order.
    std::vector<Tensor> topo;
    std::unordered_set<TensorImpl*> visited;
    build_topo(*this, topo, visited);

    std::unordered_map<TensorImpl*, Tensor> grad_map;
    Tensor seed = ones(shape(), dtype());
    if (device().is_cuda())
        seed = seed.to(device());
    grad_map.emplace(impl().get(), seed);

    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        const Tensor& t = *it;
        if (!t.has_grad_fn()) continue;

        auto git = grad_map.find(t.impl().get());
        if (git == grad_map.end()) continue;

        auto grads  = t.grad_fn()->backward(git->second);
        const auto& inputs = t.grad_fn()->inputs;

        for (size_t i = 0; i < inputs.size() && i < grads.size(); ++i) {
            if (!inputs[i].requires_grad()) continue;
            TensorImpl* inp_key = inputs[i].impl().get();
            auto [ins_it, inserted] = grad_map.emplace(inp_key, grads[i]);
            if (!inserted)
                ins_it->second = add(ins_it->second, grads[i]);
        }
    }

    // Write accumulated gradients to leaf tensors, accumulating across calls.
    for (Tensor& t : topo) {
        if (!t.is_leaf() || !t.requires_grad()) continue;
        auto it = grad_map.find(t.impl().get());
        if (it == grad_map.end()) continue;
        t.set_grad(t.has_grad() ? add(t.grad(), it->second) : it->second);
        t.impl()->run_post_accumulate_grad_hooks();
    }

    // Free the graph unless the caller wants to reuse it.
    if (!retain_graph) {
        for (Tensor& t : topo) {
            if (!t.is_leaf())
                t.clear_grad_fn();
        }
    }
}
