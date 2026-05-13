import pytest
import daedalus as dalus
import daedalus.functional as F

torch = pytest.importorskip("torch")


def _cuda_available():
    try:
        dalus.zeros([1]).to("cuda")
        return True
    except RuntimeError:
        return False


requires_cuda = pytest.mark.skipif(not _cuda_available(), reason="CUDA not available")


def _make(values, shape, device="cpu", requires_grad=False):
    x = dalus.zeros(shape)
    cols = shape[-1] if shape else 1
    if len(shape) == 1:
        for i, v in enumerate(values):
            x[i] = float(v)
    elif len(shape) == 2:
        for i, v in enumerate(values):
            x[[i // cols, i % cols]] = float(v)
    elif len(shape) == 3:
        d1, d2 = shape[1], shape[2]
        for i, v in enumerate(values):
            n = i // (d1 * d2)
            rem = i % (d1 * d2)
            x[[n, rem // d2, rem % d2]] = float(v)
    else:
        raise ValueError("unsupported shape")
    if device == "cuda":
        x = x.to("cuda")
    x.requires_grad_(requires_grad)
    return x


# Full reduction.

def test_max_full_reduction_value_matches_torch():
    vals = [1.0, 5.0, 3.0, 2.0, 7.0, 4.0]
    x  = _make(vals, [2, 3], requires_grad=False)
    tx = torch.tensor(vals, dtype=torch.float32).reshape(2, 3)
    assert x.max().item() == pytest.approx(tx.max().item())


def test_max_full_reduction_backward():
    vals = [1.0, 5.0, 3.0, 2.0, 7.0, 4.0]
    x  = _make(vals, [2, 3], requires_grad=True)
    tx = torch.tensor(vals, dtype=torch.float32).reshape(2, 3).requires_grad_(True)

    x.max().backward()
    tx.max().backward()

    assert x.grad.tolist() == pytest.approx(tx.grad.flatten().tolist())


def test_argmax_full_reduction_index():
    vals = [1.0, 5.0, 3.0, 2.0, 7.0, 4.0]
    x  = _make(vals, [2, 3])
    tx = torch.tensor(vals, dtype=torch.float32).reshape(2, 3)
    assert x.argmax().item() == tx.argmax().item()


def test_argmax_full_reduction_dtype_is_int64():
    x = _make([1.0, 3.0, 2.0], [3])
    result = x.argmax()
    assert result.dtype == "int64"


def test_argmax_no_grad_fn():
    x = _make([1.0, 3.0, 2.0], [3], requires_grad=True)
    result = x.argmax()
    assert not result._has_grad_fn
    assert not result.requires_grad


# Dim reduction.

@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("keepdim", [False, True])
def test_max_dim_reduction_value_shape_matches_torch(dim, keepdim):
    vals = [float(i + 1) for i in range(24)]
    x  = _make(vals, [2, 3, 4])
    tx = torch.tensor(vals, dtype=torch.float32).reshape(2, 3, 4)

    y  = x.max(dim=dim, keepdim=keepdim)
    ty = tx.max(dim=dim, keepdim=keepdim).values

    assert list(y.shape) == list(ty.shape)
    assert y.tolist() == pytest.approx(ty.detach().flatten().tolist())


@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("keepdim", [False, True])
def test_argmax_dim_reduction_index_shape_matches_torch(dim, keepdim):
    vals = [float(i + 1) for i in range(24)]
    x  = _make(vals, [2, 3, 4])
    tx = torch.tensor(vals, dtype=torch.float32).reshape(2, 3, 4)

    idx  = x.argmax(dim=dim, keepdim=keepdim)
    tidx = tx.argmax(dim=dim, keepdim=keepdim)

    assert list(idx.shape) == list(tidx.shape)
    assert idx.tolist() == tidx.detach().flatten().tolist()


@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("keepdim", [False, True])
def test_max_dim_backward_matches_torch(dim, keepdim):
    vals = [float(i + 1) for i in range(24)]
    x  = _make(vals, [2, 3, 4], requires_grad=True)
    tx = torch.tensor(vals, dtype=torch.float32).reshape(2, 3, 4).requires_grad_(True)

    y  = x.max(dim=dim, keepdim=keepdim)
    y.backward()

    ty = tx.max(dim=dim, keepdim=keepdim).values
    ty.sum().backward()

    assert x.grad.tolist() == pytest.approx(tx.grad.flatten().tolist())


# Non-contiguous input.

def test_max_noncontiguous_matches_torch():
    vals = [float(i + 1) for i in range(6)]
    base = _make(vals, [2, 3])
    view = base.transpose(0, 1)
    y = view.max(dim=1)

    tx = torch.tensor(vals, dtype=torch.float32).reshape(2, 3).t()
    ty = tx.max(dim=1).values

    assert y.tolist() == pytest.approx(ty.detach().flatten().tolist())


def test_argmax_noncontiguous_matches_torch():
    vals = [float(i + 1) for i in range(6)]
    base = _make(vals, [2, 3])
    view = base.transpose(0, 1)
    idx  = view.argmax(dim=1)

    tx   = torch.tensor(vals, dtype=torch.float32).reshape(2, 3).t()
    tidx = tx.argmax(dim=1)

    assert idx.tolist() == tidx.detach().flatten().tolist()


# Functional API.

def test_functional_max_argmax():
    vals = [1.0, 5.0, 3.0, 2.0, 7.0, 4.0]
    x = _make(vals, [2, 3])
    assert F.max(x).item()    == pytest.approx(7.0)
    assert F.argmax(x).item() == 4


def test_module_level_max_argmax():
    vals = [1.0, 5.0, 3.0, 2.0, 7.0, 4.0]
    x = _make(vals, [2, 3])
    assert dalus.max(x).item()    == pytest.approx(7.0)
    assert dalus.argmax(x).item() == 4


# item() for int64.

def test_item_int64_returns_python_int():
    x   = _make([1.0, 3.0, 2.0], [3])
    idx = x.argmax()
    v   = idx.item()
    assert isinstance(v, int)
    assert v == 1


# CUDA tests.

@requires_cuda
def test_cuda_max_full_reduction_matches_cpu():
    vals = [float(i - 5) for i in range(32)]
    x_cpu  = _make(vals, [4, 8])
    x_cuda = _make(vals, [4, 8], device="cuda")
    assert x_cuda.max().to("cpu").item() == pytest.approx(x_cpu.max().item())


@requires_cuda
def test_cuda_argmax_full_reduction_matches_cpu():
    vals = [float(i - 5) for i in range(32)]
    x_cpu  = _make(vals, [4, 8])
    x_cuda = _make(vals, [4, 8], device="cuda")
    assert x_cuda.argmax().to("cpu").item() == x_cpu.argmax().item()


@requires_cuda
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("keepdim", [False, True])
def test_cuda_max_dim_matches_cpu(dim, keepdim):
    vals = [float(i + 1) / 4.0 for i in range(24)]
    x_cpu  = _make(vals, [2, 3, 4])
    x_cuda = _make(vals, [2, 3, 4], device="cuda")

    y_cpu  = x_cpu.max(dim=dim, keepdim=keepdim)
    y_cuda = x_cuda.max(dim=dim, keepdim=keepdim)

    assert list(y_cuda.shape) == list(y_cpu.shape)
    assert y_cuda.to("cpu").tolist() == pytest.approx(y_cpu.tolist(), rel=1e-5)


@requires_cuda
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("keepdim", [False, True])
def test_cuda_argmax_dim_matches_cpu(dim, keepdim):
    vals = [float(i + 1) / 4.0 for i in range(24)]
    x_cpu  = _make(vals, [2, 3, 4])
    x_cuda = _make(vals, [2, 3, 4], device="cuda")

    idx_cpu  = x_cpu.argmax(dim=dim, keepdim=keepdim)
    idx_cuda = x_cuda.argmax(dim=dim, keepdim=keepdim)

    assert list(idx_cuda.shape) == list(idx_cpu.shape)
    assert idx_cuda.to("cpu").tolist() == idx_cpu.tolist()


@requires_cuda
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("keepdim", [False, True])
def test_cuda_max_dim_backward_matches_cpu(dim, keepdim):
    vals = [float(i + 1) for i in range(24)]
    x_cpu  = _make(vals, [2, 3, 4], requires_grad=True)
    x_cuda = _make(vals, [2, 3, 4], device="cuda", requires_grad=True)

    x_cpu.max(dim=dim, keepdim=keepdim).backward()
    x_cuda.max(dim=dim, keepdim=keepdim).backward()

    assert x_cuda.grad.to("cpu").tolist() == pytest.approx(
        x_cpu.grad.tolist(), rel=1e-5, abs=1e-5
    )
