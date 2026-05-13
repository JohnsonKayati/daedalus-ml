from pathlib import Path
from uuid import uuid4

import pytest

import daedalus as da
from daedalus.amp import GradScaler, MixedPrecisionOptimizer
from daedalus.nn import Linear, ReLU, Sequential
from daedalus.optim import Adam, SGD


CUDA = da.cuda_enabled()


def _checkpoint_path(name):
    return Path(f".checkpoint_{name}_{uuid4().hex}.pkl")


def _make_model():
    return Sequential(Linear(3, 4), ReLU(), Linear(4, 2))


def _x(device="cpu"):
    tensor = da.full([4, 3], 0.25)
    return tensor.to(device) if device != "cpu" else tensor


def _loss(model, x):
    out = model(x)
    return da.sum(out * out)


def _train_steps(model, optimizer, steps, device="cpu"):
    losses = []
    x = _x(device)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = _loss(model, x)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    return losses


def _train_amp_steps(model, optimizer, scaler, steps, device="cuda"):
    x = da.cast(_x(device), "float16")
    for _ in range(steps):
        optimizer.zero_grad()
        loss = _loss(model, x)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()


def _state_values(model):
    return {
        name: da.cast(tensor.to("cpu"), "float32").tolist()
        for name, tensor in model.state_dict().items()
    }


def _assert_model_states_close(left, right):
    left_state = _state_values(left)
    right_state = _state_values(right)
    assert left_state.keys() == right_state.keys()
    for key in left_state:
        assert right_state[key] == pytest.approx(left_state[key], rel=1e-6, abs=1e-6)


def test_checkpoint_model_parameter_roundtrip():
    model = _make_model()
    for param in model.parameters():
        param.fill_(0.125)

    path = _checkpoint_path("model")
    try:
        da.save_checkpoint(path, model=model)

        restored = _make_model()
        da.load_checkpoint(path, model=restored)
    finally:
        path.unlink(missing_ok=True)

    _assert_model_states_close(model, restored)


def test_checkpoint_metadata_roundtrip():
    metadata = {"epoch": 3, "step": 17, "loss": 0.25, "tag": "smoke"}
    path = _checkpoint_path("metadata")
    try:
        da.save_checkpoint(path, metadata=metadata)
        loaded = da.load_checkpoint(path)
    finally:
        path.unlink(missing_ok=True)

    assert loaded == metadata


def test_checkpoint_sgd_state_roundtrip():
    model = _make_model()
    optimizer = SGD(model.parameters(), lr=0.05, weight_decay=0.1, decay_bias=True)

    path = _checkpoint_path("sgd")
    try:
        da.save_checkpoint(path, model=model, optimizer=optimizer)

        restored_model = _make_model()
        restored_optimizer = SGD(restored_model.parameters(), lr=1.0)
        metadata = da.load_checkpoint(
            path,
            model=restored_model,
            optimizer=restored_optimizer,
        )
    finally:
        path.unlink(missing_ok=True)

    assert metadata == {}
    assert restored_optimizer.get_lr() == pytest.approx(0.05)
    assert restored_optimizer._weight_decay == pytest.approx(0.1)
    assert restored_optimizer._decay_bias is True


def test_checkpoint_adam_state_roundtrip():
    model = _make_model()
    optimizer = Adam(model.parameters(), lr=0.01)
    _train_steps(model, optimizer, 2)

    path = _checkpoint_path("adam")
    try:
        da.save_checkpoint(path, model=model, optimizer=optimizer)

        restored_model = _make_model()
        restored_optimizer = Adam(restored_model.parameters(), lr=1.0)
        da.load_checkpoint(path, model=restored_model, optimizer=restored_optimizer)
    finally:
        path.unlink(missing_ok=True)

    assert restored_optimizer.get_lr() == pytest.approx(0.01)
    assert restored_optimizer._t == optimizer._t
    for got, expected in zip(restored_optimizer._m, optimizer._m):
        assert got is not None
        assert got.tolist() == pytest.approx(expected.tolist(), rel=1e-6, abs=1e-6)
    for got, expected in zip(restored_optimizer._v, optimizer._v):
        assert got is not None
        assert got.tolist() == pytest.approx(expected.tolist(), rel=1e-6, abs=1e-6)


def test_checkpoint_resume_training_matches_continuous_adam_path():
    model = _make_model()
    optimizer = Adam(model.parameters(), lr=0.01)
    _train_steps(model, optimizer, 2)

    path = _checkpoint_path("resume")
    try:
        da.save_checkpoint(path, model=model, optimizer=optimizer, metadata={"step": 2})

        _train_steps(model, optimizer, 3)

        resumed_model = _make_model()
        resumed_optimizer = Adam(resumed_model.parameters(), lr=0.01)
        metadata = da.load_checkpoint(
            path,
            model=resumed_model,
            optimizer=resumed_optimizer,
        )
        _train_steps(resumed_model, resumed_optimizer, 3)
    finally:
        path.unlink(missing_ok=True)

    assert metadata == {"step": 2}
    _assert_model_states_close(model, resumed_model)


@pytest.mark.skipif(not CUDA, reason="CUDA not available")
def test_checkpoint_cuda_model_load_preserves_existing_device():
    model = _make_model()
    for param in model.parameters():
        param.fill_(0.5)
    model.to("cuda")

    path = _checkpoint_path("cuda")
    try:
        da.save_checkpoint(path, model=model)

        restored = _make_model().to("cuda")
        da.load_checkpoint(path, model=restored)
    finally:
        path.unlink(missing_ok=True)

    _assert_model_states_close(model, restored)
    assert all(param.device.is_cuda() for param in restored.parameters())


@pytest.mark.skipif(not CUDA, reason="CUDA not available")
def test_checkpoint_amp_optimizer_and_scaler_resume_matches_continuous_path():
    model = _make_model().to("cuda").half()
    optimizer = MixedPrecisionOptimizer(model, SGD, lr=0.01)
    scaler = GradScaler(init_scale=8.0, growth_interval=2)
    _train_amp_steps(model, optimizer, scaler, 2)

    path = _checkpoint_path("amp_resume")
    try:
        da.save_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            metadata={"scaler": scaler.state_dict(), "step": 2},
        )

        _train_amp_steps(model, optimizer, scaler, 2)

        resumed_model = _make_model().to("cuda").half()
        resumed_optimizer = MixedPrecisionOptimizer(resumed_model, SGD, lr=1.0)
        resumed_scaler = GradScaler(init_scale=1.0)
        metadata = da.load_checkpoint(
            path,
            model=resumed_model,
            optimizer=resumed_optimizer,
        )
        resumed_scaler.load_state_dict(metadata["scaler"])
        _train_amp_steps(resumed_model, resumed_optimizer, resumed_scaler, 2)
    finally:
        path.unlink(missing_ok=True)

    assert metadata["step"] == 2
    assert resumed_scaler.scale_factor == pytest.approx(scaler.scale_factor)
    _assert_model_states_close(model, resumed_model)
