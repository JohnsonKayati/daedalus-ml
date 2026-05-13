"""Tests for Module.state_dict / load_state_dict and file save/load."""
import tempfile
import os
import pytest
import daedalus
from daedalus.nn import Linear, ReLU, Sequential, Conv2D


def _make_model():
    return Sequential(Linear(4, 8), ReLU(), Linear(8, 2))


# state_dict keys.

def test_state_dict_linear_keys():
    model = Linear(4, 2)
    sd = model.state_dict()
    assert set(sd.keys()) == {'weight', 'bias'}


def test_state_dict_sequential_keys():
    model = _make_model()
    sd = model.state_dict()
    assert set(sd.keys()) == {'0.weight', '0.bias', '2.weight', '2.bias'}


def test_state_dict_nested_keys():
    """ReLU has no parameters; its absence is correct."""
    model = Sequential(Linear(2, 4), ReLU(), Linear(4, 1))
    sd = model.state_dict()
    assert '1.weight' not in sd      # ReLU has no params
    assert '0.weight' in sd
    assert '2.weight' in sd


def test_state_dict_values_are_tensors():
    model = Linear(4, 2)
    for v in model.state_dict().values():
        assert isinstance(v, daedalus.Tensor)


def test_state_dict_shapes():
    model = Linear(4, 2)
    sd = model.state_dict()
    assert list(sd['weight'].shape) == [4, 2]
    assert list(sd['bias'].shape)   == [2]


# load_state_dict.

def test_load_state_dict_restores_values():
    model = Linear(4, 2)
    # Manually set weight to known values
    for i in range(4):
        for j in range(2):
            model.weight.set_item([i, j], float(i * 2 + j + 1))

    sd = model.state_dict()

    # Build a fresh model and load
    model2 = Linear(4, 2)
    model2.load_state_dict(sd)

    assert model2.weight.tolist() == pytest.approx(model.weight.tolist())
    assert model2.bias.tolist()   == pytest.approx(model.bias.tolist())


def test_load_state_dict_preserves_requires_grad():
    model  = Linear(4, 2)
    model2 = Linear(4, 2)
    model2.load_state_dict(model.state_dict())
    for p in model2.parameters():
        assert p.requires_grad


def test_load_state_dict_shape_mismatch_raises():
    model1 = Linear(4, 2)
    model2 = Linear(4, 3)   # different out_features
    with pytest.raises((ValueError, KeyError)):
        model2.load_state_dict(model1.state_dict())


def test_load_state_dict_missing_key_raises():
    model = Linear(4, 2)
    sd = model.state_dict()
    del sd['bias']
    with pytest.raises(KeyError):
        model.load_state_dict(sd, strict=True)


def test_load_state_dict_unexpected_key_raises():
    model = Linear(4, 2)
    sd = model.state_dict()
    sd['extra'] = daedalus.zeros([1])
    with pytest.raises(KeyError):
        model.load_state_dict(sd, strict=True)


def test_load_state_dict_non_strict_ignores_missing():
    model = Linear(4, 2)
    sd = {'weight': model.state_dict()['weight']}   # no bias
    # Should not raise with strict=False
    model.load_state_dict(sd, strict=False)


# File save/load round-trip.

def test_save_load_roundtrip_linear():
    model1 = Linear(4, 2)
    # Set distinctive values
    for i in range(4):
        for j in range(2):
            model1.weight.set_item([i, j], float(i + j) * 0.3)

    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
        path = f.name
    try:
        daedalus.save_state_dict(model1, path)

        model2 = Linear(4, 2)
        daedalus.load_state_dict(model2, path)

        assert model2.weight.tolist() == pytest.approx(model1.weight.tolist(), rel=1e-5)
    finally:
        os.unlink(path)


def test_save_load_roundtrip_sequential():
    model1 = _make_model()

    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
        path = f.name
    try:
        daedalus.save_state_dict(model1, path)

        model2 = _make_model()
        daedalus.load_state_dict(model2, path)

        sd1 = model1.state_dict()
        sd2 = model2.state_dict()
        for key in sd1:
            assert sd2[key].tolist() == pytest.approx(sd1[key].tolist(), rel=1e-5)
    finally:
        os.unlink(path)


def test_save_load_roundtrip_conv2d():
    model1 = Sequential(
        Conv2D(1, 4, kernel_size=3, padding=1),
        ReLU(),
        Linear(4, 2),
    )
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
        path = f.name
    try:
        daedalus.save_state_dict(model1, path)

        model2 = Sequential(
            Conv2D(1, 4, kernel_size=3, padding=1),
            ReLU(),
            Linear(4, 2),
        )
        daedalus.load_state_dict(model2, path)

        sd1, sd2 = model1.state_dict(), model2.state_dict()
        for key in sd1:
            assert sd2[key].tolist() == pytest.approx(sd1[key].tolist(), rel=1e-5)
    finally:
        os.unlink(path)
