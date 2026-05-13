import pytest
import daedalus as dalus
from daedalus import Device, DeviceType


def _cuda_available():
    try:
        dalus.zeros([1]).to("cuda")
        return True
    except RuntimeError:
        return False


no_cuda = pytest.mark.skipif(_cuda_available(), reason="CUDA is available")


# Device construction.

def test_default_device_is_cpu():
    d = Device()
    assert d.is_cpu()
    assert not d.is_cuda()
    assert d.index == 0


def test_explicit_cpu_device():
    d = Device(DeviceType.CPU, 0)
    assert d.is_cpu()
    assert d.type == DeviceType.CPU


def test_explicit_cuda_device():
    d = Device(DeviceType.CUDA, 0)
    assert d.is_cuda()
    assert not d.is_cpu()
    assert d.index == 0


def test_device_equality():
    assert Device(DeviceType.CPU, 0) == Device(DeviceType.CPU, 0)
    assert Device(DeviceType.CUDA, 1) == Device(DeviceType.CUDA, 1)
    assert Device(DeviceType.CPU, 0) != Device(DeviceType.CUDA, 0)


def test_device_repr_cpu():
    d = Device(DeviceType.CPU, 0)
    assert repr(d) == "device('cpu')"


def test_device_repr_cuda():
    d = Device(DeviceType.CUDA, 0)
    assert repr(d) == "device('cuda:0')"


def test_device_repr_cuda_index():
    d = Device(DeviceType.CUDA, 2)
    assert repr(d) == "device('cuda:2')"


# Tensor.device property.

def test_tensor_device_defaults_to_cpu():
    t = dalus.zeros([3, 4])
    assert t.device.is_cpu()


def test_tensor_device_type():
    t = dalus.ones([2])
    assert t.device.type == DeviceType.CPU
    assert t.device.index == 0


def test_tensor_device_after_cpu_copy():
    t = dalus.full([2, 3], 7.0)
    c = t.to("cpu")
    assert c.device.is_cpu()


# CUDA unavailable in non-CUDA builds.

@no_cuda
def test_cuda_tensor_raises_runtime_error():
    t = dalus.zeros([2, 2])
    with pytest.raises(RuntimeError):
        t.to(Device(DeviceType.CUDA, 0))


@no_cuda
def test_cuda_string_raises_runtime_error():
    t = dalus.zeros([2, 2])
    with pytest.raises(RuntimeError):
        t.to("cuda")


@no_cuda
def test_cuda_indexed_string_raises_runtime_error():
    t = dalus.zeros([2, 2])
    with pytest.raises(RuntimeError):
        t.to("cuda:0")


def test_invalid_device_string_raises():
    t = dalus.zeros([2, 2])
    with pytest.raises(Exception):
        t.to("tpu")
