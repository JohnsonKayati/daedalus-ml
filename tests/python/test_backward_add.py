import daedalus as dalus
import pytest


def test_backward_add_left_requires_grad():
    a = dalus.ones([2, 3])
    b = dalus.ones([2, 3])
    a.requires_grad_(True)

    c = a + b
    c.backward()

    assert a.grad.tolist() == pytest.approx([1.0] * 6)
    assert b.grad is None


def test_backward_add_right_requires_grad():
    a = dalus.ones([2, 3])
    b = dalus.ones([2, 3])
    b.requires_grad_(True)

    c = a + b
    c.backward()

    assert a.grad is None
    assert b.grad.tolist() == pytest.approx([1.0] * 6)


def test_backward_add_both_require_grad():
    a = dalus.ones([2, 3])
    b = dalus.ones([2, 3])
    a.requires_grad_(True)
    b.requires_grad_(True)

    c = a + b
    c.backward()

    assert a.grad.tolist() == pytest.approx([1.0] * 6)
    assert b.grad.tolist() == pytest.approx([1.0] * 6)


def test_backward_accumulates():
    a = dalus.ones([2, 3])
    b = dalus.ones([2, 3])
    a.requires_grad_(True)

    c = a + b
    c.backward(retain_graph=True)
    c.backward()

    assert a.grad.tolist() == pytest.approx([2.0] * 6)


def test_backward_no_requires_grad_raises():
    a = dalus.ones([2, 3])
    b = dalus.ones([2, 3])
    c = a + b

    with pytest.raises(RuntimeError):
        c.backward()
