import daedalus as dalus
import random
from daedalus.nn.layernorm import layer_norm as _layer_norm
from daedalus.nn.embedding import embedding as _embedding


def relu(x):
    return dalus.relu(x)


def sigmoid(x):
    return dalus.sigmoid(x)


def tanh(x):
    return dalus.tanh(x)


def leaky_relu(x, negative_slope=0.01):
    return dalus.leaky_relu(x, negative_slope)


def gelu(x):
    return dalus.gelu(x)


def exp(x):
    return dalus.exp(x)


def log_softmax(x, dim=-1):
    return dalus.log_softmax(x, dim=dim)


def nll_loss(log_probs, targets, reduction="mean"):
    return dalus.nll_loss(log_probs, targets, reduction=reduction)


def _scalar(value, device):
    out = dalus.full([1], float(value))
    if device.is_cuda():
        out = out.to("cuda")
    return out


def scaled_dot_product_attention(q, k, v, mask=None, dropout_p=0.0, training=True):
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("scaled_dot_product_attention expects q, k, v with shape [B, T, D]")
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError("scaled_dot_product_attention expects q, k, v to have matching shapes")
    if q.device != k.device or q.device != v.device:
        raise ValueError("scaled_dot_product_attention expects q, k, v on the same device")
    d = int(q.shape[-1])
    if d <= 0:
        raise ValueError("scaled_dot_product_attention requires non-empty feature dimension")

    k_t = k.transpose(-2, -1)

    scores = dalus.matmul(q, k_t) * _scalar(d ** -0.5, q.device)
    if mask is not None:
        scores = scores + mask

    weights = dalus.exp(dalus.log_softmax(scores, dim=-1))
    if dropout_p > 0.0 and training:
        weights = dalus.dropout(
            weights,
            float(dropout_p),
            random.randrange(0, 2**63),
        )
    return dalus.matmul(weights, v)


def sum(x, dim=None, keepdim=False):
    return dalus.sum(x, dim=dim, keepdim=keepdim)


def mean(x, dim=None, keepdim=False):
    return dalus.mean(x, dim=dim, keepdim=keepdim)


def max(x, dim=None, keepdim=False):
    return dalus.max(x, dim=dim, keepdim=keepdim)


def argmax(x, dim=None, keepdim=False):
    return dalus.argmax(x, dim=dim, keepdim=keepdim)


def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    return _layer_norm(x, normalized_shape, weight=weight, bias=bias, eps=eps)


def embedding(input, weight, padding_idx=None):
    return _embedding(input, weight, padding_idx=padding_idx)
