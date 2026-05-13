import numpy as np

import daedalus as dalus
from .module import Module, Parameter


def _device_tensor(values: np.ndarray, device):
    t = dalus.from_numpy(values.astype(np.float32))
    if device.is_cuda():
        t = t.to("cuda")
    return t


class _BatchNorm(Module):
    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
    ):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.affine = bool(affine)
        if affine:
            self.weight = Parameter(dalus.ones([num_features]))
            self.bias = Parameter(dalus.zeros([num_features]))
        self.running_mean = np.zeros((num_features,), dtype=np.float32)
        self.running_var = np.ones((num_features,), dtype=np.float32)

    def _axes(self, ndim):
        raise NotImplementedError

    def _stat_shape(self, ndim):
        raise NotImplementedError

    def _check_input(self, x):
        if x.shape[1] != self.num_features:
            raise ValueError(
                f"expected {self.num_features} channels, got {x.shape[1]}"
            )

    def forward(self, x):
        self._check_input(x)
        x_np = np.array(x.tolist(), dtype=np.float32).reshape(tuple(x.shape))

        if self.training:
            mean = x_np.mean(axis=self._axes(x.ndim), dtype=np.float32)
            var = x_np.var(axis=self._axes(x.ndim), dtype=np.float32)
            self.running_mean = (
                (1.0 - self.momentum) * self.running_mean + self.momentum * mean
            ).astype(np.float32)
            self.running_var = (
                (1.0 - self.momentum) * self.running_var + self.momentum * var
            ).astype(np.float32)
        else:
            mean = self.running_mean
            var = self.running_var

        stat_shape = self._stat_shape(x.ndim)
        mean_t = _device_tensor(mean.reshape(stat_shape), x.device)
        invstd_t = _device_tensor((1.0 / np.sqrt(var + self.eps)).reshape(stat_shape), x.device)
        y = (x + (-mean_t)) * invstd_t

        if self.affine:
            y = y * self.weight.reshape(list(stat_shape))
            y = y + self.bias.reshape(list(stat_shape))
        return y


class BatchNorm1d(_BatchNorm):
    """Minimal BatchNorm1d for 2D inputs shaped [N, C]."""

    def _axes(self, ndim):
        if ndim != 2:
            raise ValueError("BatchNorm1d expects a 2D [N, C] tensor")
        return (0,)

    def _stat_shape(self, ndim):
        if ndim != 2:
            raise ValueError("BatchNorm1d expects a 2D [N, C] tensor")
        return (1, self.num_features)


class BatchNorm2d(_BatchNorm):
    """Minimal BatchNorm2d for 4D inputs shaped [N, C, H, W]."""

    def _axes(self, ndim):
        if ndim != 4:
            raise ValueError("BatchNorm2d expects a 4D [N, C, H, W] tensor")
        return (0, 2, 3)

    def _stat_shape(self, ndim):
        if ndim != 4:
            raise ValueError("BatchNorm2d expects a 4D [N, C, H, W] tensor")
        return (1, self.num_features, 1, 1)
