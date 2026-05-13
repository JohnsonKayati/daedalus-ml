import daedalus as dalus


class Parameter:
    """Wraps a Tensor to mark it as a trainable parameter."""

    def __init__(self, data):
        if not isinstance(data, dalus.Tensor):
            raise TypeError(f"Parameter expects a Tensor, got {type(data).__name__}")
        data.requires_grad_(True)
        self._data = data


class Module:
    """Base class for all neural network modules, mirroring PyTorch's nn.Module."""

    def __init__(self):
        object.__setattr__(self, '_parameters', {})
        object.__setattr__(self, '_modules', {})
        object.__setattr__(self, 'training', True)

    def __setattr__(self, name, value):
        params = object.__getattribute__(self, '_parameters')
        modules = object.__getattribute__(self, '_modules')
        if isinstance(value, Parameter):
            params[name] = value._data
            modules.pop(name, None)
        elif isinstance(value, Module):
            modules[name] = value
            params.pop(name, None)
        else:
            params.pop(name, None)
            modules.pop(name, None)
            object.__setattr__(self, name, value)

    def __getattr__(self, name):
        params = object.__getattribute__(self, '_parameters')
        if name in params:
            return params[name]
        modules = object.__getattribute__(self, '_modules')
        if name in modules:
            return modules[name]
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

    def parameters(self):
        """Recursively yield all trainable parameter tensors (no duplicates)."""
        seen = set()

        def _collect(module):
            for p in module._parameters.values():
                key = id(p)
                if key not in seen:
                    seen.add(key)
                    yield p
            for m in module._modules.values():
                yield from _collect(m)

        yield from _collect(self)

    def named_parameters(self, prefix=""):
        """Recursively yield (name, tensor) pairs using state_dict-style names."""
        for name, p in self._parameters.items():
            yield prefix + name, p
        for mname, m in self._modules.items():
            yield from m.named_parameters(prefix + mname + '.')

    def train(self):
        """Set this module and child modules to training mode. Returns self."""
        self.training = True
        for m in self._modules.values():
            m.train()
        return self

    def eval(self):
        """Set this module and child modules to eval mode. Returns self."""
        self.training = False
        for m in self._modules.values():
            m.eval()
        return self

    def zero_grad(self):
        """Zero out gradients for all parameters."""
        for p in self.parameters():
            if p.grad is not None:
                p.zero_grad()

    def to(self, device):
        """Move all parameters to device in-place. Returns self."""
        for name in list(self._parameters.keys()):
            moved = self._parameters[name].to(device)
            moved.requires_grad_(True)
            self._parameters[name] = moved
        for m in self._modules.values():
            m.to(device)
        return self

    def cast(self, dtype):
        """Cast all parameters to dtype in-place. Returns self."""
        for name in list(self._parameters.keys()):
            casted = dalus.cast(self._parameters[name], dtype)
            casted.requires_grad_(True)
            self._parameters[name] = casted
        for m in self._modules.values():
            m.cast(dtype)
        return self

    def half(self):
        """Cast all parameters to float16. Returns self."""
        return self.cast("float16")

    def bfloat16(self):
        """Cast all parameters to bfloat16. Returns self."""
        return self.cast("bfloat16")

    def state_dict(self, _prefix=''):
        """Return {name: tensor} for every parameter, recursively."""
        sd = {}
        for name, p in self._parameters.items():
            sd[_prefix + name] = p
        for mname, m in self._modules.items():
            sd.update(m.state_dict(_prefix + mname + '.'))
        return sd

    def load_state_dict(self, state, strict=True):
        """Copy values from state into matching parameters in-place."""
        current = self.state_dict()
        if strict:
            missing    = set(current.keys()) - set(state.keys())
            unexpected = set(state.keys())   - set(current.keys())
            if missing:
                raise KeyError(f"Missing keys in state_dict: {sorted(missing)}")
            if unexpected:
                raise KeyError(f"Unexpected keys in state_dict: {sorted(unexpected)}")
        for name, p in current.items():
            if name not in state:
                continue
            src = state[name]
            if list(p.shape) != list(src.shape):
                raise ValueError(
                    f"size mismatch for '{name}': "
                    f"current {list(p.shape)} vs loaded {list(src.shape)}"
                )
            if p.dtype in ("float32", "float64"):
                p.mul_(0.0)
                p.add_(src, alpha=1.0)
                continue
            restored = src
            if restored.device != p.device:
                restored = restored.to(p.device)
            if restored.dtype != p.dtype:
                restored = dalus.cast(restored, p.dtype)
            restored.requires_grad_(p.requires_grad)
            self._replace_parameter(name, restored)
        return self

    def _replace_parameter(self, name, tensor):
        parts = name.split('.')
        module = self
        for part in parts[:-1]:
            module = module._modules[part]
        module._parameters[parts[-1]] = tensor

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"{type(self).__name__} must implement forward()")

    def __repr__(self):
        name = type(self).__name__
        if not self._modules and not self._parameters:
            return f"{name}()"
        lines = [f"{name}("]
        for k, m in self._modules.items():
            lines.append(f"  ({k}): {repr(m)}")
        for k, p in self._parameters.items():
            lines.append(f"  ({k}): Parameter(shape={p.shape})")
        lines.append(")")
        return "\n".join(lines)
