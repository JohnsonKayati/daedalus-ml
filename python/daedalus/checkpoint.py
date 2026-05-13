import pickle

import numpy as np

import daedalus as dalus


_NUMPY_DTYPES = {
    "float32": np.float32,
    "float64": np.float64,
    "float16": np.float16,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
    "int8": np.int8,
    "bool": np.bool_,
}


def _tensor_to_record(tensor):
    materialized = tensor.to("cpu") if tensor.device.is_cuda() else tensor
    return {
        "__tensor__": True,
        "shape": list(tensor.shape),
        "dtype": tensor.dtype,
        "data": materialized.tolist(),
    }


def _tensor_from_record(record, device=None):
    dtype = record["dtype"]
    shape = list(record["shape"])
    data = record["data"]
    if dtype == "bfloat16":
        array = np.array(data, dtype=np.float32).reshape(shape)
        tensor = dalus.from_numpy(array, dtype="bfloat16")
    elif dtype in _NUMPY_DTYPES:
        array = np.array(data, dtype=_NUMPY_DTYPES[dtype]).reshape(shape)
        tensor = dalus.from_numpy(array)
    else:
        raise RuntimeError(f"checkpoint: unsupported tensor dtype '{dtype}'")
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def _serialize_value(value):
    if isinstance(value, dalus.Tensor):
        return _tensor_to_record(value)
    if isinstance(value, dict):
        return {key: _serialize_value(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_serialize_value(item) for item in value)
    return value


def _deserialize_value(value, device=None):
    if isinstance(value, dict) and value.get("__tensor__") is True:
        return _tensor_from_record(value, device=device)
    if isinstance(value, dict):
        return {key: _deserialize_value(val, device=device) for key, val in value.items()}
    if isinstance(value, list):
        return [_deserialize_value(item, device=device) for item in value]
    if isinstance(value, tuple):
        return tuple(_deserialize_value(item, device=device) for item in value)
    return value


def _model_state_records(model):
    return [
        (name, _tensor_to_record(tensor))
        for name, tensor in sorted(model.state_dict().items())
    ]


def _load_model_state(model, records, map_location):
    if map_location is not None and hasattr(model, "to"):
        model.to(map_location)
    current = model.state_dict()
    restored = {}
    for name, record in records:
        device = map_location
        if device is None and name in current:
            device = current[name].device
        restored[name] = _tensor_from_record(record, device=device)
    model.load_state_dict(restored)


def save_checkpoint(path, model=None, optimizer=None, metadata=None):
    payload = {
        "version": 1,
        "metadata": dict(metadata or {}),
        "model": None,
        "optimizer": None,
    }
    if model is not None:
        if not hasattr(model, "state_dict"):
            raise TypeError("save_checkpoint: model must expose state_dict()")
        payload["model"] = _model_state_records(model)
    if optimizer is not None:
        if not hasattr(optimizer, "state_dict"):
            raise TypeError(
                "save_checkpoint: optimizer does not support state_dict()"
            )
        payload["optimizer"] = _serialize_value(optimizer.state_dict())
    with open(path, "wb") as handle:
        pickle.dump(payload, handle)


def load_checkpoint(path, model=None, optimizer=None, map_location=None):
    with open(path, "rb") as handle:
        payload = pickle.load(handle)
    if payload.get("version") != 1:
        raise RuntimeError("load_checkpoint: unsupported checkpoint version")
    if model is not None:
        if payload.get("model") is None:
            raise RuntimeError("load_checkpoint: checkpoint has no model state")
        _load_model_state(model, payload["model"], map_location)
    if optimizer is not None:
        if payload.get("optimizer") is None:
            raise RuntimeError("load_checkpoint: checkpoint has no optimizer state")
        if not hasattr(optimizer, "load_state_dict"):
            raise TypeError(
                "load_checkpoint: optimizer does not support load_state_dict()"
            )
        state = _deserialize_value(payload["optimizer"], device=map_location)
        optimizer.load_state_dict(state, map_location=map_location)
    return payload.get("metadata", {})
