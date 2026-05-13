import pickle
import daedalus as dalus


def _tensor_to_dict(t):
    return {'data': t.tolist(), 'shape': list(t.shape)}


def _tensor_from_dict(d):
    shape = d['shape']
    data  = d['data']
    t = dalus.zeros(shape)
    if not shape:
        return t
    ndim = len(shape)
    strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    for k, v in enumerate(data):
        idx, rem = [], k
        for i in range(ndim):
            idx.append(rem // strides[i])
            rem %= strides[i]
        t.set_item(idx, v)
    return t


def save_state_dict(model, path):
    """Serialize model.state_dict() to a pickle file."""
    serial = {k: _tensor_to_dict(v) for k, v in model.state_dict().items()}
    with open(path, 'wb') as f:
        pickle.dump(serial, f)


def load_state_dict(model, path):
    """Load a pickle file produced by save_state_dict() into model."""
    with open(path, 'rb') as f:
        serial = pickle.load(f)
    sd = {k: _tensor_from_dict(v) for k, v in serial.items()}
    model.load_state_dict(sd)
