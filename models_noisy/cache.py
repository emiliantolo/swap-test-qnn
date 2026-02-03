import torch

_SIGN_PATTERN_CACHE = {}
_FROZEN_WEIGHT_CACHE = {}
_FROZEN_PARAMS_REGISTRY = {}

def _tensor_id(tensor):
    if tensor is None:
        return None
    return (id(tensor.data_ptr()), tuple(tensor.shape), str(tensor.dtype))

def _device_key(device):
    return str(device)

def get_sign_patterns(n_qubits, device=None, dtype=torch.float64):
    dev_key = _device_key(device)
    key = (int(n_qubits), dev_key, str(dtype))
    signs = _SIGN_PATTERN_CACHE.get(key)
    if signs is None:
        z = torch.arange(2 ** n_qubits, device=device)[:, None]
        bits = (z >> torch.arange(n_qubits, device=device)[None, :]) & 1
        signs = (1 - 2 * bits).to(dtype=dtype)
        _SIGN_PATTERN_CACHE[key] = signs
    return signs

def mark_parameter_frozen(param_tensor, param_id=None):
    if param_tensor is None:
        return
    pid = param_id if param_id is not None else _tensor_id(param_tensor)
    _FROZEN_PARAMS_REGISTRY[pid] = True

def is_parameter_frozen(param_tensor):
    if param_tensor is None:
        return False
    pid = _tensor_id(param_tensor)
    return _FROZEN_PARAMS_REGISTRY.get(pid, False)

def cache_frozen_weight_computation(weight_tensor, computation_id, result, params_key=None):
    if weight_tensor is None or result is None or not is_parameter_frozen(weight_tensor):
        return result
    weight_id = _tensor_id(weight_tensor)
    key = (weight_id, computation_id) + (params_key if params_key else ())
    _FROZEN_WEIGHT_CACHE[key] = result.detach()
    return result

def get_cached_frozen_weight_computation(weight_tensor, computation_id, params_key=None):
    if weight_tensor is None or not is_parameter_frozen(weight_tensor):
        return None
    weight_id = _tensor_id(weight_tensor)
    key = (weight_id, computation_id) + (params_key if params_key else ())
    return _FROZEN_WEIGHT_CACHE.get(key)

def clear_weight_cache():
    _FROZEN_WEIGHT_CACHE.clear()

def clear_sign_pattern_cache():
    _SIGN_PATTERN_CACHE.clear()

def clear_all_noisy_caches():
    clear_weight_cache()
    clear_sign_pattern_cache()
