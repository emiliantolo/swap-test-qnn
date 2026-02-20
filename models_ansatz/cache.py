import torch
from models_ansatz.utils import swap_test_unitary, zero_state, kron_mat, H, cnot_unitary

_SWAPTEST_CACHE = {}
_ZERO_STATE_CACHE = {}

_H_KRON_CACHE = {}
_CNOT_CACHE = {}

_FULL_ENTANGLER_CACHE = {}
_VTHETA_CNOT_CACHE = {}

_PARITY_SIGNS_CACHE = {}

def _device_key(device):
    return str(device)

def get_swap_test_unitary(n_total, device=None):
    key = (int(n_total), _device_key(device))
    U = _SWAPTEST_CACHE.get(key)
    if U is None:
        U = swap_test_unitary(n_total, device=device)
        _SWAPTEST_CACHE[key] = U
    return U

def get_zero_state(n_qubits, device=None):
    key = (int(n_qubits), _device_key(device))
    state = _ZERO_STATE_CACHE.get(key)
    if state is None:
        state = zero_state(n_qubits, device=device)
        _ZERO_STATE_CACHE[key] = state
    return state

def clear_qnn_caches():
    _SWAPTEST_CACHE.clear()
    _ZERO_STATE_CACHE.clear()

def get_h_kron(n_qubits, device=None):
    dev_key = _device_key(device)
    key = (int(n_qubits), dev_key)
    U = _H_KRON_CACHE.get(key)
    if U is None:
        dev = torch.device(device) if isinstance(device, str) else device
        U = kron_mat([H(device=dev) for _ in range(int(n_qubits))])
        _H_KRON_CACHE[key] = U
    return U

def get_cnot(control, target, n_qubits, device=None):
    dev_key = _device_key(device)
    key = (int(n_qubits), dev_key, int(control), int(target))
    U = _CNOT_CACHE.get(key)
    if U is None:
        dev = torch.device(device) if isinstance(device, str) else device
        U = cnot_unitary(control, target, n_qubits, device=dev)
        _CNOT_CACHE[key] = U
    return U

def clear_featuremap_caches():
    _H_KRON_CACHE.clear()
    _CNOT_CACHE.clear()

def get_full_entanglement(n_qubits, device=None):
    dev_key = _device_key(device)
    key = (int(n_qubits), dev_key)
    U = _FULL_ENTANGLER_CACHE.get(key)
    if U is None:
        dev = torch.device(device) if isinstance(device, str) else device
        n = int(n_qubits)
        dim = 2 ** n
        U = torch.eye(dim, dtype=torch.cdouble, device=dev)
        for c in range(n):
            for t in range(c + 1, n):
                U = cnot_unitary(c, t, n, device=dev) @ U
        _FULL_ENTANGLER_CACHE[key] = U
    return U

def get_VTHETA_cnot_structure(n_qubits, device=None):
    dev_key = _device_key(device)
    key = (int(n_qubits), dev_key)
    cached = _VTHETA_CNOT_CACHE.get(key)
    if cached is None:
        dev = torch.device(device) if isinstance(device, str) else device
        n = int(n_qubits)
        half = (n - 1) // 2
        cnot_pairs = []
        for i in range(half):
            j = i + half
            cnot_pairs.append((i, j))
        dim = 2 ** n
        cnot_unitaries = []
        for control, target in cnot_pairs:
            U = cnot_unitary(control, target, n, device=dev)
            cnot_unitaries.append(U)
        cached = (cnot_pairs, cnot_unitaries)
        _VTHETA_CNOT_CACHE[key] = cached
    return cached

def clear_ansatz_caches():
    _FULL_ENTANGLER_CACHE.clear()
    _VTHETA_CNOT_CACHE.clear()

def get_parity_signs(n_qubits, device=None, dtype=torch.float64):
    # Returns a vector s of length 2**n_qubits with s[i] = +1 for even parity popcount(i), -1 for odd.
    dev_key = _device_key(device)
    dtype_str = str(dtype)
    key = (int(n_qubits), dev_key, dtype_str)
    s = _PARITY_SIGNS_CACHE.get(key)
    if s is None:
        dev = torch.device(device) if isinstance(device, str) else device
        n = int(n_qubits)
        dim = 2 ** n
        indices = torch.arange(dim, device=dev, dtype=torch.int64)
        bits = ((indices.unsqueeze(1) >> torch.arange(n, device=dev, dtype=torch.int64)) & 1)
        parity = (bits.sum(dim=1) & 1).to(torch.int64)
        s = (1 - 2 * parity).to(dtype=dtype)
        _PARITY_SIGNS_CACHE[key] = s
    return s

def clear_measurement_caches():
    _PARITY_SIGNS_CACHE.clear()

def clear_all_caches():
    clear_qnn_caches()
    clear_featuremap_caches()
    clear_ansatz_caches()
    clear_measurement_caches()
