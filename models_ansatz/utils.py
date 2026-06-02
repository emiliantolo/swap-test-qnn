import torch
import math

def kron_mat(mats):
    mats = mats[::-1]
    U = mats[0]
    for m in mats[1:]:
        if U.dim() == 3 and m.dim() == 3:
            U = torch.einsum("bij,bkl->bikjl", U, m).reshape(U.shape[0], U.shape[1]*m.shape[1], U.shape[2]*m.shape[2])
        elif U.dim() == 3 and m.dim() == 2:
            U = torch.einsum("bij,kl->bikjl", U, m).reshape(U.shape[0], U.shape[1]*m.shape[0], U.shape[2]*m.shape[1])
        elif U.dim() == 2 and m.dim() == 3:
            U = torch.einsum("ij,bkl->bikjl", U, m).reshape(m.shape[0], U.shape[0]*m.shape[1], U.shape[1]*m.shape[2])
        else:
            U = torch.kron(U, m)
    return U

def kron_vec(vecs):
    vecs = vecs[::-1]
    U = vecs[0]
    for v in vecs[1:]:
        if U.dim() == 2 and v.dim() == 2:
            U = torch.einsum("bi,bj->bij", U, v).reshape(U.shape[0], U.shape[1]*v.shape[1])
        elif U.dim() == 2 and v.dim() == 1:
            U = torch.einsum("bi,j->bij", U, v).reshape(U.shape[0], U.shape[1]*v.shape[0])
        elif U.dim() == 1 and v.dim() == 2:
            U = torch.einsum("i,bj->bij", U, v).reshape(v.shape[0], U.shape[0]*v.shape[1])
        else:
            U = torch.kron(U, v)
    return U

def RY(theta, device=None):
    if device is None and torch.is_tensor(theta):
        device = theta.device
    t = torch.as_tensor(theta, dtype=torch.float64, device=device)
    c = torch.cos(t / 2.0)
    s = torch.sin(t / 2.0)
    row0 = torch.stack([c, -s])
    row1 = torch.stack([s,  c])
    real_mat = torch.stack([row0, row1])
    imag_mat = torch.zeros_like(real_mat)
    return torch.complex(real_mat, imag_mat)

def RZ(theta, device=None):
    if device is None and torch.is_tensor(theta):
        device = theta.device
    t = torch.as_tensor(theta, dtype=torch.float64, device=device)
    cos_term = torch.cos(t / 2.0)
    sin_term = torch.sin(t / 2.0)
    a = torch.complex(cos_term, -sin_term)
    b = torch.complex(cos_term,  sin_term)
    return torch.diag(torch.stack([a, b]))

def P(theta, device=None):
    t = torch.as_tensor(theta, dtype=torch.float64, device=device)
    one = torch.ones((), dtype=torch.cdouble, device=t.device)
    phase = torch.exp(1j * t).to(dtype=torch.cdouble)
    return torch.diag(torch.stack([one, phase]))

def H(device=None):
    re = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=torch.float64) / math.sqrt(2.0)
    im = torch.zeros_like(re)
    return torch.complex(re, im).to(dtype=torch.cdouble)

def I(device=None):
    re = torch.eye(2, device=device, dtype=torch.float64)
    im = torch.zeros_like(re)
    return torch.complex(re, im).to(dtype=torch.cdouble)

def cnot_unitary(control, target, n_qubits, device=None):
    dim = 2 ** n_qubits
    idx = torch.arange(dim, dtype=torch.long, device=device)
    control_bits = (idx >> control) & 1
    flipped = idx ^ (1 << target)
    j = torch.where(control_bits == 1, flipped, idx)
    U = torch.zeros((dim, dim), dtype=torch.cdouble, device=device)
    U[j, idx] = 1.0
    return U

def cry_unitary(theta, control, target, n_qubits, device=None):
    if device is None and torch.is_tensor(theta):
        device = theta.device
    dim = 2 ** n_qubits
    t = torch.as_tensor(theta, dtype=torch.float64, device=device)
    cos_val = torch.complex(torch.cos(t / 2.0), torch.zeros_like(t))
    sin_val = torch.complex(torch.sin(t / 2.0), torch.zeros_like(t))

    idx = torch.arange(dim, dtype=torch.long, device=device)
    control_bits = (idx >> control) & 1
    target_bits = (idx >> target) & 1
    flipped = idx ^ (1 << target)

    ctrl_off = control_bits == 0
    ctrl_on_t0 = (control_bits == 1) & (target_bits == 0)
    ctrl_on_t1 = (control_bits == 1) & (target_bits == 1)

    U = torch.zeros((dim, dim), dtype=torch.cdouble, device=device)

    U[ctrl_off, idx[ctrl_off]] = 1.0

    U[ctrl_on_t0, idx[ctrl_on_t0]] = cos_val
    U[flipped[ctrl_on_t0], idx[ctrl_on_t0]] = sin_val

    U[ctrl_on_t1, idx[ctrl_on_t1]] = cos_val
    U[flipped[ctrl_on_t1], idx[ctrl_on_t1]] = -sin_val

    return U

def apply_single_qubit_gate(state, gate, qubit, n_qubits):
    """Apply a 2x2 gate to qubit of state vector(s). O(dim) per call.

    Args:
        state: (..., dim) complex state vector(s)
        gate: (2, 2) complex gate matrix
        qubit: qubit index (0 = least significant bit)
        n_qubits: total number of qubits
    Returns:
        state with gate applied to the specified qubit
    """
    dim = 2 ** n_qubits
    bit = 1 << qubit
    idx = torch.arange(dim, device=state.device, dtype=torch.long)
    i0 = idx[(idx & bit) == 0]
    i1 = i0 | bit
    s0 = state[..., i0]
    s1 = state[..., i1]
    out = torch.empty_like(state)
    out[..., i0] = gate[0, 0] * s0 + gate[0, 1] * s1
    out[..., i1] = gate[1, 0] * s0 + gate[1, 1] * s1
    return out


def precompute_qubit_indices(n_qubits, device=None):
    """Precompute i0, i1 index pairs for each qubit. Called once, reused across forwards."""
    dim = 2 ** n_qubits
    idx = torch.arange(dim, device=device, dtype=torch.long)
    pairs = []
    for q in range(n_qubits):
        bit = 1 << q
        i0 = idx[(idx & bit) == 0]
        i1 = i0 | bit
        pairs.append((i0, i1))
    return pairs


def apply_rotation_layer(state, thetas_ry, thetas_rz, qubit_indices):
    """Apply RZ(theta) @ RY(phi) on each qubit to state vector(s). Optimized batch version.

    Args:
        state: (..., dim) complex state vector(s)
        thetas_ry: (n,) RY angles per qubit
        thetas_rz: (n,) RZ angles per qubit
        qubit_indices: list of (i0, i1) from precompute_qubit_indices
    """
    n = len(qubit_indices)
    for q in range(n):
        gate = RZ(thetas_rz[q]) @ RY(thetas_ry[q])
        i0, i1 = qubit_indices[q]
        s0 = state[..., i0]
        s1 = state[..., i1]
        out = torch.empty_like(state)
        out[..., i0] = gate[0, 0] * s0 + gate[0, 1] * s1
        out[..., i1] = gate[1, 0] * s0 + gate[1, 1] * s1
        state = out
    return state


def apply_rotation_layer_ry(state, thetas_ry, qubit_indices):
    """Apply RY(theta) on each qubit to state vector(s). Optimized batch version."""
    n = len(qubit_indices)
    for q in range(n):
        gate = RY(thetas_ry[q])
        i0, i1 = qubit_indices[q]
        s0 = state[..., i0]
        s1 = state[..., i1]
        out = torch.empty_like(state)
        out[..., i0] = gate[0, 0] * s0 + gate[0, 1] * s1
        out[..., i1] = gate[1, 0] * s0 + gate[1, 1] * s1
        state = out
    return state


def apply_cnot(state, control, target, n_qubits):
    """Apply CNOT gate directly to state vector. O(dim).

    When control qubit is |1>, flips target qubit.
    """
    dim = 2 ** n_qubits
    idx = torch.arange(dim, device=state.device, dtype=torch.long)
    ctrl_bits = (idx >> control) & 1
    flipped = idx ^ (1 << target)
    mask = ctrl_bits == 1
    swap_i, swap_j = idx[mask], flipped[mask]
    out = state.clone()
    out[..., swap_i] = state[..., swap_j]
    out[..., swap_j] = state[..., swap_i]
    return out


def apply_cry(state, theta, control, target, n_qubits):
    """Apply controlled-RY gate directly to state vector. O(dim).

    RY(theta) = [[cos(t/2), -sin(t/2)], [sin(t/2), cos(t/2)]]
    Only applied when control qubit is |1>.
    """
    dim = 2 ** n_qubits
    t = torch.as_tensor(theta, dtype=torch.float64, device=state.device)
    cos_val = torch.complex(torch.cos(t / 2.0), torch.zeros_like(t))
    sin_val = torch.complex(torch.sin(t / 2.0), torch.zeros_like(t))

    idx = torch.arange(dim, device=state.device, dtype=torch.long)
    ctrl_bits = (idx >> control) & 1
    tgt_bits = (idx >> target) & 1
    flipped = idx ^ (1 << target)

    # Pairs where control=1: mix (i, i^(1<<target)) via RY
    mask = ctrl_bits == 1
    # For RY, we pair states that differ in target bit
    # i0 has target_bit=0, i1 has target_bit=1
    i0 = idx[mask & (tgt_bits == 0)]
    i1 = i0 | (1 << target)

    s0 = state[..., i0]
    s1 = state[..., i1]
    out = state.clone()
    out[..., i0] = cos_val * s0 + (-sin_val) * s1
    out[..., i1] = sin_val * s0 + cos_val * s1
    return out


def hadamard_unitary(target, n_qubits, device=None):
    return kron_mat([H(device=device) if q == target else I(device=device) for q in range(n_qubits)])

def cswap_unitary(control, target1, target2, n_qubits, device=None):
    dim = 2 ** n_qubits
    idx = torch.arange(dim, device=device)
    control_bits = (idx >> control) & 1
    t1_bits = (idx >> target1) & 1
    t2_bits = (idx >> target2) & 1
    swapped = idx ^ ((t1_bits ^ t2_bits) << target1) ^ ((t1_bits ^ t2_bits) << target2)
    j = torch.where(control_bits == 1, swapped, idx)
    U = torch.zeros((dim, dim), dtype=torch.cdouble, device=device)
    U[j, idx] = 1.0
    return U

def swap_test_unitary(n_total, device=None):
    n_data_qubits = n_total - 1
    H0 = hadamard_unitary(0, n_total, device=device)
    half = n_data_qubits // 2
    U_cswaps = torch.eye(2 ** n_total, dtype=torch.cdouble, device=device)
    for i in range(half):
        t1 = 1 + i
        t2 = 1 + i + half
        C = cswap_unitary(control=0, target1=t1, target2=t2, n_qubits=n_total, device=device)
        U_cswaps = C @ U_cswaps
    Hf = hadamard_unitary(0, n_total, device=device)
    U_total = Hf @ U_cswaps @ H0
    return U_total

def amplitude_encoding_register(features):
    if features.dim() == 1:
        features = features.unsqueeze(0)
    features = features.to(dtype=torch.cdouble)
    batch_size, d = features.shape
    num_qubits = max(1, math.ceil(math.log2(d)))
    norm = torch.norm(features, dim=1, keepdim=True)
    pad_len = 2 ** num_qubits - d
    padded = torch.cat([features, torch.zeros((batch_size, pad_len), dtype=torch.cdouble, device=features.device)], dim=1)
    return padded / norm

def phase_encoding_register(features, scale=1.0):
    if features.dim() == 1:
        features = features.unsqueeze(0)
    batch_size, d = features.shape
    dim_state = 2 ** d
    dtype_real = features.dtype
    indices = torch.arange(dim_state, device=features.device)
    bits = ((indices.unsqueeze(1) >> torch.arange(d, device=features.device)) & 1).to(dtype_real)
    phases = features @ bits.t()
    amplitudes = torch.exp(1j * scale * phases).to(torch.cdouble) / math.sqrt(dim_state)
    return amplitudes

def p0_ancilla(psi):
    if psi.dim() == 1:
        psi = psi.unsqueeze(0)
    return torch.sum(torch.abs(psi[:, 0::2])**2, dim=1)

def zero_state(n_qubits, device=None):
    dim = 2 ** n_qubits
    state = torch.zeros((dim,), dtype=torch.cdouble, device=device)
    state[0] = 1.0
    return state