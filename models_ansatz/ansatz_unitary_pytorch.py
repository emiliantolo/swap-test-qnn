import torch
import torch.nn as nn
from models_ansatz.utils import kron_mat, RY, RZ, cry_unitary, I
from models_ansatz.cache import get_full_entanglement, get_VTHETA_cnot_structure

class PyTorchEfficientSU2(nn.Module):

    def __init__(self, n_qubits, reps=1, theta_init=None, trainable_theta=True):
        super().__init__()
        self.n_qubits = n_qubits
        self.reps = reps
        self.P = 2 * n_qubits * (reps + 1)

        if theta_init is None:
            theta_init = torch.randn(self.P, dtype=torch.float64)
        else:
            theta_init = torch.as_tensor(theta_init).clone().detach().to(dtype=torch.float64)

        self.theta = nn.Parameter(theta_init, requires_grad=trainable_theta)

        # Precomputed unitaries (kept out of state_dict; recomputed lazily as needed)
        self.register_buffer("entangler", torch.empty(0, dtype=torch.cdouble), persistent=False)
        self.register_buffer("unitary", torch.empty(0, dtype=torch.cdouble), persistent=False)

        # If parameters are loaded after init, recompute derived unitaries
        self.register_load_state_dict_post_hook(lambda module, _incompatible: module._after_load())

        if not trainable_theta:
            self._build_static()

    def _reset_cached(self):
        self.entangler = torch.empty(0, dtype=torch.cdouble, device=self.theta.device)
        self.unitary = torch.empty(0, dtype=torch.cdouble, device=self.theta.device)

    def _build_static(self):
        self.unitary = self.get_unitary().detach()

    def _after_load(self):
        self._reset_cached()
        if not self.theta.requires_grad:
            self._build_static()

    def _rotation_layer_from_block(self, block):
        n = self.n_qubits
        RYs = block[:n]
        RZs = block[n:2*n]
        single_ops = []
        for q in range(n):
            single_ops.append(RZ(RZs[q]) @ RY(RYs[q]))
        return kron_mat(single_ops)

    def _entangler(self):
        if self.entangler.numel() == 0:
            self.entangler = get_full_entanglement(self.n_qubits, device=self.theta.device)
        return self.entangler

    def get_unitary(self):
        theta = self.theta
        n = self.n_qubits
        idx = 0
        device = theta.device
        U_total = torch.eye(2 ** n, dtype=torch.cdouble, device=device)

        # initial rotation block
        block = theta[idx: idx + 2 * n]; idx += 2 * n
        U_init = self._rotation_layer_from_block(block)
        U_total = U_init @ U_total

        # reps
        U_ent = self._entangler()
        for _ in range(self.reps):
            block = theta[idx: idx + 2 * n]; idx += 2 * n
            U_rot = self._rotation_layer_from_block(block)
            U_total = U_rot @ U_ent @ U_total

        return U_total

    def forward(self, state):
        if not self.theta.requires_grad:
            U = self.unitary
        else:
            U = self.get_unitary()
        return torch.matmul(state, U.T)

    def get_expectation(self, state, O_torch):
        psi = self.forward(state)
        return torch.real(torch.vdot(psi, O_torch @ psi))

class PyTorchRealAmplitudes(nn.Module):

    def __init__(self, n_qubits, reps=1, theta_init=None, trainable_theta=True):
        super().__init__()
        self.n_qubits = n_qubits
        self.reps = reps
        self.P = n_qubits * (reps + 1)

        if theta_init is None:
            theta_init = torch.randn(self.P, dtype=torch.float64)
        else:
            theta_init = torch.as_tensor(theta_init).clone().detach().to(dtype=torch.float64)

        self.theta = nn.Parameter(theta_init, requires_grad=trainable_theta)

        # Precomputed unitaries (kept out of state_dict; recomputed lazily as needed)
        self.register_buffer("entangler", torch.empty(0, dtype=torch.cdouble), persistent=False)
        self.register_buffer("unitary", torch.empty(0, dtype=torch.cdouble), persistent=False)

        # If parameters are loaded after init, recompute derived unitaries
        self.register_load_state_dict_post_hook(lambda module, _incompatible: module._after_load())

        if not trainable_theta:
            self._build_static()

    def _reset_cached(self):
        self.entangler = torch.empty(0, dtype=torch.cdouble, device=self.theta.device)
        self.unitary = torch.empty(0, dtype=torch.cdouble, device=self.theta.device)

    def _build_static(self):
        self.unitary = self.get_unitary().detach()

    def _after_load(self):
        self._reset_cached()
        if not self.theta.requires_grad:
            self._build_static()

    def _rotation_layer_from_block(self, block):
        n = self.n_qubits
        RYs = block[:n]
        single_ops = []
        for q in range(n):
            single_ops.append(RY(RYs[q]))
        return kron_mat(single_ops)

    def _entangler(self):
        if self.entangler.numel() == 0:
            self.entangler = get_full_entanglement(self.n_qubits, device=self.theta.device)
        return self.entangler

    def get_unitary(self):
        theta = self.theta
        n = self.n_qubits
        idx = 0
        device = theta.device
        U_total = torch.eye(2 ** n, dtype=torch.cdouble, device=device)

        # initial rotation block
        block = theta[idx: idx + n]; idx += n
        U_init = self._rotation_layer_from_block(block)
        U_total = U_init @ U_total

        # reps
        U_ent = self._entangler()
        for _ in range(self.reps):
            block = theta[idx: idx + n]; idx += n
            U_rot = self._rotation_layer_from_block(block)
            U_total = U_rot @ U_ent @ U_total

        return U_total

    def forward(self, state):
        if not self.theta.requires_grad:
            U = self.unitary
        else:
            U = self.get_unitary()
        return torch.matmul(state, U.T)

    def get_expectation(self, state, O_torch):
        psi = self.forward(state)
        return torch.real(torch.vdot(psi, O_torch @ psi))

class Vtheta(nn.Module):
    """Vtheta ansatz implementing exp[-θ_j/2 (X_{A_j} Y_{B_j} - Y_{A_j} X_{B_j})].
    
    For each pair of qubits (i, j) where j = i + (n_qubits-1)//2, applies:
      1. CNOT(i, j)
      2. CRY(2*theta_i, j, i) - control on j, target on i
      3. CNOT(i, j)
    """

    def __init__(self, n_qubits, theta_init=None, trainable_theta=True):
        super().__init__()
        self.n_qubits = n_qubits
        self.P = (n_qubits - 1) // 2

        if theta_init is None:
            theta_init = torch.randn(self.P, dtype=torch.float64)
        else:
            theta_init = torch.as_tensor(theta_init).clone().detach().to(dtype=torch.float64)

        self.theta = nn.Parameter(theta_init, requires_grad=trainable_theta)

        # Precomputed unitaries (kept out of state_dict; recomputed lazily as needed)
        self.register_buffer("cnot_structure", torch.empty(0, dtype=torch.cdouble), persistent=False)
        self.register_buffer("unitary", torch.empty(0, dtype=torch.cdouble), persistent=False)

        # If parameters are loaded after init, recompute derived unitaries
        self.register_load_state_dict_post_hook(lambda module, _incompatible: module._after_load())

        if not trainable_theta:
            self._build_static()

    def _reset_cached(self):
        self.cnot_structure = torch.empty(0, dtype=torch.cdouble, device=self.theta.device)
        self.unitary = torch.empty(0, dtype=torch.cdouble, device=self.theta.device)

    def _build_static(self):
        self.unitary = self.get_unitary().detach()

    def _after_load(self):
        self._reset_cached()
        if not self.theta.requires_grad:
            self._build_static()

    def _cnot_gates(self):
        if self.cnot_structure.numel() == 0:
            cnot_pairs, cnot_unitaries = get_VTHETA_cnot_structure(self.n_qubits, device=self.theta.device)
            self._cnot_pairs = cnot_pairs
            self._cnot_unitaries = cnot_unitaries
            # Mark as loaded
            self.cnot_structure = torch.tensor([1.0], dtype=torch.cdouble, device=self.theta.device)
        return self._cnot_pairs, self._cnot_unitaries

    def get_unitary(self):
        device = self.theta.device
        n = self.n_qubits
        cnot_pairs, cnot_unitaries = self._cnot_gates()
        dim = 2 ** n
        U_total = torch.eye(dim, dtype=torch.cdouble, device=device)
        for idx, (control, target) in enumerate(cnot_pairs):
            U_cnot = cnot_unitaries[idx]
            U_cry = cry_unitary(theta=2.0 * self.theta[idx], control=target, target=control, n_qubits=n, device=device)
            U_total = U_cnot @ U_cry @ U_cnot @ U_total
        return U_total

    def forward(self, state):
        if not self.theta.requires_grad:
            U = self.unitary
        else:
            U = self.get_unitary()
        return torch.matmul(state, U.T)

    def get_expectation(self, state, O_torch):
        psi = self.forward(state)
        return torch.real(torch.vdot(psi, O_torch @ psi))

class VthetaIQP(nn.Module):
    """Vtheta ansatz with IQP-style diagonal layers for swap-test QNN.
    
    Circuit structure (bipartite subsystems):
      - Subsystem A (input): qubits 0 to half-1
      - Subsystem B (weights): qubits half to n_qubits-1
      
      1. XY layer: Vtheta structure (CNOT-CRY-CNOT) on pairs (a_i, b_i) coupling input to weights
      2. Z layer: RZ rotations on all qubits (both input and weight registers)
      3. ZZ within A: ZZ on (a_i, a_{i+1}) for consecutive input qubits
      4. ZZ within B: ZZ on (b_i, b_{i+1}) for consecutive weight qubits
      5. ZZ cross: ZZ on (a_i, b_{i+1}) for cross-register interactions
    
    Total parameters:
      - theta_xy: (n_qubits - 1) // 2
      - theta_z: n_qubits
      - theta_zz_a: half - 1
      - theta_zz_b: n_qubits - half - 1
      - theta_zz_cross: min(half, n_qubits - half - 1)
    """

    def __init__(self, n_qubits, theta_init=None, trainable_theta=True):
        super().__init__()
        self.n_qubits = n_qubits
        self.half = (n_qubits - 1) // 2
        
        # Calculate number of parameters
        self.n_xy = self.half
        self.n_z = n_qubits
        self.n_zz_a = max(0, self.half - 1)  # ZZ within subsystem A
        self.n_zz_b = max(0, n_qubits - self.half - 1)  # ZZ within subsystem B
        self.n_zz_cross = min(self.half, n_qubits - self.half - 1) if n_qubits - self.half - 1 > 0 else 0  # ZZ cross
        self.P = self.n_xy + self.n_z + self.n_zz_a + self.n_zz_b + self.n_zz_cross

        if theta_init is None:
            theta_init = torch.randn(self.P, dtype=torch.float64)
        else:
            theta_init = torch.as_tensor(theta_init).clone().detach().to(dtype=torch.float64)

        self.theta = nn.Parameter(theta_init, requires_grad=trainable_theta)

        # Precomputed unitaries (kept out of state_dict; recomputed lazily as needed)
        self.register_buffer("cnot_structure", torch.empty(0, dtype=torch.cdouble), persistent=False)
        self.register_buffer("unitary", torch.empty(0, dtype=torch.cdouble), persistent=False)

        # If parameters are loaded after init, recompute derived unitaries
        self.register_load_state_dict_post_hook(lambda module, _incompatible: module._after_load())

        if not trainable_theta:
            self._build_static()

    def _reset_cached(self):
        self.cnot_structure = torch.empty(0, dtype=torch.cdouble, device=self.theta.device)
        self.unitary = torch.empty(0, dtype=torch.cdouble, device=self.theta.device)

    def _build_static(self):
        self.unitary = self.get_unitary().detach()

    def _after_load(self):
        self._reset_cached()
        if not self.theta.requires_grad:
            self._build_static()

    def _cnot_gates(self):
        """Lazily load cached CNOT structure."""
        if self.cnot_structure.numel() == 0:
            cnot_pairs, cnot_unitaries = get_VTHETA_cnot_structure(self.n_qubits, device=self.theta.device)
            self._cnot_pairs = cnot_pairs
            self._cnot_unitaries = cnot_unitaries
            # Mark as loaded
            self.cnot_structure = torch.tensor([1.0], dtype=torch.cdouble, device=self.theta.device)
        return self._cnot_pairs, self._cnot_unitaries

    def get_unitary(self):
        """Build the VthetaIQP unitary circuit."""
        device = self.theta.device
        n = self.n_qubits
        half = self.half
        
        # Split parameters
        idx = 0
        theta_xy = self.theta[idx:idx+self.n_xy]; idx += self.n_xy
        theta_z = self.theta[idx:idx+self.n_z]; idx += self.n_z
        theta_zz_a = self.theta[idx:idx+self.n_zz_a]; idx += self.n_zz_a
        theta_zz_b = self.theta[idx:idx+self.n_zz_b]; idx += self.n_zz_b
        theta_zz_cross = self.theta[idx:idx+self.n_zz_cross]
        
        # Get cached CNOT structure for Vtheta pairs
        cnot_pairs, cnot_unitaries = self._cnot_gates()
        
        # Start with identity
        dim = 2 ** n
        U_total = torch.eye(dim, dtype=torch.cdouble, device=device)
        
        # 1. XY layer (Vtheta structure on pairs a_i, b_i)
        for idx_pair, (control, target) in enumerate(cnot_pairs):
            U_cnot = cnot_unitaries[idx_pair]
            U_cry = cry_unitary(theta=2.0 * theta_xy[idx_pair], control=target, target=control, n_qubits=n, device=device)
            U_total = U_cnot @ U_cry @ U_cnot @ U_total
        
        # 2. Z layer (single-qubit RZ on all qubits)
        for q in range(n):
            U_rz = kron_mat([RZ(theta_z[q]) if i == q else I(device=device) for i in range(n)])
            U_total = U_rz @ U_total
        
        # 3. ZZ within subsystem A (a_i, a_{i+1})
        from models_ansatz.cache import get_cnot
        for i in range(half - 1):
            j = i + 1  # Next qubit in subsystem A
            U_cnot1 = get_cnot(i, j, n, device=device)
            U_rz_j = kron_mat([RZ(theta_zz_a[i]) if q == j else I(device=device) for q in range(n)])
            U_cnot2 = U_cnot1
            U_total = U_cnot2 @ U_rz_j @ U_cnot1 @ U_total
        
        # 4. ZZ within subsystem B (b_i, b_{i+1})
        for i in range(n - half - 1):
            q1 = half + i
            q2 = half + i + 1  # Next qubit in subsystem B
            U_cnot1 = get_cnot(q1, q2, n, device=device)
            U_rz_j = kron_mat([RZ(theta_zz_b[i]) if q == q2 else I(device=device) for q in range(n)])
            U_cnot2 = U_cnot1
            U_total = U_cnot2 @ U_rz_j @ U_cnot1 @ U_total
        
        # 5. ZZ cross-subsystem (a_i, b_{i+1})
        for i in range(self.n_zz_cross):
            q1 = i  # a_i in subsystem A
            q2 = half + i + 1  # b_{i+1} in subsystem B
            if q2 < n:  # Safety check
                U_cnot1 = get_cnot(q1, q2, n, device=device)
                U_rz_j = kron_mat([RZ(theta_zz_cross[i]) if q == q2 else I(device=device) for q in range(n)])
                U_cnot2 = U_cnot1
                U_total = U_cnot2 @ U_rz_j @ U_cnot1 @ U_total
        
        return U_total

    def forward(self, state):
        if not self.theta.requires_grad:
            U = self.unitary
        else:
            U = self.get_unitary()
        return torch.matmul(state, U.T)

    def get_expectation(self, state, O_torch):
        psi = self.forward(state)
        return torch.real(torch.vdot(psi, O_torch @ psi))
