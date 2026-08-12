import math
import torch
import torch.nn as nn
from models_ansatz.utils import kron_mat, RY, RZ, cnot_unitary, cry_unitary, I, apply_cnot, apply_cry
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

class VthetaXY(nn.Module):
    """XY ansatz layer: CNOT-CRY-CNOT pairs coupling input↔weight registers.
    
    Implements exp[-θ_j/2 (X_{A_j} Y_{B_j} - Y_{A_j} X_{B_j})] for each pair.
    
    Parameters:
      theta_init: tensor or str ('random', 'zero', 'pi/4')
                  'pi/4' → cos(2θ)=0, zeroes the 2Re cross term
                  'zero' → identity (match bare SWAP-test)
    """

    def __init__(self, n_qubits, theta_init=None, trainable_theta=True):
        super().__init__()
        self.n_qubits = n_qubits
        self.half = n_qubits // 2
        self.P = self.half

        if theta_init is None or isinstance(theta_init, str):
            theta_init = self._default_init(theta_init or 'random')
        else:
            theta_init = torch.as_tensor(theta_init).clone().detach().to(dtype=torch.float64)

        self.theta = nn.Parameter(theta_init, requires_grad=trainable_theta)

        self.register_buffer("cnot_structure", torch.empty(0, dtype=torch.cdouble), persistent=False)
        self.register_buffer("unitary", torch.empty(0, dtype=torch.cdouble), persistent=False)
        self.register_load_state_dict_post_hook(lambda module, _incompatible: module._after_load())

        if not trainable_theta:
            self._build_static()

    def _default_init(self, strategy):
        if strategy == 'pi/4':
            return torch.full((self.P,), math.pi / 4, dtype=torch.float64)
        elif strategy == 'zero':
            return torch.zeros(self.P, dtype=torch.float64)
        else:  # 'random'
            return torch.randn(self.P, dtype=torch.float64)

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
            return torch.matmul(state, U.T)
        cnot_pairs, _ = self._cnot_gates()
        for idx, (control, target) in enumerate(cnot_pairs):
            state = apply_cnot(state, control, target, self.n_qubits)
            state = apply_cry(state, 2.0 * self.theta[idx], target, control, self.n_qubits)
            state = apply_cnot(state, control, target, self.n_qubits)
        return state

    def get_expectation(self, state, O_torch):
        psi = self.forward(state)
        return torch.real(torch.vdot(psi, O_torch @ psi))


class VthetaZ(nn.Module):
    """Diagonal Z+ZZ ansatz layer (IQP-style).
    
    Applies RZ on all qubits + ZZ interactions (within A, within B, cross A↔B).
    Uses fused phase-kick optimization for efficient statevector simulation.
    
    Parameters:
      theta_init: tensor or str ('random', 'zero')
                  'zero' → identity diagonal layer
    """

    def __init__(self, n_qubits, theta_init=None, trainable_theta=True, include_within=True):
        super().__init__()
        self.n_qubits = n_qubits
        self.half = n_qubits // 2
        self.include_within = include_within

        # Parameter counts
        self.n_z = n_qubits
        self.n_zz_a = max(0, self.half - 1) if include_within else 0
        self.n_zz_b = max(0, n_qubits - self.half - 1) if include_within else 0
        self.n_zz_cross = min(self.half, n_qubits - self.half)
        self.P = self.n_z + self.n_zz_a + self.n_zz_b + self.n_zz_cross

        if theta_init is None or isinstance(theta_init, str):
            theta_init = self._default_init(theta_init or 'random')
        else:
            theta_init = torch.as_tensor(theta_init).clone().detach().to(dtype=torch.float64)

        self.theta = nn.Parameter(theta_init, requires_grad=trainable_theta)

        self.register_buffer("unitary", torch.empty(0, dtype=torch.cdouble), persistent=False)
        self.register_load_state_dict_post_hook(lambda module, _incompatible: module._after_load())

        if not trainable_theta:
            self._build_static()

    def _default_init(self, strategy):
        if strategy == 'zero':
            return torch.zeros(self.P, dtype=torch.float64)
        else:  # 'random'
            return torch.randn(self.P, dtype=torch.float64)

    def _reset_cached(self):
        self.unitary = torch.empty(0, dtype=torch.cdouble, device=self.theta.device)

    def _build_static(self):
        self.unitary = self.get_unitary().detach()

    def _after_load(self):
        self._reset_cached()
        if not self.theta.requires_grad:
            self._build_static()

    def _split_params(self):
        idx = 0
        theta_z = self.theta[idx:idx+self.n_z]; idx += self.n_z
        theta_zz_a = self.theta[idx:idx+self.n_zz_a]; idx += self.n_zz_a
        theta_zz_b = self.theta[idx:idx+self.n_zz_b]; idx += self.n_zz_b
        theta_zz_cross = self.theta[idx:idx+self.n_zz_cross]
        return theta_z, theta_zz_a, theta_zz_b, theta_zz_cross

    def _compute_diagonal_phases(self):
        """Compute fused diagonal phase vector for all Z/ZZ layers."""
        device = self.theta.device
        n = self.n_qubits
        half = self.half
        dim = 2 ** n

        theta_z, theta_zz_a, theta_zz_b, theta_zz_cross = self._split_params()

        indices = torch.arange(dim, device=device, dtype=torch.int64)
        bits = ((indices.unsqueeze(1) >> torch.arange(n, device=device, dtype=torch.int64)) & 1).to(torch.float64)
        z_eigenvalues = 1.0 - 2.0 * bits  # (dim, n)

        total_phase = torch.zeros(dim, dtype=torch.float64, device=device)

        # Z layer
        total_phase = total_phase - 0.5 * (z_eigenvalues * theta_z.unsqueeze(0)).sum(dim=1)

        # ZZ within A
        if self.n_zz_a > 0:
            pairs_a = torch.stack([torch.arange(self.n_zz_a, device=device), torch.arange(1, self.n_zz_a + 1, device=device)], dim=1)
            zz_products_a = z_eigenvalues[:, pairs_a[:, 0]] * z_eigenvalues[:, pairs_a[:, 1]]  # (dim, n_zz_a)
            total_phase = total_phase - 0.5 * zz_products_a @ theta_zz_a
        # ZZ within B
        if self.n_zz_b > 0:
            pairs_b = torch.stack([torch.arange(half, half + self.n_zz_b, device=device),
                                   torch.arange(half + 1, half + 1 + self.n_zz_b, device=device)], dim=1)
            zz_products_b = z_eigenvalues[:, pairs_b[:, 0]] * z_eigenvalues[:, pairs_b[:, 1]]
            total_phase = total_phase - 0.5 * zz_products_b @ theta_zz_b
        # ZZ cross
        if self.n_zz_cross > 0:
            pairs_cross = torch.stack([torch.arange(self.n_zz_cross, device=device),
                                       torch.arange(half, half + self.n_zz_cross, device=device)], dim=1)
            zz_products_cross = z_eigenvalues[:, pairs_cross[:, 0]] * z_eigenvalues[:, pairs_cross[:, 1]]
            total_phase = total_phase - 0.5 * zz_products_cross @ theta_zz_cross

        return torch.exp(1j * total_phase.to(torch.float64)).to(torch.cdouble)

    def get_unitary(self):
        """Full diagonal unitary matrix (for testing)."""
        phases = self._compute_diagonal_phases()
        return torch.diag(phases)

    def forward(self, state):
        """Optimized element-wise phase kick on statevector."""
        if not self.theta.requires_grad:
            U = self.unitary
            return torch.matmul(state, U.T)
        phases = self._compute_diagonal_phases()
        return state * phases.unsqueeze(0) if state.dim() == 2 else state * phases

    def get_expectation(self, state, O_torch):
        psi = self.forward(state)
        return torch.real(torch.vdot(psi, O_torch @ psi))


class VthetaIQP(nn.Module):
    """Backward-compatible wrapper: VthetaXY followed by VthetaZ.
    
    For new code, prefer using VthetaXY and VthetaZ directly in ansatz_list.
    """

    def __init__(self, n_qubits, theta_init=None, trainable_theta=True):
        super().__init__()
        self.n_qubits = n_qubits
        self.xy = VthetaXY(n_qubits, theta_init=None, trainable_theta=trainable_theta)
        self.z = VthetaZ(n_qubits, theta_init=None, trainable_theta=trainable_theta)
        self.P = self.xy.P + self.z.P

        # If explicit theta_init tensor provided, split and assign
        if theta_init is not None:
            theta_init = torch.as_tensor(theta_init).clone().detach().to(dtype=torch.float64)
            self.xy.theta = nn.Parameter(theta_init[:self.xy.P], requires_grad=trainable_theta)
            self.z.theta = nn.Parameter(theta_init[self.xy.P:], requires_grad=trainable_theta)
            if not trainable_theta:
                self.xy._build_static()
                self.z._build_static()

        # Expose concatenated theta for backward compat (read-only view)
        self._update_theta_view()

    def _update_theta_view(self):
        """Lazy property returning concatenated XY+Z parameters."""
        pass

    @property
    def theta(self):
        return torch.cat([self.xy.theta, self.z.theta])

    def get_unitary(self):
        U_xy = self.xy.get_unitary()
        U_z = self.z.get_unitary()
        return U_z @ U_xy

    def forward(self, state):
        state = self.xy(state)
        state = self.z(state)
        return state

    def get_expectation(self, state, O_torch):
        psi = self.forward(state)
        return torch.real(torch.vdot(psi, O_torch @ psi))


class IntraRegZZ(nn.Module):
    def __init__(self, reg_dim, theta_init=None, trainable_theta=True, topology='all2all', include_single_z=False):
        super().__init__()
        self.reg_dim = reg_dim
        self.topology = topology
        self.include_single_z = include_single_z
        self._build_pairs()
        self.P = len(self._pairs) + (reg_dim if include_single_z else 0)
        if theta_init is None or isinstance(theta_init, str):
            theta_init = torch.randn(self.P, dtype=torch.float64) if theta_init != 'zero' else torch.zeros(self.P, dtype=torch.float64)
        else:
            theta_init = torch.as_tensor(theta_init).clone().detach().to(dtype=torch.float64)
        self.theta = nn.Parameter(theta_init, requires_grad=trainable_theta)

    def _build_pairs(self):
        pairs = []
        if self.topology == 'all2all':
            for i in range(self.reg_dim):
                for j in range(i + 1, self.reg_dim):
                    pairs.append((i, j))
        elif self.topology == 'linear':
            for i in range(self.reg_dim - 1):
                pairs.append((i, i + 1))
        elif self.topology == 'ring':
            for i in range(self.reg_dim):
                pairs.append((i, (i + 1) % self.reg_dim))
        else:
            raise ValueError(f"Unknown topology: {self.topology}")
        self._pairs = pairs

    def _compute_diagonal_phases(self):
        device = self.theta.device
        dim = 2 ** self.reg_dim
        indices = torch.arange(dim, device=device, dtype=torch.int64)
        bits = ((indices.unsqueeze(1) >> torch.arange(self.reg_dim, device=device, dtype=torch.int64)) & 1).to(torch.float64)
        z_eigenvalues = 1.0 - 2.0 * bits
        total_phase = torch.zeros(dim, dtype=torch.float64, device=device)
        if self.include_single_z:
            theta_z = self.theta[:self.reg_dim]
            total_phase = total_phase - 0.5 * (z_eigenvalues * theta_z.unsqueeze(0)).sum(dim=1)
        offset = self.reg_dim if self.include_single_z else 0
        for idx, (i, j) in enumerate(self._pairs):
            zz_prod = z_eigenvalues[:, i] * z_eigenvalues[:, j]
            total_phase = total_phase - 0.5 * zz_prod * self.theta[idx + offset]
        return torch.exp(1j * total_phase).to(torch.cdouble)

    def forward(self, state):
        phases = self._compute_diagonal_phases()
        if state.dim() == 1:
            return phases * state
        return phases.unsqueeze(0) * state


class IntraRegXY(nn.Module):
    def __init__(self, reg_dim, theta_init=None, trainable_theta=True, topology='all2all'):
        super().__init__()
        self.reg_dim = reg_dim
        self.topology = topology
        self._build_pairs()
        self.P = len(self._pairs)
        if theta_init is None or isinstance(theta_init, str):
            theta_init = torch.randn(self.P, dtype=torch.float64) if theta_init != 'zero' else torch.zeros(self.P, dtype=torch.float64)
        else:
            theta_init = torch.as_tensor(theta_init).clone().detach().to(dtype=torch.float64)
        self.theta = nn.Parameter(theta_init, requires_grad=trainable_theta)

    def _build_pairs(self):
        pairs = []
        if self.topology == 'all2all':
            for i in range(self.reg_dim):
                for j in range(i + 1, self.reg_dim):
                    pairs.append((i, j))
        elif self.topology == 'linear':
            for i in range(self.reg_dim - 1):
                pairs.append((i, i + 1))
        elif self.topology == 'ring':
            for i in range(self.reg_dim):
                pairs.append((i, (i + 1) % self.reg_dim))
        else:
            raise ValueError(f"Unknown topology: {self.topology}")
        self._pairs = pairs

    def get_unitary(self):
        device = self.theta.device
        dim = 2 ** self.reg_dim
        U = torch.eye(dim, dtype=torch.cdouble, device=device)
        for idx, (c, t) in enumerate(self._pairs):
            U_cnot = cnot_unitary(c, t, self.reg_dim, device=device)
            U_cry = cry_unitary(2.0 * self.theta[idx], t, c, self.reg_dim, device=device)
            U = U_cnot @ U_cry @ U_cnot @ U
        return U

    def forward(self, state):
        U = self.get_unitary()
        if state.dim() == 1:
            return U.T.conj() @ state
        return torch.matmul(state, U.T.conj())
