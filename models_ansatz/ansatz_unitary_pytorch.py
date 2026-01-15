import torch
import torch.nn as nn
from models_ansatz.utils import kron_mat, RY, RZ, cnot_unitary

def full_entanglement(n_qubits):
    U = torch.eye(2 ** n_qubits, dtype=torch.cdouble)
    for c in range(n_qubits):
        for t in range(c + 1, n_qubits):
            U = cnot_unitary(c, t, n_qubits) @ U
    return U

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

    def _rotation_layer_from_block(self, block):
        n = self.n_qubits
        RYs = block[:n]
        RZs = block[n:2*n]
        single_ops = []
        for q in range(n):
            single_ops.append(RZ(RZs[q]) @ RY(RYs[q]))
        return kron_mat(single_ops)

    def get_unitary(self):
        theta = self.theta
        n = self.n_qubits
        idx = 0
        U_total = torch.eye(2 ** n, dtype=torch.cdouble)

        # initial rotation block
        block = theta[idx: idx + 2 * n]; idx += 2 * n
        U_init = self._rotation_layer_from_block(block)
        U_total = U_init @ U_total

        # reps
        U_ent = full_entanglement(n)
        for _ in range(self.reps):
            block = theta[idx: idx + 2 * n]; idx += 2 * n
            U_rot = self._rotation_layer_from_block(block)
            U_total = U_rot @ U_ent @ U_total

        return U_total

    def forward(self, state):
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

    def _rotation_layer_from_block(self, block):
        n = self.n_qubits
        RYs = block[:n]
        single_ops = []
        for q in range(n):
            single_ops.append(RY(RYs[q]))
        return kron_mat(single_ops)

    def get_unitary(self):
        theta = self.theta
        n = self.n_qubits
        idx = 0
        U_total = torch.eye(2 ** n, dtype=torch.cdouble)

        # initial rotation block
        block = theta[idx: idx + n]; idx += n
        U_init = self._rotation_layer_from_block(block)
        U_total = U_init @ U_total

        # reps
        U_ent = full_entanglement(n)
        for _ in range(self.reps):
            block = theta[idx: idx + n]; idx += n
            U_rot = self._rotation_layer_from_block(block)
            U_total = U_rot @ U_ent @ U_total

        return U_total

    def forward(self, state):
        U = self.get_unitary()
        return torch.matmul(state, U.T)

    def get_expectation(self, state, O_torch):
        psi = self.forward(state)
        return torch.real(torch.vdot(psi, O_torch @ psi))
