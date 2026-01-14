import torch
import math
from models_ansatz.utils import kron_mat, H, I, P, cnot_unitary

def ZFeatureMap_unitary(phases, reps=1, alpha=2.0):
    if phases.dim() == 1:
        phases = phases.unsqueeze(0)
    batch_size, n_qubits = phases.shape
    dim = 2 ** n_qubits
    U_batch = torch.eye(dim, dtype=torch.cdouble).unsqueeze(0).repeat(batch_size,1,1)
    for b in range(batch_size):
        U = torch.eye(dim, dtype=torch.cdouble)
        for _ in range(reps):
            U_h = kron_mat([H() for _ in range(n_qubits)])
            U = U_h @ U
            for q in range(n_qubits):
                phi = float(phases[b, q].item())
                angle = alpha * phi
                Uq = kron_mat([P(angle) if i == q else I() for i in range(n_qubits)])
                U = Uq @ U
        U_batch[b] = U
    return U_batch

def ZZFeatureMap_unitary(phases, reps=1, alpha=2.0):
    if phases.dim() == 1:
        phases = phases.unsqueeze(0)
    batch_size, n_qubits = phases.shape
    dim = 2 ** n_qubits
    U_batch = torch.eye(dim, dtype=torch.cdouble).unsqueeze(0).repeat(batch_size,1,1)
    for b in range(batch_size):
        U = torch.eye(dim, dtype=torch.cdouble)
        for _ in range(reps):
            U_h = kron_mat([H() for _ in range(n_qubits)])
            U = U_h @ U
            for q in range(n_qubits):
                phi = float(phases[b, q].item())
                angle = alpha * phi
                Uq = kron_mat([P(angle) if i == q else I() for i in range(n_qubits)])
                U = Uq @ U
            for i in range(n_qubits):
                for j in range(i+1, n_qubits):
                    U_cnot1 = cnot_unitary(i, j, n_qubits)
                    xi = float(phases[b, i].item())
                    xj = float(phases[b, j].item())
                    phi_pair = (math.pi - xi) * (math.pi - xj)
                    angle = alpha * phi_pair
                    U_rz = kron_mat([P(angle) if q == j else I() for q in range(n_qubits)])
                    U_cnot2 = cnot_unitary(i, j, n_qubits)
                    U = U_cnot2 @ U_rz @ U_cnot1 @ U
        U_batch[b] = U
    return U_batch
