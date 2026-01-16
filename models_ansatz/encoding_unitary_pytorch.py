import torch
from models_ansatz.utils import kron_mat, I, P
from models_ansatz.cache import get_h_kron, get_cnot

def ZFeatureMap_unitary(phases, reps=1, alpha=2.0):
    if phases.dim() == 1:
        phases = phases.unsqueeze(0)
    batch_size, n_qubits = phases.shape
    dim = 2 ** n_qubits
    device = phases.device
    U_batch = torch.eye(dim, dtype=torch.cdouble, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
    U_h = get_h_kron(n_qubits, device)
    for b in range(batch_size):
        U = torch.eye(dim, dtype=torch.cdouble, device=device)
        for _ in range(reps):
            U = U_h @ U
            for q in range(n_qubits):
                phi = phases[b, q].to(dtype=torch.float64)
                angle = phi * float(alpha)
                Uq = kron_mat([P(angle) if i == q else I(device=device) for i in range(n_qubits)])
                U = Uq @ U
        U_batch[b] = U
    return U_batch

def ZZFeatureMap_unitary(phases, reps=1, alpha=2.0):
    if phases.dim() == 1:
        phases = phases.unsqueeze(0)
    batch_size, n_qubits = phases.shape
    dim = 2 ** n_qubits
    device = phases.device
    U_batch = torch.eye(dim, dtype=torch.cdouble, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
    U_h = get_h_kron(n_qubits, device)
    for b in range(batch_size):
        U = torch.eye(dim, dtype=torch.cdouble, device=device)
        for _ in range(reps):
            U = U_h @ U
            for q in range(n_qubits):
                phi = phases[b, q].to(dtype=torch.float64)
                angle = phi * float(alpha)
                Uq = kron_mat([P(angle) if i == q else I(device=device) for i in range(n_qubits)])
                U = Uq @ U
            for i in range(n_qubits):
                for j in range(i+1, n_qubits):
                    U_cnot1 = get_cnot(i, j, n_qubits, device)
                    xi = phases[b, i].to(dtype=torch.float64)
                    xj = phases[b, j].to(dtype=torch.float64)
                    phi_pair = (torch.pi - xi) * (torch.pi - xj)
                    angle = phi_pair * float(alpha)
                    U_rz = kron_mat([P(angle) if q == j else I(device=device) for q in range(n_qubits)])
                    U_cnot2 = U_cnot1
                    U = U_cnot2 @ U_rz @ U_cnot1 @ U
        U_batch[b] = U
    return U_batch
