import torch
from models_ansatz.utils import kron_mat, H, I, P, cnot_unitary

def ZFeatureMap_unitary(phases, reps=1, alpha=2.0):
    if phases.dim() == 1:
        phases = phases.unsqueeze(0)
    batch_size, n_qubits = phases.shape
    dim = 2 ** n_qubits
    device = phases.device
    U_batch = torch.eye(dim, dtype=torch.cdouble, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
    for b in range(batch_size):
        U = torch.eye(dim, dtype=torch.cdouble, device=device)
        for _ in range(reps):
            U_h = kron_mat([H(device=device) for _ in range(n_qubits)])
            U = U_h @ U
            for q in range(n_qubits):
                phi = phases[b, q].to(dtype=torch.float64)
                angle = phi * float(alpha)
                Uq = kron_mat([P(angle, device=device) if i == q else I(device=device) for i in range(n_qubits)])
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
    for b in range(batch_size):
        U = torch.eye(dim, dtype=torch.cdouble, device=device)
        for _ in range(reps):
            U_h = kron_mat([H(device=device) for _ in range(n_qubits)])
            U = U_h @ U
            for q in range(n_qubits):
                phi = phases[b, q].to(dtype=torch.float64)
                angle = phi * float(alpha)
                Uq = kron_mat([P(angle, device=device) if i == q else I(device=device) for i in range(n_qubits)])
                U = Uq @ U
            for i in range(n_qubits):
                for j in range(i+1, n_qubits):
                    U_cnot1 = cnot_unitary(i, j, n_qubits, device=device)
                    xi = phases[b, i].to(dtype=torch.float64)
                    xj = phases[b, j].to(dtype=torch.float64)
                    phi_pair = (torch.pi - xi) * (torch.pi - xj)
                    angle = phi_pair * float(alpha)
                    U_rz = kron_mat([P(angle, device=device) if q == j else I(device=device) for q in range(n_qubits)])
                    U_cnot2 = cnot_unitary(i, j, n_qubits, device=device)
                    U = U_cnot2 @ U_rz @ U_cnot1 @ U
        U_batch[b] = U
    return U_batch
