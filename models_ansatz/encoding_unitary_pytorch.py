import torch
from models_ansatz.utils import kron_mat, I, P
from models_ansatz.cache import get_h_kron, get_cnot


def _z_phase_vector(phases, alpha=2.0):
    """Compute diagonal phase vector for Z feature map (all qubits, one rep).
    
    Each qubit q contributes exp(i * alpha * phase_q * z_q) where z_q = 0 or 1.
    Returns complex vector of length 2^n for each batch element.
    """
    if phases.dim() == 1:
        phases = phases.unsqueeze(0)
    batch_size, n_qubits = phases.shape
    dim = 2 ** n_qubits
    device = phases.device
    
    indices = torch.arange(dim, device=device, dtype=torch.int64)
    # bits[i, q] = bit q of basis state i  (shape: dim x n_qubits)
    bits = ((indices.unsqueeze(1) >> torch.arange(n_qubits, device=device, dtype=torch.int64)) & 1).to(phases.dtype)
    
    # P(angle) gate applies phase exp(i*angle) to |1⟩, identity to |0⟩
    # Total phase for state i = sum_q (bit_q * alpha * phase_q)
    # phases: (batch, n_qubits), bits: (dim, n_qubits)
    # total_angle: (batch, dim)
    total_angle = (phases * alpha).to(torch.float64) @ bits.to(torch.float64).T  # (batch, dim)
    return torch.exp(1j * total_angle).to(torch.cdouble)


def _zz_phase_vector(phases, alpha=2.0):
    """Compute diagonal phase vector for ZZ interactions (one rep).
    
    For each pair (i, j) where i < j:
      phase_contribution = alpha * (pi - x_i) * (pi - x_j) for |1_i 1_j⟩ states
    
    The CNOT-P(angle)-CNOT structure on (i,j) applies phase = angle * (bit_i XOR bit_j)
    Wait, more precisely: the ZZ feature map applies exp(i * angle * bit_j_effective)
    where bit_j_effective = bit_j XOR bit_i (due to CNOT).
    Actually, the full effect is: phase = angle * (bit_i XOR bit_j).
    """
    if phases.dim() == 1:
        phases = phases.unsqueeze(0)
    batch_size, n_qubits = phases.shape
    dim = 2 ** n_qubits
    device = phases.device
    
    indices = torch.arange(dim, device=device, dtype=torch.int64)
    bits = ((indices.unsqueeze(1) >> torch.arange(n_qubits, device=device, dtype=torch.int64)) & 1).to(torch.float64)
    
    total_angle = torch.zeros((batch_size, dim), dtype=torch.float64, device=device)
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            xi = phases[:, i].to(torch.float64)  # (batch,)
            xj = phases[:, j].to(torch.float64)  # (batch,)
            phi_pair = (torch.pi - xi) * (torch.pi - xj)  # (batch,)
            angle = phi_pair * alpha  # (batch,)
            # CNOT(i,j) flips bit_j when bit_i=1, so P on bit_j after CNOT
            # applies phase when (bit_i XOR bit_j) = 1, i.e. bits differ
            xor_bits = (bits[:, i] != bits[:, j]).to(torch.float64)  # (dim,)
            total_angle = total_angle + angle.unsqueeze(1) * xor_bits.unsqueeze(0)
    
    return torch.exp(1j * total_angle).to(torch.cdouble)


def ZFeatureMap_unitary(phases, reps=1, alpha=2.0):
    if phases.dim() == 1:
        phases = phases.unsqueeze(0)
    batch_size, n_qubits = phases.shape
    dim = 2 ** n_qubits
    device = phases.device
    U_batch = torch.eye(dim, dtype=torch.cdouble, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
    U_h = get_h_kron(n_qubits, device)
    
    # Precompute Z phase vector (same for all reps since phases don't change)
    z_phases = _z_phase_vector(phases, alpha=alpha)  # (batch, dim)
    
    for b in range(batch_size):
        U = torch.eye(dim, dtype=torch.cdouble, device=device)
        for _ in range(reps):
            U = U_h @ U
            # Apply Z phases as diagonal: diag(z_phases[b]) @ U
            U = z_phases[b].unsqueeze(1) * U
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
    
    # Precompute phase vectors
    z_phases = _z_phase_vector(phases, alpha=alpha)  # (batch, dim)
    zz_phases = _zz_phase_vector(phases, alpha=alpha)  # (batch, dim)
    # Fuse Z and ZZ into one diagonal
    fused_phases = z_phases * zz_phases  # (batch, dim)
    
    for b in range(batch_size):
        U = torch.eye(dim, dtype=torch.cdouble, device=device)
        for _ in range(reps):
            U = U_h @ U
            # Apply fused Z+ZZ phases as diagonal
            U = fused_phases[b].unsqueeze(1) * U
        U_batch[b] = U
    return U_batch
