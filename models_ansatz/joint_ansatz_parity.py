import torch
from torch import nn
import math
from models_ansatz.utils import amplitude_encoding_register, phase_encoding_register, kron_vec
from models_ansatz.encoding_unitary_pytorch import ZFeatureMap_unitary, ZZFeatureMap_unitary
from models_ansatz.cache import get_zero_state, get_parity_signs
from models_ansatz.ansatz_factory import build_ansatz_list, build_ansatz_modules

# ── Parity-based variants (no ancilla, no SWAP-test) ────────────────────────


class JointAnsatzModule_Parity(nn.Module):
    """
    Parity-measurement version of JointAnsatzModule.
    
    Instead of a swap test with an ancilla, measures the parity (even/odd
    number of 1s) of the joint register after applying the ansatz chain.
    
    P(even) = sum of |amplitude|^2 for all basis states with even popcount.
    No ancilla qubit is used, so n_qubits = 2 * register_size.
    """
    def __init__(self, d, bias=True, ansatz='EfficientSU2', ansatz_list=None, reps=1,
                 noise=False, shots=8192, weight_init=None, trainable_weights=True,
                 theta_init=None, trainable_theta=True, encoding='amplitude', **kwargs):
        super().__init__()
        self.d = d
        self.bias = bias
        # No ancilla qubit
        self.n_qubits = 2 * (math.ceil(math.log2(d + 1 if bias else d)) if encoding == 'amplitude' else (d + 1 if bias else d))
        self.noise = noise
        self.shots = shots
        self.encoding = encoding
        if weight_init is None:
            weight_init = torch.randn(d + 1 if bias else d, dtype=torch.float64)
        self.weight = nn.Parameter(weight_init, requires_grad=trainable_weights)

        # Build ansatz list (ansatz acts on ALL qubits, no ancilla)
        specs = build_ansatz_list(ansatz=ansatz, ansatz_list=ansatz_list, reps=reps, **kwargs)
        self.U_ansatzes = build_ansatz_modules(specs, self.n_qubits, theta_init=theta_init, trainable_theta=trainable_theta)

    def get_data_vector(self, data, encoding='amplitude'):
        if data.dim() == 1:
            data = data.unsqueeze(0)
        batch_size, d = data.shape
        if encoding == 'amplitude':
            psi_data = amplitude_encoding_register(data)
        elif encoding == 'phase':
            psi_data = phase_encoding_register(data)
        elif encoding == 'Z':
            psi_data = ZFeatureMap_unitary(data) @ get_zero_state(d, device=data.device)
        elif encoding == 'ZZ':
            psi_data = ZZFeatureMap_unitary(data) @ get_zero_state(d, device=data.device)
        else:
            raise ValueError("Unknown encoding type.")
        return psi_data

    def forward(self, x):
        return self.forward_encoded(self.encode_x(x))

    def encode_x(self, x):
        batch_size = x.shape[0]
        x_bias = torch.cat([x, torch.ones((batch_size, 1), device=x.device, dtype=x.dtype)], dim=1) if self.bias else x
        return self.get_data_vector(x_bias, encoding=self.encoding)

    def _sample_indices(self, probs):
        """Deprecated: use binomial on p_even instead for efficiency."""
        probs = probs.clamp_min(0)
        probs = probs / probs.sum(dim=1, keepdim=True)
        return torch.multinomial(probs, self.shots, replacement=True)

    def forward_encoded(self, psi_x):
        batch_size = psi_x.shape[0]
        device = psi_x.device
        psi_w = self.get_data_vector(self.weight, encoding=self.encoding)
        psi_w = psi_w.repeat(batch_size, 1)
        psi_in = kron_vec([psi_x, psi_w])
        # Apply ansatz chain
        psi_out = psi_in
        for u in self.U_ansatzes:
            psi_out = u(psi_out)
        # Parity measurement: P(even) = sum_{i: popcount(i) even} |psi[i]|^2
        probs = torch.abs(psi_out) ** 2
        parities = get_parity_signs(self.n_qubits, device=device, dtype=probs.dtype)
        p = torch.sum(probs * parities, dim=1)
        # Convert from <Z^n> to P(even): P(even) = (1 + <Z^n>) / 2
        p_even = (1.0 + p) / 2.0

        if self.noise:
            # Optimized shot noise: binomial on the success probability (measuring parity is a Bernoulli trial)
            counts = torch.ones((batch_size,), device=device, dtype=torch.float64) * self.shots
            p_even_sampled = torch.binomial(counts, p_even) / self.shots
            p_even = p_even + (p_even_sampled - p_even).detach()

        return p_even


class JointAnsatzk_Parity(nn.Module):
    """
    Product of k JointAnsatzModule_Parity modules in parallel.
    """
    def __init__(self, k, separate=False, noise=False, shots=8192, **kwargs):
        super().__init__()
        self.k = k
        self.separate = separate
        self.noise = noise
        self.shots = shots
        self.joint_ansatz_modules = nn.ModuleList([JointAnsatzModule_Parity(noise=False, **kwargs) for i in range(k)])

    def forward(self, x):
        return self.forward_encoded(self.encode_x(x))

    def encode_x(self, x):
        return self.joint_ansatz_modules[0].encode_x(x)

    def forward_encoded(self, psi_x):
        batch_size = psi_x.shape[0]
        p_even_list = []
        for i in range(self.k):
            p_i = self.joint_ansatz_modules[i].forward_encoded(psi_x)
            p_even_list.append(p_i)
        p_even_all = torch.stack(p_even_list, dim=0)  # (k, batch_size)
        
        # Consistent with SWAP-test: compute probability of the overall parity being even
        # P(global even) = (1 + prod(2*p_even_i - 1)) / 2
        p0_global = (1 + torch.prod(2 * p_even_all - 1, dim=0)) / 2

        if self.noise:
            if self.separate:
                # Share shots among k experiments, estimate global parity
                counts = torch.ones((self.k, batch_size), dtype=torch.float64, device=p_even_all.device) * (self.shots // self.k)
                p_even_all_sampled = torch.binomial(counts, p_even_all) / (self.shots // self.k)
                p0_sampled = (1 + torch.prod(2 * p_even_all_sampled - 1, dim=0)) / 2
                p0_global += (p0_sampled - p0_global).detach()
            else:
                # One experiment for global parity bit
                counts = torch.ones((batch_size,), dtype=torch.float64, device=p0_global.device) * self.shots
                p0_sampled = torch.binomial(counts, p0_global) / self.shots
                p0_global += (p0_sampled - p0_global).detach()
        return p0_global
