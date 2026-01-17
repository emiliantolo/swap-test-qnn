import torch
from torch import nn
import math
from models_ansatz.utils import amplitude_encoding_register, phase_encoding_register
from models_ansatz.ansatz_unitary_pytorch import PyTorchEfficientSU2, PyTorchRealAmplitudes
from models_ansatz.encoding_unitary_pytorch import ZFeatureMap_unitary, ZZFeatureMap_unitary
from models_ansatz.cache import get_zero_state, get_parity_signs

class VariationalAnsatz(nn.Module):
    """
    Module that implements:
    - data encoding of input data vector x into a quantum state
    - applies ansatz unitary to the register
    - measures all qubits to get expectation value of Z^{n}
    """
    def __init__(self, d, bias=True, ansatz='EfficientSU2', reps=1, data_reps=1, noise=False, shots=8192, theta_init=None, encoding='amplitude', output='parity', **kwargs):
        super().__init__()
        self.d = d
        self.bias = bias
        self.n_qubits = math.ceil(math.log2(d + 1 if bias else d)) if encoding == 'amplitude' else (d + 1 if bias else d)
        self.reps = reps
        self.data_reps = data_reps
        self.noise = noise
        self.shots = shots
        self.encoding = encoding
        self.output = output
        self.alpha = nn.Parameter(torch.randn(1, dtype=torch.float64))
        self.beta = nn.Parameter(torch.randn(1, dtype=torch.float64))
        if ansatz == 'EfficientSU2':
            if theta_init is None:
                theta_init = torch.randn(2 * self.n_qubits * (self.reps + 1), dtype=torch.float64)
            self.U_ansatz = PyTorchEfficientSU2(self.n_qubits, self.reps, theta_init=theta_init, trainable_theta=True)
        elif ansatz == 'RealAmplitudes':
            if theta_init is None:
                theta_init = torch.randn(self.n_qubits * (self.reps + 1), dtype=torch.float64)
            self.U_ansatz = PyTorchRealAmplitudes(self.n_qubits, self.reps, theta_init=theta_init, trainable_theta=True)
        else:
            raise ValueError("Unknown ansatz type.")

    def get_data_vector(self, data, encoding='amplitude', data_reps=1):
        if data.dim() == 1:
            data = data.unsqueeze(0)
        batch_size, d = data.shape
        if encoding == 'amplitude':
            psi_data = amplitude_encoding_register(data)
        elif encoding == 'phase':
            psi_data = phase_encoding_register(data)
        elif encoding == 'Z':
            psi_data = ZFeatureMap_unitary(data, reps=data_reps) @ get_zero_state(d, device=data.device)
        elif encoding == 'ZZ':
            psi_data = ZZFeatureMap_unitary(data, reps=data_reps) @ get_zero_state(d, device=data.device)
        else:
            raise ValueError("Unknown encoding type.")
        return psi_data
    
    def get_counts(self, probs):
        probs = probs.clamp_min(0)
        probs = probs / probs.sum(dim=1, keepdim=True)
        batch_size, dim = probs.shape
        # Sample indices in parallel for each batch element
        idx = torch.multinomial(probs, self.shots, replacement=True)  # (batch_size, shots)
        # Build counts
        counts = torch.zeros((batch_size, dim), device=probs.device, dtype=probs.dtype)
        counts.scatter_add_(1, idx, torch.ones_like(idx, dtype=probs.dtype))
        return counts

    def _sample_indices(self, probs):
        probs = probs.clamp_min(0)
        probs = probs / probs.sum(dim=1, keepdim=True)
        return torch.multinomial(probs, self.shots, replacement=True)

    def output_measurement(self, psi):
        if self.output == 'parity':
            probs = torch.abs(psi)**2
            parities = get_parity_signs(self.n_qubits, device=psi.device, dtype=probs.dtype)
            if self.noise:
                idx = self._sample_indices(probs)
                p_noisy = parities[idx].mean(dim=1)
                p = torch.sum(probs * parities, dim=1)
                p = p + (p_noisy - p).detach()
            else:
                p = torch.sum(probs * parities, dim=1)
        elif self.output == 'zeros':
            if self.noise:
                probs = torch.abs(psi)**2
                idx = self._sample_indices(probs)
                p_noisy = (idx == 0).to(dtype=probs.dtype).mean(dim=1)
                p = torch.abs(psi[:, 0])**2
                p = p + (p_noisy - p).detach()
            else:
                p = torch.abs(psi[:, 0])**2
        else:
            raise ValueError("Unknown output measurement type.")
        return p

    def forward(self, x):
        return self.forward_encoded(self.encode_x(x))

    def encode_x(self, x):
        batch_size = x.shape[0]
        x_bias = torch.cat([x, torch.ones((batch_size, 1), device=x.device, dtype=x.dtype)], dim=1) if self.bias else x
        return self.get_data_vector(x_bias, encoding=self.encoding, data_reps=self.data_reps)

    def forward_encoded(self, psi_x):
        psi_out = self.U_ansatz(psi_x)
        return self.alpha * self.output_measurement(psi_out) + self.beta
