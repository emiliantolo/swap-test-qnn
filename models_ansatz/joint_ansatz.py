import torch
from torch import nn
import math
from models_ansatz.utils import amplitude_encoding_register, phase_encoding_register, kron_vec, p0_ancilla
from models_ansatz.ansatz_unitary_pytorch import PyTorchEfficientSU2, PyTorchRealAmplitudes, Vtheta, VthetaIQP
from models_ansatz.encoding_unitary_pytorch import ZFeatureMap_unitary, ZZFeatureMap_unitary
from models_ansatz.cache import get_swap_test_unitary, get_zero_state

class JointAnsatzModule(nn.Module):
    """
    Module that implements:
    - amplitude encoding of input data vector x and weight vector w into separate registers
    - applies ansatz unitary to the joint register (x and w)
    - applies swap-test using an ancilla qubit to compute overlap between x and w
    - measures ancilla qubit to get probability of being in |0> state
    """
    def __init__(self, d, bias=True, ansatz='EfficientSU2', reps=1, noise=False, shots=8192, weight_init=None, trainable_weights=True, theta_init=None, trainable_theta=True, encoding='amplitude', **kwargs):
        super().__init__()
        self.d = d
        self.bias = bias
        self.n_qubits = 1 + 2 * (math.ceil(math.log2(d + 1 if bias else d)) if encoding == 'amplitude' else (d + 1 if bias else d))
        self.reps = reps
        self.noise = noise
        self.shots = shots
        self.encoding = encoding
        if weight_init is None:
            weight_init = torch.randn(d + 1 if bias else d, dtype=torch.float64)
        self.weight = nn.Parameter(weight_init, requires_grad=trainable_weights)
        if ansatz == 'EfficientSU2':
            if theta_init is None:
                theta_init = torch.randn(2 * (self.n_qubits - 1) * (self.reps + 1), dtype=torch.float64)
            self.U_ansatz = PyTorchEfficientSU2(self.n_qubits - 1, self.reps, theta_init=theta_init, trainable_theta=trainable_theta)
        elif ansatz == 'RealAmplitudes':
            if theta_init is None:
                theta_init = torch.randn((self.n_qubits - 1) * (self.reps + 1), dtype=torch.float64)
            self.U_ansatz = PyTorchRealAmplitudes(self.n_qubits - 1, self.reps, theta_init=theta_init, trainable_theta=trainable_theta)
        elif ansatz == 'Vtheta':
            if theta_init is None:
                theta_init = torch.randn((self.n_qubits - 1) // 2, dtype=torch.float64)
            self.U_ansatz = Vtheta(self.n_qubits - 1, theta_init=theta_init, trainable_theta=trainable_theta)
        elif ansatz == 'VthetaIQP':
            if theta_init is None:
                # Calculate VthetaIQP parameter count
                n = self.n_qubits - 1
                half = (n - 1) // 2
                n_xy = half
                n_z = n
                n_zz_a = max(0, half - 1)
                n_zz_b = max(0, n - half - 1)
                n_zz_cross = min(half, n - half - 1) if n - half - 1 > 0 else 0
                n_params = n_xy + n_z + n_zz_a + n_zz_b + n_zz_cross
                theta_init = torch.randn(n_params, dtype=torch.float64)
            self.U_ansatz = VthetaIQP(self.n_qubits - 1, theta_init=theta_init, trainable_theta=trainable_theta)
        else:
            raise ValueError("Unknown ansatz type.")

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
    
    def forward_encoded(self, psi_x):
        batch_size, dim_reg = psi_x.shape[0], psi_x.shape[1]
        device = psi_x.device
        psi_w = self.get_data_vector(self.weight, encoding=self.encoding)
        psi_w = psi_w.repeat(batch_size, 1)
        psi_in = kron_vec([psi_x, psi_w])
        psi_out = self.U_ansatz(psi_in)
        # Explicit: SWAP-test via ancilla qubit
        # ancilla = torch.zeros((batch_size, 2), dtype=torch.cdouble, device=device)
        # ancilla[:, 0] = 1.0
        # psi_in_swap = kron_vec([ancilla, psi_out])
        # U_swaptest = get_swap_test_unitary(self.n_qubits, device=device)
        # psi_final = torch.matmul(psi_in_swap, U_swaptest.T)
        # p0 = p0_ancilla(psi_final)
        # Analytic: p0 = (1 + <psi|SWAP|psi>) / 2
        psi_mat = psi_out.view(batch_size, dim_reg, dim_reg)
        psi_swapped = psi_mat.transpose(1, 2).reshape(batch_size, -1)
        swap_expect = torch.sum(psi_out.conj() * psi_swapped, dim=1).real
        p0 = (1.0 + swap_expect) / 2.0
        if self.noise:
            counts = torch.ones((batch_size,), device=device, dtype=torch.float64) * self.shots
            p0_sampled = torch.binomial(counts, p0) / self.shots
            return p0 + (p0_sampled - p0).detach()
        else:
            return p0

class JointAnsatzk(nn.Module):
    """
    Module that implements k product JointAnsatzModule in parallel.
    """
    def __init__(self, k, separate=False, noise=False, shots=8192, **kwargs):
        super().__init__()
        self.k = k
        self.separate = separate
        self.noise = noise
        self.shots = shots
        self.joint_ansatz_modules = nn.ModuleList([JointAnsatzModule(noise=False, **kwargs) for i in range(k)])

    def forward(self, x):
        return self.forward_encoded(self.encode_x(x))

    def encode_x(self, x):
        return self.joint_ansatz_modules[0].encode_x(x)

    def forward_encoded(self, psi_x):
        batch_size = psi_x.shape[0]
        p0_list = []
        for i in range(self.k):
            p0_i = self.joint_ansatz_modules[i].forward_encoded(psi_x)  # (batch_size,)
            p0_list.append(p0_i)
        p0_all = torch.stack(p0_list, dim=0)  # (k, batch_size)
        p0_global = (1 + torch.prod(2 * p0_all - 1, dim=0)) / 2
        if self.noise:
            if self.separate:
                # if separate, construct p0_global
                counts = torch.ones((self.k, batch_size), dtype=torch.float64, device=p0_all.device) * (self.shots // self.k)
                p0_all_sampled = torch.binomial(counts, p0_all) / (self.shots // self.k)
                p0_sampled = (1 + torch.prod(2 * p0_all_sampled - 1, dim=0)) / 2
                p0_global += (p0_sampled - p0_global).detach()
            else:
                # if global, p0_global=(1+prod_i(2p0_i-1))/2
                counts = torch.ones((batch_size,), dtype=torch.float64, device=p0_global.device) * self.shots
                p0_sampled = torch.binomial(counts, p0_global) / self.shots
                p0_global += (p0_sampled - p0_global).detach()
        # return 2 * p0_global - 1  # return output in [-1,1]
        return p0_global

    def spread_loss(self, x, y):
        # encourage spread of weights across modules
        # penalize p0 close to 0.5
        # penalize out in [-1,1] close to zero
        out = self.forward(x)
        print(out.min(), out.max())
        loss = torch.mean((out - y) ** 2)
        return loss

class JointAnsatzNN(nn.Module):
    """
    Neural network using JointAnsatzModule as building block.
    TODO: vectorize over modules instead of looping.
    """
    def __init__(self, N, shots=8192, lambda_loss=1e-6, **kwargs):
        super().__init__()
        self.N = N
        self.lambda_loss = lambda_loss
        self.alpha = nn.Parameter(torch.randn(N, dtype=torch.float64))
        self.beta = nn.Parameter(torch.randn(1, dtype=torch.float64))
        self.joint_ansatz = nn.ModuleList([JointAnsatzk(shots=shots//N, **kwargs) for i in range(N)])

    def forward(self, x):
        return self.forward_encoded(self.encode_x(x))

    def encode_x(self, x):
        return self.joint_ansatz[0].encode_x(x)

    def forward_encoded(self, psi_x):
        p0_list = []
        for i in range(self.N):
            p0_i = self.joint_ansatz[i].forward_encoded(psi_x)  # (batch_size,)
            p0_list.append(p0_i)
        p0_all = torch.stack(p0_list, dim=0)  # (N, batch_size)
        out = torch.einsum("n,nb->b", self.alpha, p0_all) + self.beta
        return out

    def term_loss_regularizer(self, X_batch, y_batch):
        # regularizer to encourage each module to have spread outputs
        loss = 0.0
        for i in range(self.N):
            loss += self.joint_ansatz[i].spread_loss(X_batch, y_batch)
        loss = loss / self.N
        return self.lambda_loss * loss