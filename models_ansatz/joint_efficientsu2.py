import torch
from torch import nn
import math
from models_ansatz.utils import amplitude_encoding_register, kron_vec, swap_test_unitary, p0_ancilla
from models_ansatz.efficientsu2_unitary_pytorch import PyTorchEfficientSU2

class JointEfficientSU2Module(nn.Module):
    """
    Module that implements:
    - amplitude encoding of input data vector x and weight vector w into separate registers
    - applies EfficientSU2 ansatz unitary to the joint register (x and w)
    - applies swap-test using an ancilla qubit to compute overlap between x and w
    - measures ancilla qubit to get probability of being in |0> state
    """
    def __init__(self, d, bias=True, reps=1, noise=False, shots=8192, weight_init= None, trainable_weights=True, theta_init=None, trainable_theta=True, **kwargs):
        super().__init__()
        self.d = d
        self.bias = bias
        self.n_qubits = 1 + 2 * math.ceil(math.log2(d + 1 if bias else d))
        self.reps = reps
        self.noise = noise
        self.shots = shots
        if weight_init is None:
            weight_init = torch.randn(d + 1 if bias else d)
        self.weight = nn.Parameter(weight_init, requires_grad=trainable_weights)
        if theta_init is None:
            theta_init = torch.randn(2 * (self.n_qubits - 1) * (self.reps + 1), dtype=torch.float64)
        self.theta = nn.Parameter(theta_init, requires_grad=trainable_theta)
        self.U_EffSU2 = PyTorchEfficientSU2(self.n_qubits - 1, self.reps, self.theta)

    def forward(self, x):
        batch_size = x.shape[0]
        x_bias = torch.cat([x, torch.ones(batch_size, 1)], dim=1) if self.bias else x
        psi_x = amplitude_encoding_register(x_bias)
        psi_w = amplitude_encoding_register(self.weight)
        psi_w = psi_w.repeat(batch_size, 1)
        psi_in = kron_vec([psi_x, psi_w])
        psi_out = self.U_EffSU2(psi_in)
        ancilla = torch.zeros((batch_size, 2), dtype=torch.cdouble)
        ancilla[:, 0] = 1.0
        psi_in_swap = kron_vec([ancilla, psi_out])
        U_swaptest = swap_test_unitary(self.n_qubits)
        psi_final = torch.matmul(psi_in_swap, U_swaptest.T)
        p0 = p0_ancilla(psi_final)
        if self.noise:
            p0_sampled = torch.binomial(torch.ones((batch_size,), dtype=torch.float64) * self.shots, p0) / self.shots
            return p0 + (p0_sampled - p0).detach()
        else:
            return p0

class JointEfficientSU2k(nn.Module):
    """
    Module that implements k product JointEfficientSU2Module in parallel.
    """
    def __init__(self, k, separate=False, noise=False, shots=8192, **kwargs):
        super().__init__()
        self.k = k
        self.separate = separate
        self.noise = noise
        self.shots = shots
        self.joint_effsu2_modules = nn.ModuleList([JointEfficientSU2Module(noise=False, **kwargs) for i in range(k)])

    def forward(self, x):
        batch_size = x.shape[0]
        p0_list = []
        for i in range(self.k):
            p0_i = self.joint_effsu2_modules[i](x)  # (batch_size,)
            p0_list.append(p0_i)
        p0_all = torch.stack(p0_list, dim=0)  # (k, batch_size)
        p0_global = (1 + torch.prod(2 * p0_all - 1, dim=0)) / 2
        if self.noise:
            if self.separate:
                # if separate, construct p0_global
                p0_all_sampled = torch.binomial(torch.ones((self.k, batch_size,), dtype=torch.float64) * self.shots//self.k, p0_all) / self.shots
                p0_sampled = (1 + torch.prod(2 * p0_all_sampled - 1, dim=0)) / 2
                p0_global += (p0_sampled - p0_global).detach()
            else:
                # if global, p0_global=(1+prod_i(2p0_i-1))/2
                p0_sampled = torch.binomial(torch.ones((batch_size,), dtype=torch.float64) * self.shots, p0_global) / self.shots
                p0_global += (p0_sampled - p0_global).detach()
        return 2 * p0_global - 1

class JointEfficientSU2NN(nn.Module):
    """
    Neural network using JointEfficientSU2Module as building block.
    TODO: vectorize over modules instead of looping.
    """
    def __init__(self, N, shots=8192, **kwargs):
        super().__init__()
        self.N = N
        self.alpha = nn.Parameter(torch.randn(N, dtype=torch.float64))
        self.beta = nn.Parameter(torch.randn(1, dtype=torch.float64))
        self.joint_effsu2 = nn.ModuleList([JointEfficientSU2k(shots=shots//N, **kwargs) for i in range(N)])

    def forward(self, x):
        p0_list = []
        for i in range(self.N):
            p0_i = self.joint_effsu2[i](x)  # (batch_size,)
            p0_list.append(p0_i)
        p0_all = torch.stack(p0_list, dim=0)  # (N, batch_size)
        out = torch.einsum("n,nb->b", self.alpha, p0_all) + self.beta
        return out