import torch
from torch import nn
import math
from models_ansatz.utils import amplitude_encoding_register, phase_encoding_register, kron_vec, p0_ancilla
from models_ansatz.encoding_unitary_pytorch import ZFeatureMap_unitary, ZZFeatureMap_unitary
from models_ansatz.cache import get_zero_state
from models_ansatz.ansatz_factory import build_ansatz_list, build_ansatz_modules, make_ansatz



class JointAnsatzModule(nn.Module):
    """
    Module that implements:
    - amplitude encoding of input data vector x and weight vector w into separate registers
    - applies one or more ansatz unitaries to the joint register (x and w)
    - applies swap-test using an ancilla qubit to compute overlap between x and w
    - measures ancilla qubit to get probability of being in |0> state
    """
    def __init__(self, d, bias=True, ansatz='EfficientSU2', ansatz_list=None, reps=1,
                 noise=False, shots=8192, weight_init=None, trainable_weights=True,
                 theta_init=None, trainable_theta=True, encoding='amplitude',
                 intra_xy=False, **kwargs):
        super().__init__()
        self.d = d
        self.bias = bias
        reg_dim_raw = math.ceil(math.log2(d + 1 if bias else d)) if encoding == 'amplitude' else (d + 1 if bias else d)
        self.n_qubits = 1 + 2 * reg_dim_raw
        self.reg_dim = reg_dim_raw
        self.noise = noise
        self.shots = shots
        self.encoding = encoding
        self.intra_xy = intra_xy
        self.intra_zz_xy = kwargs.get('intra_zz_xy', False)
        if weight_init is None:
            weight_init = torch.randn(d + 1 if bias else d, dtype=torch.float64)
        self.weight = nn.Parameter(weight_init, requires_grad=trainable_weights)
        
        # Build ansatz list
        n_ansatz_qubits = self.n_qubits - 1  # exclude ancilla
        specs = build_ansatz_list(ansatz=ansatz, ansatz_list=ansatz_list, reps=reps, **kwargs)
        if self.intra_zz_xy and self.reg_dim > 1:
            topology = kwargs.get('intra_topology', 'ring')
            specs = [
                {'type': 'IntraRegZZ', 'topology': topology, 'include_single_z': True, 'trainable_theta': True},
                {'type': 'IntraRegXY', 'topology': topology, 'trainable_theta': True},
            ] + specs
        intra_specs = [s for s in specs if s['type'].startswith('Intra')]
        inter_specs = [s for s in specs if not s['type'].startswith('Intra')]
        self.U_ansatzes = build_ansatz_modules(inter_specs, n_ansatz_qubits, theta_init=theta_init, trainable_theta=trainable_theta)
        if intra_specs:
            self.U_intra = nn.ModuleList([
                make_ansatz(s, self.reg_dim, theta_init=theta_init, trainable_theta=trainable_theta)
                for s in intra_specs
            ])
        else:
            self.U_intra = nn.ModuleList()
        if intra_xy and self.reg_dim > 1:
            spec_xy = {'type': 'VthetaXY', 'trainable_theta': True}
            self.intra_xy_x = make_ansatz(spec_xy, self.reg_dim, theta_init=theta_init, trainable_theta=trainable_theta)
            self.intra_xy_w = make_ansatz(spec_xy, self.reg_dim, theta_init=theta_init, trainable_theta=trainable_theta)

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
        # Intra-register ZZ + XY on each register before kron (Part 1)
        for u in self.U_intra:
            psi_x = u(psi_x)
            psi_w = u(psi_w)
        psi_in = kron_vec([psi_x, psi_w])
        # Apply ansatz chain
        psi_out = psi_in
        for u in self.U_ansatzes:
            psi_out = u(psi_out)
        # intra_xy after ansatz layers (Z→XY ordering)
        if self.intra_xy and self.reg_dim > 1:
            U_x = self.intra_xy_x.get_unitary()
            U_w = self.intra_xy_w.get_unitary()
            U_intra = torch.kron(U_w, U_x)
            psi_out = torch.matmul(psi_out, U_intra.T)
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
    def __init__(self, N, shots=8192, lambda_loss=1e-6, output='swap', **kwargs):
        super().__init__()
        self.N = N
        self.lambda_loss = lambda_loss
        self.alpha = nn.Parameter(torch.randn(N, dtype=torch.float64))
        self.beta = nn.Parameter(torch.randn(1, dtype=torch.float64))
        if output == 'parity':
            from models_ansatz.joint_ansatz_parity import JointAnsatzk_Parity
            self.joint_ansatz = nn.ModuleList([JointAnsatzk_Parity(shots=shots//N, **kwargs) for i in range(N)])
        else:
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