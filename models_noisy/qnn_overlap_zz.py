import torch
import torch.nn as nn
import numpy as np
from scipy.stats import wasserstein_distance
from helpers.helpers import train_model

class QNNDirectOverlapZZ(nn.Module):

    def __init__(self, N, k, d, bias=True, pos=False, noise=False, shots=8192, adaptive_shots=False, **kwargs):
        super(QNNDirectOverlapZZ, self).__init__()
        self.N = N
        self.k = k
        self.d = d
        self.bias = bias
        self.pos = pos
        self.noise = noise
        self.shots = shots
        self.adaptive_shots = adaptive_shots
        self.w = nn.Parameter(torch.randn(N, k, (d+1) if bias else d))  # w_ijz
        self.alpha = nn.Parameter(torch.randn(self.N))   # alpha_i
        self.beta = nn.Parameter(torch.randn(1))         # beta

    def fw_individual(self, x):
        device = x.device
        batch_size = x.shape[0]
        n = (self.d+1) if self.bias else self.d
        alpha = 2

        if self.bias:
            x_bias = torch.cat([x, torch.ones(batch_size, 1, device=device)], dim=1)  # (batch, d+1)
        else:
            x_bias = x

        z_bits = torch.stack([torch.tensor([(z_dec >> i) & 1 for i in range(n)], device=device) for z_dec in range(2 ** n)], dim=0)  # (2^n, n)
        sign_z = ((-1) ** z_bits).float()  # (2^n, n)

        phase_x = torch.einsum('zn,bn->zb', sign_z, x_bias)  # (2^n, batch)
        phase_w = torch.einsum('zn,Nkn->zNk', sign_z, self.w)  # (2^n, N, k)

        pairs = torch.triu_indices(n, n, offset=1, device=device)
        I, J = pairs[0], pairs[1]

        pair_signs = sign_z[:, I] * sign_z[:, J]  # (2^n, num_pairs)

        zz_x = (np.pi - x_bias[:, I]) * (np.pi - x_bias[:, J])   # (batch, num_pairs)
        zz_w = (np.pi - self.w[:, :, I]) * (np.pi - self.w[:, :, J])  # (N, k, num_pairs)

        zz_phase_x = torch.einsum('zp,bp->zb', pair_signs, zz_x)  # (2^n, batch)
        zz_phase_w = torch.einsum('zp,Nkp->zNk', pair_signs, zz_w)  # (2^n, N, k)

        theta_x = alpha / 2 * (phase_x + zz_phase_x)  # (2^n, batch)
        theta_w = alpha / 2 * (phase_w + zz_phase_w)  # (2^n, N, k)

        # Expand to common shape: (2^n, N, k, batch)
        theta_x = theta_x[:, None, None, :]  # (2^n, 1, 1, batch)
        theta_w = theta_w[:, :, :, None]     # (2^n, N, k, 1)

        # Overlap: sum exp(i(theta_x - theta_w)) over z
        exp_phase = torch.exp(1j * (theta_x - theta_w))  # (2^n, N, k, batch)
        overlap = exp_phase.mean(dim=0)  # (N, k, batch)

        return torch.prod(torch.abs(overlap)**2, dim=1)    # (N, batch_size)

    def get_shots_per_term(self, p):
        if self.adaptive_shots:
            alpha = self.alpha if not self.pos else (self.alpha ** 2)  # Ensure alpha is positive
            var_factor = torch.sqrt(torch.mean(p * (1 - p), dim=1))  # (N,)
            s_list = torch.abs(alpha.detach()) * var_factor.detach()
            s_list = s_list / torch.sum(s_list) * self.shots
            s_list = torch.floor(s_list).to(torch.int64) + 1  # at least 1 shot
        else:
            s_list = torch.full((self.N,), fill_value=self.shots // self.N, dtype=torch.int64)
        return s_list

    def forward(self, x):
        p = self.fw_individual(x)                   # (N, batch_size)
        alpha = self.alpha if not self.pos else (self.alpha ** 2)  # Ensure alpha is positive

        p = p.clamp(0.0, 1.0)
        p = torch.nan_to_num(p, nan=0.5)
        p_hat = p

        if self.noise:
            shot_v = self.get_shots_per_term(p_hat)[:, None].expand(-1, p_hat.shape[1]).float()  # (N, batch_size)
            p_hat_sampled = torch.binomial(shot_v, p_hat) / shot_v  # (N, batch_size)
            p_hat = (p_hat_sampled - p_hat).detach() + p_hat  # keep gradient from original p_hat

        sum_terms = torch.matmul(alpha, p_hat)     # (batch_size,)
        return sum_terms + self.beta    # (batch_size,)

    def l1_loss(self):
        return torch.sum(torch.abs(self.alpha))

    def l2_loss(self):
        return torch.sum(self.alpha ** 2)

    def class_separation_loss(self, y_hat, y_true, margin=1.0):
        class0 = y_hat[y_true == -1]
        class1 = y_hat[y_true == 1]
        if len(class0) == 0 or len(class1) == 0:
            return 0.0
        terms0 = (class0 - self.beta) / torch.sum(torch.abs(self.alpha))
        terms1 = (class1 - self.beta) / torch.sum(torch.abs(self.alpha))
        mean0 = terms0.mean()
        mean1 = terms1.mean()
        print(f"Mean0: {mean0}, Mean1: {mean1}, Margin: {margin}")
        return 1/torch.abs(mean0 - mean1)#torch.relu(margin - torch.abs(mean0 - mean1))
