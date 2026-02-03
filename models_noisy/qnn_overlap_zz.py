import torch
import torch.nn as nn
import numpy as np
from scipy.stats import wasserstein_distance
from helpers.helpers import train_model
from models_noisy.cache import get_sign_patterns, mark_parameter_frozen, get_cached_frozen_weight_computation, cache_frozen_weight_computation

class QNNDirectOverlapZZ(nn.Module):

    def __init__(self, N, k, d, bias=True, pos=False, noise=False, shots=8192, adaptive_shots=False, trainable_weights=True, dtype=torch.float64, **kwargs):
        super(QNNDirectOverlapZZ, self).__init__()
        self.N = N
        self.k = k
        self.d = d
        self.bias = bias
        self.pos = pos
        self.noise = noise
        self.shots = shots
        self.adaptive_shots = adaptive_shots
        self.trainable_weights = trainable_weights
        self.w = nn.Parameter(torch.randn(N, k, (d + 1) if bias else d, dtype=dtype), requires_grad=trainable_weights)  # w_ijz
        self.alpha = nn.Parameter(torch.randn(self.N, dtype=dtype))   # alpha_i
        self.beta = nn.Parameter(torch.randn(1, dtype=dtype))         # beta
        if not trainable_weights:
            mark_parameter_frozen(self.w)

    def fw_individual(self, x):
        x_prepared = self.encode_x(x)
        return self._fw_individual_from_xbias(x_prepared)

    def _get_or_cache_theta_w(self, n, sign_z, device):
        """Get theta_w angles for ZZ interaction, using cache if available."""
        cached = get_cached_frozen_weight_computation(self.w, 'theta_w', params_key=(n,))
        if cached is None:
            alpha = 2
            phase_w = torch.einsum('zn,Nkn->zNk', sign_z, self.w)  # (2^n, N, k)

            pairs = torch.triu_indices(n, n, offset=1, device=device)
            I, J = pairs[0], pairs[1]
            pair_signs = sign_z[:, I] * sign_z[:, J]  # (2^n, num_pairs)

            zz_w = (np.pi - self.w[:, :, I]) * (np.pi - self.w[:, :, J])  # (N, k, num_pairs)
            zz_phase_w = torch.einsum('zp,Nkp->zNk', pair_signs, zz_w)  # (2^n, N, k)

            theta_w = alpha / 2 * (phase_w + zz_phase_w)  # (2^n, N, k)
            cache_frozen_weight_computation(self.w, 'theta_w', theta_w, params_key=(n,))
        else:
            theta_w = cached

        return theta_w

    def _fw_individual_from_xbias(self, x_prepared):
        # x_prepared is already computed: (theta_x, sign_z, device, n)
        theta_x, sign_z, device, n = x_prepared
        theta_w = self._get_or_cache_theta_w(n, sign_z, device)  # (2^n, N, k)

        # Expand to common shape: (2^n, N, k, batch)
        theta_x = theta_x[:, None, None, :]  # (2^n, 1, 1, batch)
        theta_w = theta_w[:, :, :, None]  # (2^n, N, k, 1)

        # Overlap: sum exp(i(theta_x - theta_w)) over z
        exp_phase = torch.exp(1j * (theta_x - theta_w))  # (2^n, N, k, batch)
        overlap = exp_phase.mean(dim=0)  # (N, k, batch)

        return torch.prod(torch.abs(overlap)**2, dim=1)  # (N, batch)

    def encode_x(self, x):
        device = x.device
        batch_size = x.shape[0]
        if self.bias:
            x_bias = torch.cat([x, torch.ones(batch_size, 1, device=device, dtype=x.dtype)], dim=1)
        else:
            x_bias = x
        
        # Prepare theta_x (2^n, batch) to avoid redundant computation during training
        n = (self.d+1) if self.bias else self.d
        alpha = 2
        
        sign_z = get_sign_patterns(n, device=device, dtype=x_bias.dtype)
        
        phase_x = torch.einsum('zn,bn->zb', sign_z, x_bias)  # (2^n, batch)
        
        pairs = torch.triu_indices(n, n, offset=1, device=device)
        I, J = pairs[0], pairs[1]
        pair_signs = sign_z[:, I] * sign_z[:, J]  # (2^n, num_pairs)
        
        zz_x = (np.pi - x_bias[:, I]) * (np.pi - x_bias[:, J])  # (batch, num_pairs)
        zz_phase_x = torch.einsum('zp,bp->zb', pair_signs, zz_x)  # (2^n, batch)
        
        theta_x = alpha / 2 * (phase_x + zz_phase_x)  # (2^n, batch)
        return (theta_x, sign_z, device, n)  # Return prepared format

    def _logits_from_p(self, p):
        alpha = self.alpha if not self.pos else (self.alpha ** 2)

        p = p.clamp(0.0, 1.0)
        p = torch.nan_to_num(p, nan=0.5)
        p_hat = p

        if self.noise:
            shot_v = self.get_shots_per_term(p_hat)[:, None].expand(-1, p_hat.shape[1]).to(dtype=p_hat.dtype)
            p_hat_sampled = torch.binomial(shot_v, p_hat) / shot_v
            p_hat = (p_hat_sampled - p_hat).detach() + p_hat

        return torch.matmul(alpha, p_hat) + self.beta

    def forward_encoded(self, x_prepared):
        p = self._fw_individual_from_xbias(x_prepared)  # (N, batch)
        return self._logits_from_p(p)

    def get_shots_per_term(self, p):
        if self.adaptive_shots:
            alpha = self.alpha if not self.pos else (self.alpha ** 2)  # Ensure alpha is positive
            # var_factor = torch.sqrt(torch.mean(p * (1 - p), dim=1))  # (N,)
            s_list = torch.abs(alpha.detach())# * var_factor.detach()
            s_list = s_list / torch.sum(s_list) * self.shots
            s_list = torch.floor(s_list).to(torch.int64) + 1  # at least 1 shot
        else:
            s_list = torch.full((self.N,), fill_value=self.shots // self.N, dtype=torch.int64, device=p.device)
        return s_list

    def forward(self, x):
        return self.forward_encoded(self.encode_x(x))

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
