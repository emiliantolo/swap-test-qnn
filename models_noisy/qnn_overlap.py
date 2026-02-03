import torch
import torch.nn as nn
import numpy as np
from helpers.helpers import train_model
from models_noisy.cache import mark_parameter_frozen, get_cached_frozen_weight_computation, cache_frozen_weight_computation

class QNNDirectOverlap(nn.Module):
    def __init__(self, N, k, d, bias=True, pos=False, noise=False, shots=8192, adaptive_shots=False, flip_prob=0, noise_model="exp", trainable_weights=True, dtype=torch.float64, **kwargs):
        super(QNNDirectOverlap, self).__init__()
        self.N = N
        self.k = k
        self.d = d
        self.bias = bias
        self.pos = pos
        self.noise = noise
        self.shots = shots
        self.adaptive_shots = adaptive_shots
        self.flip_prob = flip_prob
        self.noise_model = noise_model
        self.trainable_weights = trainable_weights
        self.w = nn.Parameter(torch.randn(N, k, d + 1, dtype=dtype), requires_grad=trainable_weights)  # module weights
        self.alpha = nn.Parameter(torch.randn(N, dtype=dtype))
        self.beta = nn.Parameter(torch.randn(1, dtype=dtype))
        if not trainable_weights:
            mark_parameter_frozen(self.w)

    def get_n_qubits(self):
        return self.k * (self.d + 1 if self.bias else self.d)

    def apply_noise_exp(self, p0):
        """
        Exponential multiplicative attenuation:
            p_meas = (1-eps)^n * p0
        """
        return (1 - self.flip_prob) ** self.get_n_qubits() * p0

    def apply_noise_equiprobable(self, p0):
        """
        Equiprobable redistribution of (1-p0) mass:
            p_meas = (1-eps)^n * p0 + (1-p0) * [1-(1-eps)^n] / (2^n - 1)
        """
        D = 2 ** self.get_n_qubits()
        term0 = (1 - self.flip_prob) ** self.get_n_qubits() * p0
        term_bg = (1 - p0) * (1 - (1 - self.flip_prob) ** self.get_n_qubits()) / (D - 1)
        return term0 + term_bg

    def apply_noise_worstcase(self, p0):
        """
        Worst-case: assume all (1-p0) mass is on a single Hamming-1 string.
        That string flips to 0^n with prob (1-eps)^(n-1) * eps.
        """
        return (1 - self.flip_prob) ** self.get_n_qubits() * p0 + (1 - p0) * ((1 - self.flip_prob) ** (self.get_n_qubits() - 1) * self.flip_prob)
    
    def apply_noise(self, p0):
        if self.flip_prob <= 0:
            return p0
        if self.noise_model == "exp":
            return self.apply_noise_exp(p0)
        elif self.noise_model == "equip":
            return self.apply_noise_equiprobable(p0)
        elif self.noise_model == "worst":
            return self.apply_noise_worstcase(p0)
        else:
            raise ValueError(f"Unknown noise model: {self.noise_model}")

    def _get_or_cache_w_normalized(self):
        """Get normalized weights, using cache if available."""
        cached = get_cached_frozen_weight_computation(self.w, 'w_normalized')
        if cached is None:
            w_norm = torch.norm(self.w, dim=2, keepdim=True)
            w_normalized = self.w / w_norm
            cache_frozen_weight_computation(self.w, 'w_normalized', w_normalized)
        else:
            w_normalized = cached
        return w_normalized

    def fw_individual(self, x):
        """Compute direct overlap probabilities per module."""
        x_prepared = self.encode_x(x)
        return self._fw_individual_from_encoded(x_prepared)

    def encode_x(self, x):
        batch_size = x.shape[0]
        if self.bias:
            x_bias = torch.cat([x, torch.ones(batch_size, 1, device=x.device, dtype=x.dtype)], dim=1)
        else:
            x_bias = x
        x_norm = torch.norm(x_bias, dim=1, keepdim=True)
        x_normalized = x_bias / x_norm
        # Return in expanded format (N, batch, d') to avoid redundant expansion during training
        return x_normalized.unsqueeze(0).expand(self.N, -1, -1)

    def _fw_individual_from_encoded(self, x_expanded):
        # x_expanded is already in (N, batch, d') format
        w_normalized = self._get_or_cache_w_normalized()  # (N, k, d')
        overlap = torch.einsum("nkd,nbd->nkb", w_normalized, x_expanded)  # (N, k, batch)
        return torch.prod(overlap**2, dim=1)  # (N, batch)

    def _logits_from_p(self, p):
        alpha = self.alpha if not self.pos else self.alpha**2

        p = p.clamp(0.0, 1.0)
        p = torch.nan_to_num(p, nan=0.5)
        p_hat = self.apply_noise(p)

        if self.noise:
            shot_v = self.get_shots_per_term(p_hat)[:, None].expand(-1, p_hat.shape[1]).to(dtype=p_hat.dtype)
            p_hat_sampled = torch.binomial(shot_v, p_hat) / shot_v
            p_hat = (p_hat_sampled - p_hat).detach() + p_hat

        return torch.matmul(alpha, p_hat) + self.beta

    def forward_encoded(self, x_prepared):
        p = self._fw_individual_from_encoded(x_prepared)  # (N, batch)
        return self._logits_from_p(p)

    def get_shots_per_term(self, p):
        if self.adaptive_shots:
            alpha = self.alpha if not self.pos else (self.alpha ** 2)  # Ensure alpha is positive
            # var_factor = torch.sqrt(torch.mean(p * (1 - p), dim=1))  # (N,)
            s_list = torch.abs(alpha.detach())# * var_factor.detach()
            s_list = s_list / torch.sum(s_list) * self.shots
            s_list = torch.floor(s_list).to(torch.int64) + 1  # at least 1 shot
            s_list = s_list.to(device=p.device)
        else:
            s_list = torch.full((self.N,), fill_value=self.shots // self.N, dtype=torch.int64, device=p.device)
        return s_list

    def forward(self, x):
        return self.forward_encoded(self.encode_x(x))
