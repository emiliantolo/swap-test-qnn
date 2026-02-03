import torch
import torch.nn as nn
import numpy as np
from scipy.stats import wasserstein_distance
from helpers.helpers import train_model
from models_noisy.encoding_utils import single_qubit_amplitudes, add_bias
from models_noisy.cache import mark_parameter_frozen, get_cached_frozen_weight_computation, cache_frozen_weight_computation

class QNNDirectOverlapZ(nn.Module):

    def __init__(self, N, k, d, reps=1, bias=True, pos=False, noise=False, shots=8192, adaptive_shots=False, trainable_weights=True, dtype=torch.float64, **kwargs):
        super(QNNDirectOverlapZ, self).__init__()
        self.N = N
        self.k = k
        self.d = d
        self.reps = reps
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
        return self._fw_individual_from_encoded(x_prepared)

    def encode_x(self, x):
        if self.bias:
            x_bias = add_bias(x)
        else:
            x_bias = x
        theta_x = x_bias.t()[None, None, :, :]  # (1, 1, n, batch)
        x_a, x_b = single_qubit_amplitudes(theta_x, reps=self.reps, alpha=2)
        # Return amplitudes in reshaped format (1, 1, n, batch) to avoid redundant reshaping in forward_encoded
        return (x_a, x_b)  # Each is (1, 1, n, batch)

    def _get_or_cache_w_amplitudes(self):
        """Get weight amplitudes, using cache if available."""
        n = self.w.shape[2]  # Extract n from weight shape
        cached = get_cached_frozen_weight_computation(self.w, 'w_ab', params_key=(n, self.reps))
        if cached is None:
            theta_w = self.w[:, :, :n, None]  # (N, k, n, 1)
            w_a, w_b = single_qubit_amplitudes(theta_w, reps=self.reps, alpha=2)
            w_ab = (w_a, w_b)
            cache_frozen_weight_computation(self.w, 'w_ab', w_ab, params_key=(n, self.reps))
        else:
            w_ab = cached
        return w_ab

    def _fw_individual_from_encoded(self, x_ab):
        # x_ab is already reshaped: (x_a, x_b) each (1, 1, n, batch)
        x_a, x_b = x_ab
        w_a, w_b = self._get_or_cache_w_amplitudes()  # (N, k, n, 1) each

        qubit_overlap = torch.conj(w_a) * x_a + torch.conj(w_b) * x_b  # (N, k, n, batch)
        overlap = torch.prod(qubit_overlap, dim=2)  # (N, k, batch)
        return torch.prod(torch.abs(overlap) ** 2, dim=1)  # (N, batch)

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
        p = self._fw_individual_from_encoded(x_prepared)  # (N, batch)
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
