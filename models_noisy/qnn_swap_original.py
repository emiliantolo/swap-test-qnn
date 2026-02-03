import torch
import torch.nn as nn
import numpy as np
from scipy.stats import wasserstein_distance
from helpers.helpers import load_data, train_model, test_model
from torch.linalg import matrix_exp
from models_noisy.cache import mark_parameter_frozen, get_cached_frozen_weight_computation, cache_frozen_weight_computation

class QNNSwapOriginal(nn.Module):

    def __init__(self, N, k, d, bias=True, pos=False, noise=False, shots=8192, adaptive_shots=False, lambda_loss=1e-8, precondition=False, flip_prob=0, trainable_weights=True, dtype=torch.float64, **kwargs):
        super(QNNSwapOriginal, self).__init__()
        self.N = N
        self.k = k
        self.d = d
        self.bias = bias
        self.pos = pos
        self.noise = noise
        self.shots = shots
        self.adaptive_shots = adaptive_shots
        self.lambda_loss = lambda_loss
        self.precondition = precondition
        self.flip_prob = flip_prob
        self.trainable_weights = trainable_weights
        if precondition:
            # Raw parameters for skew-symmetric generators
            self.R_raw = nn.Parameter(torch.randn(N, d + 1, d + 1, dtype=dtype))
            #self.R_raw = nn.Parameter(torch.eye(d+1).repeat(N, 1, 1) + 0.01*torch.randn(N, d+1, d+1))
        self.w = nn.Parameter(torch.randn(N, k, d + 1, dtype=dtype, requires_grad=trainable_weights))  # w_ijz
        self.alpha = nn.Parameter(torch.randn(self.N, dtype=dtype))   # alpha_i
        self.beta = nn.Parameter(torch.randn(1, dtype=dtype))         # beta
        # Placeholder for precomputed centering
        self.register_buffer("p_center", torch.zeros(N, dtype=dtype))
        if not trainable_weights:
            mark_parameter_frozen(self.w)

    def make_R(self):
        """Return list of orthogonal matrices R_i via exp(skew-symmetric)."""
        A = 0.5 * (self.R_raw - self.R_raw.transpose(-1, -2))  # (N, d+1, d+1)
        R = matrix_exp(A)  # batch matrix exponential
        return R

    def compute_centering(self, X_train):
        with torch.no_grad():
            prod_terms = self.fw_individual(X_train)
            self.p_center = 0.5 * (1 + prod_terms.mean(dim=1))  # mean over batch

    def fw_individual(self, x):
        x_prepared = self.encode_x(x)
        return self._fw_individual_from_xbias(x_prepared)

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

    def _fw_individual_from_xbias(self, x_prepared):
        # x_prepared is already normalized: (N, batch, d+1) with x_norm applied
        x_bias_n, x_norm = x_prepared
        w_normalized = self._get_or_cache_w_normalized()  # (N, k, d+1)
        x_normalized = x_bias_n / x_norm  # (N, batch, d+1)
        squared_inner_products = torch.einsum("nkd,nbd->nkb", w_normalized, x_normalized) ** 2  # (N, k, batch)
        return torch.prod(squared_inner_products, dim=1)  # (N, batch)

    def encode_x(self, x):
        device = x.device
        batch_size = x.shape[0]
        if self.bias:
            x_bias = torch.cat([x, torch.ones(batch_size, 1, device=device, dtype=x.dtype)], dim=1)
        else:
            x_bias = x
        
        # Prepare normalized format (N, batch, d+1) to avoid redundant computation during training
        if self.precondition:
            R = self.make_R()  # (N, d+1, d+1)
            x_bias_n = torch.einsum("nij,bj->nbi", R, x_bias)  # (N, batch, d+1)
        else:
            x_bias_n = x_bias.unsqueeze(0).expand(self.N, -1, -1)  # (N, batch, d+1)
        x_norm = torch.norm(x_bias_n, dim=2, keepdim=True)  # (N, batch, 1)
        return (x_bias_n, x_norm)  # Return prepared format

    def _logits_from_product_terms(self, product_terms):
        alpha = self.alpha if not self.pos else (self.alpha ** 2)
        p = (product_terms + 1) / 2
        p = p.clamp(0.0, 1.0)
        p = torch.nan_to_num(p, nan=0.5)

        p_centered = p - self.p_center[:, None]
        p_hat = (p_centered + self.p_center[:, None]).clamp(0.0, 1.0)
        p_hat = (1 - self.flip_prob) * p_hat + self.flip_prob * (1 - p_hat)

        if self.noise:
            shot_v = self.get_shots_per_term(p_hat)[:, None].expand(-1, p_hat.shape[1]).to(dtype=p_hat.dtype)
            p_hat_sampled = torch.binomial(shot_v, p_hat) / shot_v
            p_hat = (p_hat_sampled - p_hat).detach() + p_hat

        return torch.matmul(alpha, 2 * p_hat - 1) + self.beta

    def forward_encoded(self, x_prepared):
        product_terms = self._fw_individual_from_xbias(x_prepared)
        return self._logits_from_product_terms(product_terms)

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

    def term_loss_mispred(self, x):
        product_terms = self.fw_individual(x)  # (N, batch_size)
        alpha = self.alpha if not self.pos else (self.alpha ** 2)
        p_i = (product_terms + 1) / 2
        #var_term = torch.sum((alpha[:, None] ** 2) * p_i * (1 - p_i)) / x.shape[0]  # mean over batch
        var_factor = 1#torch.sqrt(p_i * (1 - p_i))
        sum_term = torch.sum(torch.abs(alpha[:, None]) * var_factor, dim=0)
        var_term = torch.mean(sum_term ** 2)  # mean over batch
        return self.lambda_loss * var_term / self.shots  # scale factor

    def term_loss_regularizer(self, X_batch, S=None):
        if S is None:
            S = float(self.shots)
        with torch.no_grad():
            p_batch = self.fw_individual(X_batch)  # (N, batch)
        p = p_batch.clamp(1e-12, 1-1e-12)
        v_batch = torch.mean(p * (1 - p), dim=1)  # (N,)
        # update running
        if not hasattr(self, "v_running"):
            self.register_buffer("v_running", v_batch.detach().clone())
        self.v_running = 0.95 * self.v_running + 0.05 * v_batch.detach()
        v = self.v_running.to(p.device)

        # alpha positive
        alpha_use = (self.alpha ** 2) if self.pos else torch.abs(self.alpha)
        g = alpha_use * torch.sqrt(v + 1e-12)
        var_reg = (torch.sum(g) ** 2) / S
        return self.lambda_loss * var_reg

    def get_xu(self, X):
        self.eval()
        with torch.no_grad():
            product_terms = self.fw_individual(X)  # (N, batch_size)
        ps = 0.5 * (1 + product_terms)            # (N, batch_size)
        N, batch_size = ps.shape

        # Generate all bitstrings (N, 2**N)
        bitstrings = torch.arange(2**N, device=ps.device).unsqueeze(1)  # (2**N, 1)
        bitstrings = ((bitstrings >> torch.arange(N, device=ps.device)) & 1).T  # (N, 2**N)

        # Expand for broadcasting
        ps = ps.unsqueeze(1)  # (N, 1, batch_size)
        bitstrings = bitstrings.unsqueeze(-1)  # (N, 2**N, 1)

        # Compute probabilities for each bitstring and sample
        probs = ps * bitstrings + (1 - ps) * (1 - bitstrings)  # (N, 2**N, batch_size)
        probs = probs.prod(dim=0)  # (2**N, batch_size)

        assert torch.all(probs >= 0), "Probabilities must be >= 0."
        assert torch.all(probs <= 1), "Probabilities must be <= 1."
