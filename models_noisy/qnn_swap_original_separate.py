import torch
import torch.nn as nn
import numpy as np
from scipy.stats import wasserstein_distance
from helpers.helpers import load_data, train_model, test_model
from torch.linalg import matrix_exp

class QNNSwapOriginalSeparate(nn.Module):

    def __init__(self, N, k, d, bias=True, pos=False, noise=False, shots=8192, adaptive_shots=False, lambda_loss=1e-8, precondition=False, flip_prob=0, **kwargs):
        super(QNNSwapOriginalSeparate, self).__init__()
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
        if precondition:
            # Raw parameters for skew-symmetric generators
            self.R_raw = nn.Parameter(torch.randn(N, d + 1, d + 1))
            #self.R_raw = nn.Parameter(torch.eye(d+1).repeat(N, 1, 1) + 0.01*torch.randn(N, d+1, d+1))
        self.w = nn.Parameter(torch.randn(N, k, d + 1))  # w_ijz
        self.alpha = nn.Parameter(torch.randn(self.N))   # alpha_i
        self.beta = nn.Parameter(torch.randn(1))         # beta
        # Placeholder for precomputed centering
        self.p_center = torch.zeros(N)

    def fw_individual_separate(self, x):
        device = x.device
        batch_size = x.shape[0]
        if self.bias:
            x_bias = torch.cat([x, torch.ones(batch_size, 1, device=device)], dim=1)  # (batch, d+1)
        else:
            x_bias = x
        # Apply preconditioner if enabled
        if self.precondition:
            R = self.make_R()  # (N, d+1, d+1)
            x_bias = torch.einsum("nij,bj->nbi", R, x_bias)
        else:
            x_bias = x_bias.unsqueeze(0).expand(self.N, -1, -1)  # (N, batch, d+1)
        x_norm = torch.norm(x_bias, dim=2, keepdim=True)  # (N, batch, 1)
        w_norm = torch.norm(self.w, dim=2, keepdim=True)  # (N, k, 1)
        x_normalized = x_bias / x_norm                    # (N, batch, d+1)
        w_normalized = self.w / w_norm                    # (N, k, d+1)
        squared_inner_products = torch.einsum("nkd,nbd->nkb", w_normalized, x_normalized) ** 2  # (N, k, batch)
        return squared_inner_products               # (N, k, batch_size)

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
        squared_inner_products = self.fw_individual_separate(x)                   # (N, k, batch_size)
        alpha = self.alpha if not self.pos else (self.alpha ** 2)  # Ensure alpha is positive

        p_hat = (squared_inner_products + 1) / 2    # (N, k, batch_size)

        if self.noise:
            shot_v = self.get_shots_per_term(torch.prod(2 * p_hat - 1, dim=1))  # (N,)
            # Distribute shots across k terms (N, k)
            shot_vv = (shot_v // self.k)[:, None, None].expand(-1, p_hat.shape[1], p_hat.shape[2]).float()
            p_hat_sampled = torch.binomial(shot_vv, p_hat) / shot_vv  # (N, k, batch_size)
            p_hat = (p_hat_sampled - p_hat).detach() + p_hat  # keep gradient from original p_hat

        # Recover final probability and compute weighted sum
        product_terms = torch.prod(2 * p_hat - 1, dim=1)  # (N, batch_size)
        sum_terms = torch.matmul(alpha, product_terms) + self.beta

        return sum_terms  # (batch_size,)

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
        var_factor = torch.sqrt(p_i * (1 - p_i))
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
