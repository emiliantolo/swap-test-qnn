import torch
import numpy as np

def single_qubit_amplitudes(thetas, reps, alpha=2):
    a = (1 + 0j) * torch.ones_like(thetas)
    b = (0 + 0j) * torch.ones_like(thetas)
    for _ in range(reps):
        a_new = torch.exp(-1j * alpha * thetas / 2) * (a + b) / np.sqrt(2)
        b_new = torch.exp(1j * alpha * thetas / 2) * (a - b) / np.sqrt(2)
        a, b = a_new, b_new
    return a, b

def add_bias(x):
    return torch.cat([x, torch.ones(x.shape[0], 1, device=x.device, dtype=x.dtype)], dim=1)
