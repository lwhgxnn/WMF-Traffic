import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class FourierPatternAdjustment(nn.Module):
    def __init__(self, hidden_dim, period_priors=[24, 168, 8760], beta=0.5, lambda_pi=0.3, d_alpha=32):
        super().__init__()
        self.periods = period_priors
        self.beta = beta
        self.lambda_pi = lambda_pi
        self.d_alpha = d_alpha
        self.hidden_dim = hidden_dim
        
        self.w_phi = nn.Parameter(torch.randn(hidden_dim))
        self.alpha_p = nn.ParameterList([nn.Parameter(torch.tensor(1.0)) for _ in period_priors])
        self.sigma_p = nn.ParameterList([nn.Parameter(torch.tensor(2.0)) for _ in period_priors])
        
        self.W_q = nn.Parameter(torch.randn(d_alpha, dtype=torch.cfloat))
        self.W_k = nn.Parameter(torch.randn(d_alpha, dtype=torch.cfloat))
        self.W_v = nn.Parameter(torch.randn(d_alpha, dtype=torch.cfloat))
        
        self.w_lambda = nn.Linear(hidden_dim, 1)
        self.b_lambda = nn.Parameter(torch.zeros(1))
    
    def _compute_frequency_mask(self, F_c, T):
        B, _, D = F_c.shape
        
        phi_p = torch.zeros(B, T).to(F_c.device)
        for p, alpha_p, sigma_p in zip(self.periods, self.alpha_p, self.sigma_p):
            f_p = T / p
            k = torch.arange(T).to(F_c.device)
            phi_p += alpha_p * torch.exp(-((k - f_p) ** 2) / (2 * sigma_p ** 2)).unsqueeze(0)
        
        E_t = (torch.abs(F_c) ** 2).sum(dim=-1)
        phi_e = self.beta * torch.log(1 + E_t / (E_t.sum(dim=1, keepdim=True) + 1e-8))
        
        M_phi = torch.sigmoid(self.w_phi + phi_p.unsqueeze(-1) + phi_e.unsqueeze(-1))
        
        return M_phi
    
    def _frequency_attention(self, F_tilde):
        B, T, D = F_tilde.shape
        
        Q = F_tilde @ self.W_q.unsqueeze(0)
        K = F_tilde @ self.W_k.unsqueeze(0)
        V = F_tilde @ self.W_v.unsqueeze(0)
        
        attn_scores = torch.abs(Q @ K.transpose(-2, -1)) / np.sqrt(self.W_q.shape[0])
        A_phi = F.softmax(attn_scores, dim=-1)
        
        F_hat = A_phi @ V
        
        return F_hat.real.unsqueeze(-1).expand(-1, -1, D)
    
    def forward(self, H_mamba):
        B, T, _ = H_mamba.shape
        
        F_c = torch.fft.fft(H_mamba, dim=1)
        
        M_phi = self._compute_frequency_mask(F_c, T)
        
        F_tilde = F_c * M_phi
        
        F_hat = self._frequency_attention(F_tilde)
        
        H_epsilon = torch.fft.ifft(F_hat, dim=1).real
        
        lambda_c = torch.sigmoid(self.w_lambda(H_mamba.mean(dim=1)) + self.b_lambda)
        H_psi = lambda_c * H_epsilon + (1 - lambda_c) * H_mamba
        
        return H_psi

