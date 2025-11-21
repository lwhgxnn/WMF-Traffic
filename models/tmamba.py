import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class TrafficAwareMamba(nn.Module):
    def __init__(self, hidden_dim=64, feature_dim=32, context_dim=8, K_scales=4, gamma=0.1, num_channels=207):
        super().__init__()
        self.d_h = hidden_dim
        self.d_i = feature_dim
        self.d_c = context_dim
        self.K = K_scales
        self.gamma = gamma
        self.num_channels = num_channels
        
        self.W_s = nn.Linear(feature_dim, hidden_dim)
        self.b_s = nn.Parameter(torch.zeros(hidden_dim))
        self.W_c = nn.Linear(context_dim, hidden_dim)
        
        self.A_beta = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.B_k = nn.ParameterList([nn.Parameter(torch.randn(hidden_dim, feature_dim)) for _ in range(K_scales)])
        self.beta_k = nn.Parameter(torch.ones(K_scales) / K_scales)
        self.C_t = nn.Linear(hidden_dim, feature_dim)
        self.D = nn.Parameter(torch.randn(feature_dim, feature_dim))
        
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        
        self.W_g = nn.Linear(feature_dim + hidden_dim, hidden_dim)
        self.b_g = nn.Parameter(torch.zeros(hidden_dim))
    
    def _encode_context(self, t, T, B, device):
        hour = (t % 24) / 24.0
        day = (t // 24) % 7 / 7.0
        ctx = torch.tensor([np.sin(2*np.pi*hour), np.cos(2*np.pi*hour),
                            np.sin(2*np.pi*day), np.cos(2*np.pi*day),
                            0.0, 0.0, 0.0, 0.0], device=device).unsqueeze(0).repeat(B, 1)
        return ctx
    
    def _temporal_pool(self, x, k):
        return x.mean(dim=1)
    
    def forward(self, H_f):
        B, T, _ = H_f.shape
        
        h_t = torch.zeros(B, self.num_channels, self.d_h).to(H_f.device)
        outputs = []
        
        for t in range(T):
            x_t = H_f[:, t, :]
            
            ctx_t = self._encode_context(t, T, B, H_f.device)
            
            s_t = F.softplus(self.W_s(x_t) + self.b_s + self.W_c(ctx_t))
            
            A_t = torch.diag_embed(torch.exp(-s_t)) @ self.A_beta.unsqueeze(0)
            
            B_t = torch.zeros(B, self.d_h, self.d_i).to(H_f.device)
            for k in range(self.K):
                x_pool = self._temporal_pool(H_f[:, max(0, t-k):t+1, :], k+1)
                B_t += self.beta_k[k] * (self.B_k[k] @ x_pool.unsqueeze(-1)).unsqueeze(1)
            
            h_t_new = A_t @ h_t.unsqueeze(-1) + B_t.squeeze(2)
            h_t_new = h_t_new.squeeze(-1)
            
            q = self.W_q(h_t_new)
            k = self.W_k(h_t_new)
            v = self.W_v(h_t_new)
            
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.d_h)
            attn_weights = F.softmax(attn_scores, dim=-1)
            h_t_spatial = h_t_new + self.gamma * torch.matmul(attn_weights, v)
            
            gate_input = torch.cat([x_t.unsqueeze(1).expand(-1, self.num_channels, -1), h_t], dim=-1)
            g_t = torch.sigmoid(self.W_g(gate_input) + self.b_g)
            
            h_t = g_t * h_t_spatial[:, :, :self.d_h]
            
            y_t = self.C_t(h_t) + (self.D @ x_t.unsqueeze(-1)).squeeze(-1).unsqueeze(1)
            outputs.append(y_t.squeeze(1))
        
        return torch.stack(outputs, dim=1)

