import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class WaveletTrafficConvolution(nn.Module):
    def __init__(self, feature_dim, decomp_levels, hidden_dim, k0=7, kmax=15, rho=1.5, d_alpha=16):
        super().__init__()
        self.L = decomp_levels
        self.k0, self.kmax, self.rho = k0, kmax, rho
        self.hidden_dim = hidden_dim
        self.feature_dim = feature_dim
        
        self.convs = nn.ModuleList()
        for j in range(1, decomp_levels + 1):
            k_j = self._compute_kernel_size(j)
            self.convs.append(nn.Conv1d(feature_dim, hidden_dim, kernel_size=k_j, padding=k_j//3))
        
        self.W_alpha = nn.Linear(hidden_dim, d_alpha)
        self.w_alpha = nn.Parameter(torch.randn(d_alpha))
        self.b_alpha = nn.Parameter(torch.zeros(d_alpha))
        
        self.W_g = nn.Linear(feature_dim, feature_dim)
        self.b_g = nn.Parameter(torch.zeros(feature_dim))
    
    def _compute_kernel_size(self, j):
        k_j = max(3, min(self.kmax, int(np.ceil(self.k0 * (self.rho ** (j-1)) / (2 ** (j-1))))))
        return k_j
    
    def _prepare_input(self, wavelet_coeffs, j):
        B = len(wavelet_coeffs[0])
        C = len(wavelet_coeffs)
        
        features = []
        for b in range(B):
            batch_features = []
            for c in range(C):
                D_j = torch.tensor(wavelet_coeffs[c][b][f'D_{j}'], dtype=torch.float32)
                if j == self.L:
                    A_j = torch.tensor(wavelet_coeffs[c][b][f'A_{j}'], dtype=torch.float32)
                    D_j = torch.cat([A_j, D_j])
                batch_features.append(D_j)
            features.append(torch.stack(batch_features))
        
        return torch.stack(features)
    
    def _reconstruct_input(self, wavelet_coeffs):
        B = len(wavelet_coeffs[0])
        C = len(wavelet_coeffs)
        
        reconstructed = []
        for b in range(B):
            batch_recon = []
            for c in range(C):
                A_0 = torch.tensor(wavelet_coeffs[c][b]['A_0'], dtype=torch.float32)
                batch_recon.append(A_0)
            reconstructed.append(torch.stack(batch_recon))
        
        return torch.stack(reconstructed)
    
    def forward(self, wavelet_coeffs, T):
        scale_features = []
        
        for j in range(1, self.L + 1):
            Z_j = self._prepare_input(wavelet_coeffs, j)
            
            Z_j_t = Z_j.permute(0, 2, 1)
            H_j = F.relu(self.convs[j-1](Z_j_t))
            H_j = H_j.permute(0, 2, 1)
            
            scale_features.append(H_j)
        
        attention_weights = []
        for j, H_j in enumerate(scale_features):
            e_j = torch.tanh(self.W_alpha(H_j) + self.b_alpha)
            score = torch.matmul(e_j, self.w_alpha)
            attention_weights.append(score)
        
        attention_weights = torch.softmax(torch.stack(attention_weights, dim=0), dim=0)
        
        device = scale_features[0].device
        H_w = torch.zeros(len(wavelet_coeffs[0]), T, self.hidden_dim).to(device)
        for j, H_j in enumerate(scale_features):
            H_j_up = F.interpolate(H_j.permute(0, 2, 1), size=T, mode='linear', align_corners=False).permute(0, 2, 1)
            H_w += attention_weights[j].unsqueeze(-1) * H_j_up
        
        X_input = self._reconstruct_input(wavelet_coeffs).to(device)
        gate = torch.sigmoid(self.W_g(X_input) + self.b_g)
        H_f = gate * X_input + (1 - gate) * H_w
        
        return H_f

