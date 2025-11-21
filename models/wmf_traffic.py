import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .mwd import MultiScaleWaveletDecomposition
from .wtc import WaveletTrafficConvolution
from .tmamba import TrafficAwareMamba
from .fpa import FourierPatternAdjustment

class WMFTraffic(nn.Module):
    def __init__(self, num_channels, T=12, H=12, decomp_levels=3, hidden_dim=64, 
                 feature_dim=32, context_dim=8, K_scales=4, gamma=0.1, 
                 period_priors=[24,168,8760], beta=0.5, lambda_pi=0.3, eta=0.5):
        super().__init__()
        self.num_channels = num_channels
        self.T = T
        self.H = H
        self.decomp_levels = decomp_levels
        self.eta = eta
        
        self.mwd = MultiScaleWaveletDecomposition(decomp_levels)
        self.wtc = WaveletTrafficConvolution(feature_dim, decomp_levels, hidden_dim)
        self.tmamba = TrafficAwareMamba(hidden_dim, feature_dim, context_dim, K_scales, gamma, num_channels)
        self.fpa = FourierPatternAdjustment(hidden_dim, period_priors, beta, lambda_pi)
        
        self.output_wtc = nn.Linear(hidden_dim, H)
        self.output_fpa = nn.Linear(hidden_dim, H)
        self.dropout = nn.Dropout(0.1)
        
        self.attention_wtc = nn.Linear(hidden_dim + H, 1)
        self.attention_fpa = nn.Linear(hidden_dim + H, 1)
        
        self.alpha_wtc = None
        self.alpha_fpa = None
    
    def _estimate_uncertainty(self, features, output_layer, n_samples=10):
        uncertainties = []
        for _ in range(n_samples):
            pred = output_layer(self.dropout(features))
            uncertainties.append(pred)
        return torch.var(torch.stack(uncertainties), dim=0).mean(dim=1)
    
    def _temporal_smoothing(self, Y, s=2, tau=1.0):
        H = Y.shape[1]
        Y_smooth = torch.zeros_like(Y)
        for h in range(H):
            weights = []
            for k in range(max(0, h-s), min(H, h+s+1)):
                w = torch.exp(-((k - h)**2) / (2 * tau**2))
                weights.append(w)
            weights = torch.stack(weights)
            weights = weights / (weights.sum() + 1e-8)
            for i, k in enumerate(range(max(0, h-s), min(H, h+s+1))):
                Y_smooth[:, h] += weights[i] * Y[:, k]
        return Y_smooth
    
    def forward(self, x):
        B, T, C = x.shape
        
        wavelet_coeffs = self.mwd(x)
        
        H_wtc = self.wtc(wavelet_coeffs, T)
        
        H_mamba = self.tmamba(H_wtc)
        
        H_fpa = self.fpa(H_mamba)
        
        P_wtc = self.output_wtc(H_wtc[:, -1, :])
        P_fpa = self.output_fpa(H_fpa[:, -1, :])
        
        sigma_wtc = self._estimate_uncertainty(H_wtc[:, -1, :], self.output_wtc)
        sigma_fpa = self._estimate_uncertainty(H_fpa[:, -1, :], self.output_fpa)
        
        w_wtc = torch.exp(-sigma_wtc) / (torch.exp(-sigma_wtc) + torch.exp(-sigma_fpa))
        w_fpa = 1 - w_wtc
        
        e_wtc = self.attention_wtc(torch.cat([H_wtc[:, -1, :], P_wtc], dim=-1)).squeeze(-1)
        e_fpa = self.attention_fpa(torch.cat([H_fpa[:, -1, :], P_fpa], dim=-1)).squeeze(-1)
        
        alpha_wtc = torch.sigmoid(self.eta * w_wtc + (1 - self.eta) * torch.softmax(torch.stack([e_wtc, e_fpa]), dim=0)[0])
        alpha_fpa = 1 - alpha_wtc
        
        self.alpha_wtc = alpha_wtc
        self.alpha_fpa = alpha_fpa
        
        Y = alpha_wtc.unsqueeze(-1) * P_wtc + alpha_fpa.unsqueeze(-1) * P_fpa
        
        Y_smooth = self._temporal_smoothing(Y, s=2, tau=1.0)

        return Y_smooth, P_wtc, P_fpa, H_mamba, H_fpa

    def compute_loss(self, Y_pred, Y_true, P_wtc, P_fpa, alpha_wtc, alpha_fpa,
                     H_mamba_freq, Y_true_freq, rho=0.6, alpha=0.2, beta=0.15,
                     gamma=0.1, delta=0.05, eps_s=0.1):
        L_r = self._reconstruction_loss(Y_pred, Y_true, rho)

        L_omega = self._wavelet_consistency_loss(P_wtc, Y_true)

        L_phi = self._frequency_coherence_loss(P_fpa, Y_true, lambda_pi=0.3)

        L_s = self._temporal_smoothness_loss(Y_pred, Y_true, eps_s)

        L_d = self._diversity_loss(alpha_wtc, alpha_fpa)

        total_loss = L_r + alpha * L_omega + beta * L_phi + gamma * L_s + delta * L_d

        return total_loss

    def _reconstruction_loss(self, Y_pred, Y_true, rho):
        l1 = torch.abs(Y_pred - Y_true).mean()
        l2 = ((Y_pred - Y_true) ** 2).mean()
        return rho * l1 + (1 - rho) * l2

    def _wavelet_consistency_loss(self, P_wtc, Y_true):
        loss = 0
        for j in range(1, self.decomp_levels + 1):
            Y_dwt = self._apply_dwt(Y_true, level=j)
            Y_recon = self._apply_idwt(Y_dwt, level=j)
            loss += torch.norm(P_wtc - Y_recon, p=2) ** 2
        return loss / self.num_channels

    def _frequency_coherence_loss(self, P_fpa, Y_true, lambda_pi):
        P_fpa_fft = torch.fft.fft(P_fpa, dim=1)
        Y_true_fft = torch.fft.fft(Y_true, dim=1)

        magnitude_loss = torch.norm(torch.abs(P_fpa_fft) - torch.abs(Y_true_fft), p=2) ** 2
        phase_loss = torch.norm(torch.angle(P_fpa_fft) - torch.angle(Y_true_fft), p=2) ** 2

        return magnitude_loss + lambda_pi * phase_loss

    def _temporal_smoothness_loss(self, Y_pred, Y_true, eps_s):
        pred_diff = Y_pred[:, 1:] - Y_pred[:, :-1]
        true_diff = Y_true[:, 1:] - Y_true[:, :-1]

        diff_norm = torch.norm(pred_diff, p=2, dim=0) - torch.norm(true_diff, p=2, dim=0) - eps_s
        return torch.relu(diff_norm).mean()

    def _diversity_loss(self, alpha_wtc, alpha_fpa):
        entropy = -(alpha_wtc * torch.log(alpha_wtc + 1e-8) + alpha_fpa * torch.log(alpha_fpa + 1e-8))
        return -entropy.mean()

    def _apply_dwt(self, x, level):
        import pywt
        coeffs = []
        for i in range(x.shape[0]):
            c = pywt.wavedec(x[i].cpu().numpy(), 'db4', level=level)
            coeffs.append(c)
        return coeffs

    def _apply_idwt(self, coeffs, level):
        import pywt
        recon = []
        for c in coeffs:
            r = pywt.waverec(c, 'db4')
            recon.append(torch.tensor(r))
        return torch.stack(recon).to(self.output_wtc.weight.device)

