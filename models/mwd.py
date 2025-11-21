import torch
import torch.nn as nn
import numpy as np
import pywt

class MultiScaleWaveletDecomposition(nn.Module):
    def __init__(self, decomp_levels=3, wavelet='db4', padding='symmetric'):
        super().__init__()
        self.L = decomp_levels
        self.wavelet = pywt.Wavelet(wavelet)
        self.padding = padding
    
    def forward(self, x):
        B, T, C = x.shape
        wavelet_coeffs = []
        
        for c in range(C):
            x_channel = x[:, :, c]
            coeffs_list = []
            
            for b in range(B):
                A_j = x_channel[b].cpu().numpy()
                coeffs = {'A_0': A_j}
                
                for j in range(1, self.L + 1):
                    A_prev = coeffs[f'A_{j-1}']
                    cA, cD = pywt.dwt(A_prev, self.wavelet, mode=self.padding)
                    coeffs[f'A_{j}'] = cA
                    coeffs[f'D_{j}'] = cD
                    
                    E_j = np.linalg.norm(cD) ** 2
                    coeffs[f'E_{j}'] = E_j / (np.linalg.norm(A_prev) ** 2)
                
                coeffs_list.append(coeffs)
            
            wavelet_coeffs.append(coeffs_list)
        
        return wavelet_coeffs

