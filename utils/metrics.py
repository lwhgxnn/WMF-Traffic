import torch

def compute_mae(pred, true):
    return torch.abs(pred - true).mean().item()

def compute_rmse(pred, true):
    return torch.sqrt(((pred - true) ** 2).mean()).item()

def compute_mape(pred, true):
    return (torch.abs((pred - true) / (true + 1e-8)) * 100).mean().item()

