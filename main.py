import torch
import torch.nn as nn
import torch.optim as optim
from models.wmf_traffic import WMFTraffic
from utils.dataloader import get_dataloader
from utils.metrics import compute_mae, compute_rmse, compute_mape

def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    for X, Y in loader:
        X, Y = X.to(device), Y.to(device)
        optimizer.zero_grad()
        Y_pred, P_wtc, P_fpa, H_mamba, H_fpa = model(X)
        
        alpha_wtc = model.alpha_wtc
        alpha_fpa = model.alpha_fpa
        H_mamba_freq = torch.fft.fft(H_mamba, dim=1)
        Y_true_freq = torch.fft.fft(Y, dim=1)
        
        loss = model.compute_loss(Y_pred, Y[:, :, 0], P_wtc, P_fpa, alpha_wtc, alpha_fpa, 
                                  H_mamba_freq, Y_true_freq)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    return total_loss / len(loader)

def validate(model, loader, device, mean, std):
    model.eval()
    mae_list, rmse_list, mape_list = [], [], []
    
    with torch.no_grad():
        for X, Y in loader:
            X, Y = X.to(device), Y.to(device)
            Y_pred, _, _, _, _ = model(X)
            
            Y_pred = Y_pred * std + mean
            Y_true = Y[:, :, 0] * std + mean
            
            mae_list.append(compute_mae(Y_pred, Y_true))
            rmse_list.append(compute_rmse(Y_pred, Y_true))
            mape_list.append(compute_mape(Y_pred, Y_true))
    
    return sum(mae_list)/len(mae_list), sum(rmse_list)/len(rmse_list), sum(mape_list)/len(mape_list)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    dataset_name = 'METR-LA'
    batch_size = 32
    epochs = 100
    lr = 0.001
    
    train_loader, val_loader, test_loader, mean, std = get_dataloader(dataset_name, batch_size)
    
    model = WMFTraffic(num_channels=207, T=12, H=12).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_mae = float('inf')
    
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_mae, val_rmse, val_mape = validate(model, val_loader, device, mean, std)
        
        print(f'Epoch {epoch+1}/{epochs} | Loss: {train_loss:.4f} | MAE: {val_mae:.4f} | RMSE: {val_rmse:.4f} | MAPE: {val_mape:.2f}%')
        
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), 'best_model.pth')
    
    model.load_state_dict(torch.load('best_model.pth'))
    test_mae, test_rmse, test_mape = validate(model, test_loader, device, mean, std)
    print(f'Test Results | MAE: {test_mae:.4f} | RMSE: {test_rmse:.4f} | MAPE: {test_mape:.2f}%')

if __name__ == '__main__':
    main()

