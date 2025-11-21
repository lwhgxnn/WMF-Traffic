import torch
import numpy as np

def get_dataloader(dataset_name, batch_size=32):
    if dataset_name == 'METR-LA':
        data = load_metr_la()
    elif dataset_name == 'PEMS-BAY':
        data = load_pems_bay()
    elif dataset_name == 'PEMS04':
        data = load_pems04()
    elif dataset_name == 'PEMS08':
        data = load_pems08()
    
    train_data, val_data, test_data = data['train'], data['val'], data['test']
    mean, std = train_data.mean(), train_data.std()
    
    train_data = (train_data - mean) / std
    val_data = (val_data - mean) / std
    test_data = (test_data - mean) / std
    
    train_loader = create_dataloader(train_data, T=12, H=12, batch_size=batch_size)
    val_loader = create_dataloader(val_data, T=12, H=12, batch_size=batch_size)
    test_loader = create_dataloader(test_data, T=12, H=12, batch_size=batch_size)
    
    return train_loader, val_loader, test_loader, mean, std

def load_metr_la():
    data = np.load('./data/METR-LA/metr_la.npz')['data']
    T_total = data.shape[0]
    train_size = int(0.7 * T_total)
    val_size = int(0.1 * T_total)
    
    return {
        'train': data[:train_size],
        'val': data[train_size:train_size+val_size],
        'test': data[train_size+val_size:]
    }

def load_pems_bay():
    data = np.load('./data/PEMS-BAY/pems_bay.npz')['data']
    T_total = data.shape[0]
    train_size = int(0.7 * T_total)
    val_size = int(0.1 * T_total)
    
    return {
        'train': data[:train_size],
        'val': data[train_size:train_size+val_size],
        'test': data[train_size+val_size:]
    }

def load_pems04():
    data = np.load('./data/PEMS04/pems04.npz')['data']
    T_total = data.shape[0]
    train_size = int(0.7 * T_total)
    val_size = int(0.1 * T_total)
    
    return {
        'train': data[:train_size],
        'val': data[train_size:train_size+val_size],
        'test': data[train_size+val_size:]
    }

def load_pems08():
    data = np.load('./data/PEMS08/pems08.npz')['data']
    T_total = data.shape[0]
    train_size = int(0.7 * T_total)
    val_size = int(0.1 * T_total)
    
    return {
        'train': data[:train_size],
        'val': data[train_size:train_size+val_size],
        'test': data[train_size+val_size:]
    }

def create_dataloader(data, T, H, batch_size):
    X_list, Y_list = [], []
    for i in range(len(data) - T - H + 1):
        X_list.append(data[i:i+T])
        Y_list.append(data[i+T:i+T+H])
    
    X = torch.FloatTensor(np.array(X_list))
    Y = torch.FloatTensor(np.array(Y_list))
    
    dataset = torch.utils.data.TensorDataset(X, Y)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

