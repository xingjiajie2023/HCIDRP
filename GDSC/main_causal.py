

import argparse
import numpy as np
import torch
import torch.optim as optim
import scipy.io as sio
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
import random
import sys

from models_causal import BipartiteCausalModel
from causal_utils import compute_causal_loss, evaluate_causal_metrics, evaluate_classification_metrics

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    parser = argparse.ArgumentParser(description="Run Experiments for BCHN")
    # --- 基本参数 ---
    parser.add_argument('--data_path', type=str, default='gdsc_bipartite_causal_data.mat')
    parser.add_argument('--device', type=str, default="cuda:0")
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model_filename', type=str, default='best_model.pth')

   
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--wd', type=float, default=1e-4)
    parser.add_argument('--h_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--alpha_balance', type=float, default=1.0)
    
    parser.add_argument('--setting', type=str, default='warm',
                        choices=['warm', 'new_drug', 'new_cell'],
                        help="Evaluation setting: 'warm' (new combinations), 'new_drug', or 'new_cell' (cold start).")

    args = parser.parse_args()
    set_seed(args.seed)
    print("--- Running Experiment with Parameters: ---")
    print(args)
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    

    print("Loading data from {}...".format(args.data_path))
    data = sio.loadmat(args.data_path)
    
    print("Normalizing input features...")
    cell_scaler, drug_scaler = StandardScaler(), StandardScaler()
    cell_features = torch.from_numpy(cell_scaler.fit_transform(data['cell_features'])).float().to(device)
    drug_features = torch.from_numpy(drug_scaler.fit_transform(data['drug_features'])).float().to(device)
    
    cell_sim = torch.from_numpy(data['cell_sim']).float().to(device)
    drug_sim = torch.from_numpy(data['drug_sim']).float().to(device)
    pair_cell_indices = torch.from_numpy(data['pair_cell_indices'].squeeze()).long().to(device)
    pair_drug_indices = torch.from_numpy(data['pair_drug_indices'].squeeze()).long().to(device)
    Y_true = torch.from_numpy(data['Y_true']).float().to(device)
    treatments = torch.from_numpy(data['treatments'].squeeze()).float().to(device)
    

    print("Splitting data for '{}' setting...".format(args.setting))
    
    if args.setting == 'warm':
        # 标准设置（新组合预测）：随机划分交互对
        indices = np.arange(len(pair_cell_indices))
        idx_train_full, idx_test = train_test_split(indices, test_size=0.2, random_state=args.seed)
        idx_train, idx_val = train_test_split(idx_train_full, test_size=0.25, random_state=args.seed) # 60/20/20 split

    elif args.setting == 'new_drug':
        # 新药物预测：按药物ID划分
        all_drug_ids = torch.unique(pair_drug_indices).cpu().numpy()
        np.random.shuffle(all_drug_ids)
        
        test_drugs_count = int(len(all_drug_ids) * 0.2)
        test_drug_ids = all_drug_ids[:test_drugs_count]
        
        is_test_drug_mask = np.isin(pair_drug_indices.cpu().numpy(), test_drug_ids)
        idx_test = np.where(is_test_drug_mask)[0]
        idx_train_val_pool = np.where(~is_test_drug_mask)[0]
        
        idx_train, idx_val = train_test_split(idx_train_val_pool, test_size=0.25, random_state=args.seed)

    elif args.setting == 'new_cell':
        # 新细胞系预测：按细胞ID划分
        all_cell_ids = torch.unique(pair_cell_indices).cpu().numpy()
        np.random.shuffle(all_cell_ids)
        
        test_cells_count = int(len(all_cell_ids) * 0.2)
        test_cell_ids = all_cell_ids[:test_cells_count]
        
        is_test_cell_mask = np.isin(pair_cell_indices.cpu().numpy(), test_cell_ids)
        idx_test = np.where(is_test_cell_mask)[0]
        idx_train_val_pool = np.where(~is_test_cell_mask)[0]
        
        idx_train, idx_val = train_test_split(idx_train_val_pool, test_size=0.25, random_state=args.seed)
    
    train_dataset = TensorDataset(pair_cell_indices[idx_train], pair_drug_indices[idx_train], treatments[idx_train], Y_true[:, idx_train].T)
    val_dataset = TensorDataset(pair_cell_indices[idx_val], pair_drug_indices[idx_val], treatments[idx_val], Y_true[:, idx_val].T)
    test_dataset = TensorDataset(pair_cell_indices[idx_test], pair_drug_indices[idx_test], treatments[idx_test], Y_true[:, idx_test].T)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # --- 模型初始化 ---
    model = BipartiteCausalModel(
        cell_feat_dim=cell_features.shape[1], 
        drug_feat_dim=drug_features.shape[1],
        h_dim=args.h_dim,
        num_layers=args.num_layers
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best_val_pehe, patience_counter = float('inf'), 0
    
    print("Starting training...")
    sys.stdout.flush()
    
    for epoch in range(args.epochs):
        model.train()
        for cell_idx_b, drug_idx_b, treat_b, y_true_b in train_loader:
            optimizer.zero_grad()
            model_output = model(cell_features, drug_features, cell_sim, drug_sim, cell_idx_b, drug_idx_b)
            loss, _, _ = compute_causal_loss(model_output, y_true_b, treat_b, args.alpha_balance, device)
            loss.backward()
            optimizer.step()
        
        # --- 验证循环 ---
        model.eval()
        val_outputs, val_y_trues = [], []
        with torch.no_grad():
            for cell_idx_b, drug_idx_b, _, y_true_b in val_loader:
                model_output = model(cell_features, drug_features, cell_sim, drug_sim, cell_idx_b, drug_idx_b)
                val_outputs.append(model_output)
                val_y_trues.append(y_true_b)
        
        full_val_output = {k: torch.cat([d[k] for d in val_outputs]) for k in val_outputs[0]}
        full_val_y_true = torch.cat(val_y_trues, dim=0).T
        val_metrics = evaluate_causal_metrics(full_val_output, full_val_y_true, torch.arange(len(full_val_y_true[0])))
        
        if (epoch + 1) % 10 == 0:
            print("Epoch {:04d} Summary | Val PEHE: {:.4f}".format(epoch + 1, val_metrics['pehe']))
            sys.stdout.flush()
            
        if val_metrics['pehe'] < best_val_pehe:
            best_val_pehe, patience_counter = val_metrics['pehe'], 0
            torch.save(model.state_dict(), args.model_filename)
        else:
            patience_counter += 1
        if patience_counter >= args.patience:
            print("Early stopping at epoch {}.".format(epoch + 1))
            sys.stdout.flush()
            break

    # --- 最终测试 ---
    print("\n--- Final Evaluation on Test Set ---")
    sys.stdout.flush()
    
    model.load_state_dict(torch.load(args.model_filename, weights_only=True))
    model.eval()
    test_outputs, test_y_trues = [], []
    with torch.no_grad():
         for cell_idx_b, drug_idx_b, _, y_true_b in test_loader:
            model_output = model(cell_features, drug_features, cell_sim, drug_sim, cell_idx_b, drug_idx_b)
            test_outputs.append(model_output)
            test_y_trues.append(y_true_b)
            
    full_test_output = {k: torch.cat([d[k] for d in test_outputs]) for k in test_outputs[0]}
    full_test_y_true = torch.cat(test_y_trues, dim=0).T
    
    test_idx_mask = torch.arange(len(full_test_y_true[0]))
    
    causal_metrics = evaluate_causal_metrics(full_test_output, full_test_y_true, test_idx_mask)
    print("\n--- Causal Effect Metrics ---")
    print("Final Test PEHE: {:.4f}, R-squared: {:.4f}, ATE Error: {:.4f}, PCC: {:.4f}, SCC: {:.4f}".format(causal_metrics['pehe'], causal_metrics['r2'], causal_metrics['ate_err'], causal_metrics['pcc'], causal_metrics['scc']))
    
    classification_metrics = evaluate_classification_metrics(full_test_output, full_test_y_true, test_idx_mask)
    print("\n--- Binary Classification Metrics (Threshold=0.0) ---")
    print("ACC: {:.4f}, AUC: {:.4f}, AP: {:.4f}, F1: {:.4f}, MCC: {:.4f}".format(classification_metrics['acc'], classification_metrics['auc'], classification_metrics['ap'], classification_metrics['f1'], classification_metrics['mcc']))
    sys.stdout.flush()

if __name__ == '__main__':
    main()