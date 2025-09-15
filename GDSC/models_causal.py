

import torch
import torch.nn as nn
import torch.nn.functional as F

def build_mlp(input_dim, output_dim, hidden_dim, num_layers, dropout_rate=0.5):
    """一个动态构建MLP的辅助函数"""
    layers = []
    # 至少需要2层（输入层 -> 输出层）
    if num_layers < 2:
        raise ValueError("num_layers must be at least 2.")
    
    # 输入层
    layers.append(nn.Linear(input_dim, hidden_dim))
    layers.append(nn.BatchNorm1d(hidden_dim))
    layers.append(nn.ReLU())
    layers.append(nn.Dropout(dropout_rate))
    
    # 动态添加隐藏层
    for _ in range(num_layers - 2):
        layers.append(nn.Linear(hidden_dim, hidden_dim))
        layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout_rate))
        
    # 输出层
    layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)


class BipartiteHyperAgg(nn.Module):
    def __init__(self, cell_feat_dim, drug_feat_dim, out_dim):
        super(BipartiteHyperAgg, self).__init__()
        self.w_c = nn.Linear(cell_feat_dim, out_dim)
        self.w_d = nn.Linear(drug_feat_dim, out_dim)

    def forward(self, z_cell_all, z_drug_all, cell_sim, drug_sim):
        p_cell = F.relu(self.w_c(torch.matmul(cell_sim, z_cell_all)))
        p_drug = F.relu(self.w_d(torch.matmul(drug_sim, z_drug_all)))
        return p_cell, p_drug


class BipartiteCausalModel(nn.Module):
    def __init__(self, cell_feat_dim, drug_feat_dim, h_dim=128, p_dim=64, num_layers=3):
        super(BipartiteCausalModel, self).__init__()
        self.phi_cell = nn.Sequential(nn.Linear(cell_feat_dim, h_dim), nn.BatchNorm1d(h_dim), nn.ReLU())
        self.phi_drug = nn.Sequential(nn.Linear(drug_feat_dim, h_dim), nn.BatchNorm1d(h_dim), nn.ReLU())
        self.interference_module = BipartiteHyperAgg(h_dim, h_dim, p_dim)
        pred_in_dim = h_dim * 2 + p_dim * 2
        self.out_t1 = build_mlp(pred_in_dim, 1, h_dim, num_layers)
        self.out_t0 = build_mlp(pred_in_dim, 1, h_dim, num_layers)

    def forward(self, cell_features, drug_features, cell_sim, drug_sim, pair_cell_indices, pair_drug_indices):
        z_cell_all, z_drug_all = self.phi_cell(cell_features), self.phi_drug(drug_features)
        p_cell_all, p_drug_all = self.interference_module(z_cell_all, z_drug_all, cell_sim, drug_sim)
        z_cell_pairs, z_drug_pairs = z_cell_all[pair_cell_indices], z_drug_all[pair_drug_indices]
        p_cell_pairs, p_drug_pairs = p_cell_all[pair_cell_indices], p_drug_all[pair_drug_indices]
        rep_for_pred = torch.cat([z_cell_pairs, z_drug_pairs, p_cell_pairs, p_drug_pairs], dim=1)
        y1_pred, y0_pred = self.out_t1(rep_for_pred).squeeze(), self.out_t0(rep_for_pred).squeeze()
        rep_z_pairs = torch.cat([z_cell_pairs, z_drug_pairs], dim=1)
        return {'y1_pred': y1_pred, 'y0_pred': y0_pred, 'rep_z': rep_z_pairs}


class BipartiteCausalModel_NoInterference(nn.Module):
    def __init__(self, cell_feat_dim, drug_feat_dim, h_dim=128, p_dim=64, num_layers=3):
        super(BipartiteCausalModel_NoInterference, self).__init__()
        self.phi_cell = nn.Sequential(nn.Linear(cell_feat_dim, h_dim), nn.BatchNorm1d(h_dim), nn.ReLU())
        self.phi_drug = nn.Sequential(nn.Linear(drug_feat_dim, h_dim), nn.BatchNorm1d(h_dim), nn.ReLU())
        pred_in_dim = h_dim * 2
        self.out_t1 = build_mlp(pred_in_dim, 1, h_dim, num_layers)
        self.out_t0 = build_mlp(pred_in_dim, 1, h_dim, num_layers)

    def forward(self, cell_features, drug_features, cell_sim, drug_sim, pair_cell_indices, pair_drug_indices):
        z_cell_all, z_drug_all = self.phi_cell(cell_features), self.phi_drug(drug_features)
        z_cell_pairs, z_drug_pairs = z_cell_all[pair_cell_indices], z_drug_all[pair_drug_indices]
        rep_for_pred = torch.cat([z_cell_pairs, z_drug_pairs], dim=1)
        y1_pred, y0_pred = self.out_t1(rep_for_pred).squeeze(), self.out_t0(rep_for_pred).squeeze()
        rep_z_pairs = torch.cat([z_cell_pairs, z_drug_pairs], dim=1)
        return {'y1_pred': y1_pred, 'y0_pred': y0_pred, 'rep_z': rep_z_pairs}


# --- 已补全所有消融实验模型 ---

class BipartiteCausalModel_LinearHead(BipartiteCausalModel):
    """使用线性预测头的模型 (BCHN-LinearOnly)"""
    # --- 补全：接受 h_dim 和 num_layers ---
    def __init__(self, cell_feat_dim, drug_feat_dim, h_dim=128, p_dim=64, num_layers=3):
        # 将参数传递给父类，以正确构建编码器
        super().__init__(cell_feat_dim, drug_feat_dim, h_dim=h_dim, p_dim=p_dim, num_layers=num_layers)
        pred_in_dim = h_dim * 2 + p_dim * 2
        # 替换为简单的线性层
        self.out_t1 = nn.Linear(pred_in_dim, 1)
        self.out_t0 = nn.Linear(pred_in_dim, 1)

class PredictiveModel(nn.Module):
    """纯预测模型，不含因果推断结构 (BCHN-NoCausal)"""
    # --- 补全：接受 h_dim 和 num_layers ---
    def __init__(self, cell_feat_dim, drug_feat_dim, h_dim=128, num_layers=3):
        super(PredictiveModel, self).__init__()
        self.phi_cell = nn.Sequential(nn.Linear(cell_feat_dim, h_dim), nn.BatchNorm1d(h_dim), nn.ReLU())
        self.phi_drug = nn.Sequential(nn.Linear(drug_feat_dim, h_dim), nn.BatchNorm1d(h_dim), nn.ReLU())
        pred_in_dim = h_dim * 2
        # 使用 build_mlp 构建预测头
        self.prediction_head = build_mlp(pred_in_dim, 1, h_dim, num_layers)

    def forward(self, cell_features, drug_features, cell_sim, drug_sim, pair_cell_indices, pair_drug_indices):
        z_cell_all, z_drug_all = self.phi_cell(cell_features), self.phi_drug(drug_features)
        z_cell_pairs, z_drug_pairs = z_cell_all[pair_cell_indices], z_drug_all[pair_drug_indices]
        rep_for_pred = torch.cat([z_cell_pairs, z_drug_pairs], dim=1)
        prediction = self.prediction_head(rep_for_pred).squeeze()
        return prediction

class HomogeneousCausalModel(BipartiteCausalModel_NoInterference):
    """使用同质编码器的模型 (BCHN-NoBipartite)"""
    # --- 补全：接受 h_dim 和 num_layers ---
    def __init__(self, common_feat_dim, h_dim=128, p_dim=64, num_layers=3):
        # 将参数传递给父类
        super().__init__(cell_feat_dim=common_feat_dim, drug_feat_dim=common_feat_dim, h_dim=h_dim, p_dim=p_dim, num_layers=num_layers)
        # 创建一个共享的编码器
        self.phi_shared = nn.Sequential(nn.Linear(common_feat_dim, h_dim), nn.BatchNorm1d(h_dim), nn.ReLU())
        # 移除独立的编码器
        del self.phi_cell
        del self.phi_drug

    def forward(self, cell_features, drug_features, cell_sim, drug_sim, pair_cell_indices, pair_drug_indices):
        # 使用共享编码器
        z_cell_all = self.phi_shared(cell_features)
        z_drug_all = self.phi_shared(drug_features)
        z_cell_pairs, z_drug_pairs = z_cell_all[pair_cell_indices], z_drug_all[pair_drug_indices]
        rep_for_pred = torch.cat([z_cell_pairs, z_drug_pairs], dim=1)
        y1_pred, y0_pred = self.out_t1(rep_for_pred).squeeze(), self.out_t0(rep_for_pred).squeeze()
        rep_z_pairs = torch.cat([z_cell_pairs, z_drug_pairs], dim=1)
        return {'y1_pred': y1_pred, 'y0_pred': y0_pred, 'rep_z': rep_z_pairs}