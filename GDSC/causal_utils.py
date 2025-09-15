import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, f1_score, matthews_corrcoef

def pdist(sample_1, sample_2, norm=2, eps=1e-5):
    n_1, n_2 = sample_1.size(0), sample_2.size(0)
    norm = float(norm)
    if norm == 2.:
        norms_1 = torch.sum(sample_1**2, dim=1, keepdim=True)
        norms_2 = torch.sum(sample_2**2, dim=1, keepdim=True)
        norms = (norms_1.expand(n_1, n_2) + norms_2.transpose(0, 1).expand(n_1, n_2))
        distances_squared = norms - 2 * sample_1.mm(sample_2.t())
        return torch.sqrt(eps + torch.abs(distances_squared))
    else:
        raise NotImplementedError

def wasserstein(x, y, device, p=0.5, lam=10, its=10):
    nx, ny = x.shape[0], y.shape[0]
    if nx == 0 or ny == 0: return torch.tensor(0.0).to(device)
    x, y = x.squeeze(), y.squeeze()
    M = pdist(x, y)
    M_mean = torch.mean(M)
    M_drop = M if nx * ny == 0 else F.dropout(M, 10.0 / (nx * ny))
    delta = torch.max(M_drop).cpu().detach()
    eff_lam = (lam / M_mean).cpu().detach() if M_mean != 0 else lam
    Mt = M
    row = delta * torch.ones(M[0:1, :].shape).to(device)
    col = torch.cat([delta * torch.ones(M[:, 0:1].shape).to(device), torch.zeros((1, 1)).to(device)], 0)
    Mt = torch.cat([M, row], 0)
    Mt = torch.cat([Mt, col], 1)
    a = torch.cat([p * torch.ones((nx, 1)) / nx, (1 - p) * torch.ones((1, 1))], 0).to(device)
    b = torch.cat([(1 - p) * torch.ones((ny, 1)) / ny, p * torch.ones((1, 1))], 0).to(device)
    Mlam = eff_lam * Mt
    temp_term = torch.ones(1, device=device) * 1e-6
    K = torch.exp(-Mlam) + temp_term
    ainvK = K / a
    u = a
    for i in range(its):
        u = 1.0 / (ainvK.matmul(b / torch.t(torch.t(u).matmul(K))))
    v = b / (torch.t(torch.t(u).matmul(K)))
    E = u * (torch.t(v) * K).detach() * Mt
    return 2 * torch.sum(E)

def compute_causal_loss(model_output, Y_true, treatments, alpha_balance=0.1, device='cpu'):
    y1_pred = model_output['y1_pred']
    y0_pred = model_output['y0_pred']
    y_factual_pred = torch.where(treatments > 0, y1_pred, y0_pred)
    
    # --- 修正：Y_true 在训练时形状为 [batch_size, 2]，需用 [:, 0] 和 [:, 1] 索引 ---
    y_factual_true = torch.where(treatments > 0, Y_true[:, 1], Y_true[:, 0])
    
    loss_mse = F.mse_loss(y_factual_pred, y_factual_true)
    rep_z = model_output['rep_z']
    idx_treated = (treatments > 0).nonzero(as_tuple=False).squeeze(dim=-1)
    idx_control = (treatments < 1).nonzero(as_tuple=False).squeeze(dim=-1)
    rep_z_treated, rep_z_control = rep_z[idx_treated], rep_z[idx_control]
    loss_balance = wasserstein(rep_z_treated, rep_z_control, device=device)
    total_loss = loss_mse + alpha_balance * loss_balance
    return total_loss, loss_mse, loss_balance

def evaluate_causal_metrics(model_output, Y_true, idx_mask):
    # 注意：这里的Y_true形状为[2, N]，所以索引方式[0]和[1]是正确的
    y1_pred, y0_pred = model_output['y1_pred'][idx_mask], model_output['y0_pred'][idx_mask]
    Y_true_masked = Y_true[:, idx_mask]
    ite_pred, ite_true = y1_pred - y0_pred, Y_true_masked[1] - Y_true_masked[0]
    pehe = torch.sqrt(torch.mean(torch.square(ite_true - ite_pred)))
    ate_err = torch.abs(torch.mean(ite_true) - torch.mean(ite_pred))
    var_ite_true = torch.var(ite_true)
    r2_ite = 0.0 if var_ite_true == 0 else (1 - (torch.mean(torch.square(ite_true - ite_pred)) / var_ite_true)).item()
    ite_pred_np, ite_true_np = ite_pred.detach().cpu().numpy(), ite_true.detach().cpu().numpy()
    if len(ite_pred_np) < 2: return {'pehe': pehe.item(), 'ate_err': ate_err.item(), 'pcc': 0.0, 'scc': 0.0, 'r2': r2_ite}
    pcc_ite, scc_ite = pearsonr(ite_pred_np, ite_true_np)[0], spearmanr(ite_pred_np, ite_true_np)[0]
    return {'pehe': pehe.item(), 'ate_err': ate_err.item(), 'pcc': pcc_ite if not np.isnan(pcc_ite) else 0.0, 'scc': scc_ite if not np.isnan(scc_ite) else 0.0, 'r2': r2_ite}

def evaluate_classification_metrics(model_output, Y_true, idx_mask, threshold=0.0):
    y1_pred, y0_pred = model_output['y1_pred'][idx_mask], model_output['y0_pred'][idx_mask]
    Y_true_masked = Y_true[:, idx_mask]
    ite_pred, ite_true = y1_pred - y0_pred, Y_true_masked[1] - Y_true_masked[0]
    y_pred_binary, y_true_binary = (ite_pred > threshold).int(), (ite_true > threshold).int()
    y_true_np, y_pred_np, ite_pred_scores_np = y_true_binary.cpu().numpy(), y_pred_binary.cpu().numpy(), ite_pred.cpu().numpy()
    acc, f1, mcc = accuracy_score(y_true_np, y_pred_np), f1_score(y_true_np, y_pred_np), matthews_corrcoef(y_true_np, y_pred_np)
    if len(np.unique(y_true_np)) < 2:
        auc, ap = 0.5, 0.5
    else:
        auc, ap = roc_auc_score(y_true_np, ite_pred_scores_np), average_precision_score(y_true_np, ite_pred_scores_np)
    return {'acc': acc, 'auc': auc, 'ap': ap, 'f1': f1, 'mcc': mcc}