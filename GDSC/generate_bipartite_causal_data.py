import numpy as np
import pandas as pd
import torch
import scipy.io as sio
from tqdm import tqdm
from sklearn.decomposition import PCA # <--- 导入PCA工具

def calculate_gene_exponent_similarity(x):
    
    mean = torch.mean(x, dim=0)
    std = torch.std(x, dim=0)
    std[std == 0] = 1
    x_normalized = torch.div(torch.sub(x, mean.view([1, -1])), std.view([1, -1]))
    
    x_t = torch.mm(x_normalized, x_normalized.t())
    diag = torch.diag(x_t)
    diag = torch.add(diag.view([-1, 1]), diag.view([1, -1]))
    dist = torch.sub(diag, torch.mul(x_t, 2.))
    dist = torch.sqrt(torch.abs(dist))
    
    mu = torch.tensor(3.0, dtype=dist.dtype, device=dist.device)
    denominate = torch.square(mu)
    dist = torch.div(dist, torch.mul(2, denominate))
    return torch.exp(-dist)

def torch_corr_x_y_jaccard(tensor1, tensor2):
   
    intersection = torch.matmul(tensor1, tensor2.T)
    sum_tensor1 = torch.sum(tensor1, dim=1).unsqueeze(1)
    sum_tensor2 = torch.sum(tensor2, dim=1).unsqueeze(0)
    union = sum_tensor1 + sum_tensor2 - intersection
    union[union == 0] = 1e-9
    return intersection / union

def jaccard_coef(tensor: torch.Tensor):
    
    binary_tensor = tensor.clone()
    binary_tensor[binary_tensor != 0] = 1
    jaccard = torch_corr_x_y_jaccard(binary_tensor, binary_tensor)
    return jaccard


def simulate_bipartite_outcome(cell_features, drug_features, adj_matrix, cell_sim, drug_sim, 
                               alpha=1.0, beta=0.2, gamma=0.2):

    num_cells, cell_feat_dim = cell_features.shape
    num_drugs, drug_feat_dim = drug_features.shape
    
    print("Simulating bipartite outcomes with normalized effects...")
    
    W_cell_ite = np.random.normal(0, 1, size=(cell_feat_dim, 1))
    W_drug_ite = np.random.normal(0, 1, size=(drug_feat_dim, 1))
    
    base_ite_cell = np.dot(cell_features, W_cell_ite).squeeze()
    base_ite_drug = np.dot(drug_features, W_drug_ite).squeeze()
    
    base_ite_cell = (base_ite_cell - base_ite_cell.mean()) / base_ite_cell.std()
    base_ite_drug = (base_ite_drug - base_ite_drug.mean()) / base_ite_drug.std()
    
    spillover_cell = np.dot(cell_sim, base_ite_cell)
    spillover_drug = np.dot(drug_sim, base_ite_drug)
    
    spillover_cell = (spillover_cell - spillover_cell.mean()) / spillover_cell.std()
    spillover_drug = (spillover_drug - spillover_drug.mean()) / spillover_drug.std()

    Y0 = np.zeros_like(adj_matrix)
    Y1 = np.zeros_like(adj_matrix)
    
    cell_indices, drug_indices = np.where(adj_matrix > 0)
    
    print(f"Generating outcomes for {len(cell_indices)} observed pairs...")
    for i in tqdm(range(len(cell_indices))):
        c_idx, d_idx = cell_indices[i], drug_indices[i]
        
        y0_base = 0
        ite = (base_ite_cell[c_idx] + base_ite_drug[d_idx])
        spillover = beta * spillover_cell[c_idx] + gamma * spillover_drug[d_idx]
        
        Y0[c_idx, d_idx] = y0_base + spillover
        Y1[c_idx, d_idx] = y0_base + alpha * ite + spillover
        
    noise = np.random.normal(0, 0.2, size=adj_matrix.shape)
    Y0 += noise
    Y1 += noise
        
    print("Simulation finished.")
    return Y0, Y1


if __name__ == '__main__':
    DATA_DIR = "./Data/" 
    OUTPUT_FILE = "gdsc_bipartite_causal_data.mat"
    
    print("Loading real data from HyperCasual project...")
    cell_exprs_df = pd.read_csv(DATA_DIR + "gene_feature.csv", index_col=0, header=0)
    drug_finger_df = pd.read_csv(DATA_DIR + "drug_feature.csv", index_col=0, header=0)
    adj_df = pd.read_csv(DATA_DIR + "cell_drug_binary.csv", index_col=0, header=0)
    
    try:
        adj_df.columns = adj_df.columns.astype(int)
    except ValueError:
        pass

    common_cells = cell_exprs_df.index.intersection(adj_df.index)
    common_drugs = drug_finger_df.index.intersection(adj_df.columns)
    
    cell_exprs_df = cell_exprs_df.loc[common_cells]
    drug_finger_df = drug_finger_df.loc[common_drugs]
    adj_df = adj_df.loc[common_cells, common_drugs]
    
  
    N_COMPONENTS = 256 
    print(f"Applying PCA to cell features, reducing to {N_COMPONENTS} components...")
    pca = PCA(n_components=N_COMPONENTS)
  
    cell_features_pca = pca.fit_transform(cell_exprs_df.values)
    print(f"Explained variance by {N_COMPONENTS} components: {np.sum(pca.explained_variance_ratio_):.4f}")
    
  
    cell_features = cell_features_pca.astype(np.float32)


    drug_features = drug_finger_df.values.astype(np.float32)
    adj_matrix = adj_df.values.astype(np.float32)

    print(f"\nNumber of positive interactions found after alignment: {np.sum(adj_matrix > 0)}")

    print("Building similarity matrices...")
  
    cell_sim = calculate_gene_exponent_similarity(torch.from_numpy(cell_features)).numpy()
    drug_sim = jaccard_coef(torch.from_numpy(drug_features)).numpy()

    Y0, Y1 = simulate_bipartite_outcome(cell_features, drug_features, adj_matrix, cell_sim, drug_sim)

  
    cell_indices, drug_indices = np.where(adj_matrix > 0)
    
    print("Randomly assigning binary treatments (0 or 1) to observed pairs...")
    np.random.seed(42)
    binary_treatments = (np.random.rand(len(cell_indices)) > 0.5).astype(float)
    
    num_treated = np.sum(binary_treatments)
    num_control = len(binary_treatments) - num_treated
    print(f"Generated {num_treated} treated units and {num_control} control units.")



    final_data = {
        'cell_features': cell_features, 
        'drug_features': drug_features,
        'cell_sim': cell_sim,
        'drug_sim': drug_sim,
        'adj_matrix': adj_matrix,
        'pair_cell_indices': cell_indices,
        'pair_drug_indices': drug_indices,
        'Y_true': np.stack([Y0[cell_indices, drug_indices], Y1[cell_indices, drug_indices]], axis=0),
        'treatments': binary_treatments,
    }
    
    print(f"Saving final bipartite dataset to '{OUTPUT_FILE}'...")
    sio.savemat(OUTPUT_FILE, final_data)
    print("Data generation complete!")