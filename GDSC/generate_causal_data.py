import numpy as np
import pandas as pd
import torch
import scipy.io as sio
import math
def gaussian_normalization(x: torch.Tensor):

    mean = torch.mean(x, dim=0)
    std = torch.std(x, dim=0)
    return torch.div(torch.sub(x, mean.view([1, -1])), std.view([1, -1]))

def euclidean_distance(x: torch.Tensor):

    x_t = torch.mm(x, x.t())
    diag = torch.diag(x_t)
    diag = torch.add(diag.view([-1, 1]), diag.view([1, -1]))
    x = torch.sub(diag, torch.mul(x_t, 2.))
    return torch.sqrt(torch.abs(x)) 

def exponent_similarity(dist: torch.Tensor, mu: float):
    
    denominate = torch.square(torch.tensor(mu, dtype=dist.dtype, device=dist.device))
    dist = torch.div(dist, torch.mul(2, denominate))
    dist = torch.exp(-dist)
    return dist

def calculate_gene_exponent_similarity(x: torch.Tensor, mu: float):
    
    x = gaussian_normalization(x=x)
    x = euclidean_distance(x=x)
    return exponent_similarity(dist=x, mu=mu)
def k_near_graph(sim: torch.Tensor, k: int):
   
    threshold = torch.min(torch.topk(sim, k=k, dim=1).values, dim=1).values.view([-1, 1])
    # sim = torch.where(sim.ge(threshold), 1, torch.zeros_like(sim))
    # sim = sim - torch.eye(sim.shape[0]).to(sim.device)
    
    topk_indices = torch.topk(sim, k=k, dim=1).indices
    return topk_indices

def search_neighbor_hyperedge(node, hyperedge_index):

    arg_idx = np.argwhere(hyperedge_index[0] == node)
    if arg_idx.size == 0:
        return {}
    edges = hyperedge_index[1][arg_idx]
    edges = np.unique(edges)

    hyperedge_neighbors = {}
    for edge_id in edges:
        neighbors_idx = np.argwhere(np.isin(hyperedge_index[1], [edge_id])).reshape(-1)
        neighbors = hyperedge_index[0][neighbors_idx]
        hyperedge_neighbors[edge_id] = neighbors
    return hyperedge_neighbors

def simulate_outcome(features, hyperedge_index, treatments, sim_type='linear', alpha=1.0, beta=1.0):

    n = features.shape[0]
    dim_size = features.shape[1]

    print(f"Simulating outcomes with type='{sim_type}', alpha={alpha}, beta={beta}")

    if sim_type == 'linear':
 
        f_y00 = np.zeros(n)
        
  
        c_ft = 5
        W_t = np.random.normal(loc=0.05, scale=1.0, size=dim_size)
        ites = np.dot(features, W_t) + c_ft
        f_t = np.multiply(treatments, ites)
        
     
        f_s = np.zeros(n, dtype=float)
        for i in range(n):
            if i % 100 == 0:
                print(f"Simulating spillover for node {i}/{n}")
            
            hyperedge_neighbors_i = search_neighbor_hyperedge(i, hyperedge_index)
            if not hyperedge_neighbors_i:
                continue

            sum_f_s_i = 0
            for edge_id in hyperedge_neighbors_i:
                neighbors_ei = hyperedge_neighbors_i[edge_id]
            
                neighbors_ei_noself = neighbors_ei[neighbors_ei != i]
                
                if len(neighbors_ei_noself) > 0:
                   
                    f_s_i_edge = np.mean(np.multiply(treatments[neighbors_ei_noself], ites[neighbors_ei_noself]))
                    sum_f_s_i += f_s_i_edge
            
         
            if len(hyperedge_neighbors_i) > 0:
                 f_s[i] = sum_f_s_i / len(hyperedge_neighbors_i)
    
    else: 
        raise NotImplementedError("Quadratic simulation not implemented in this example.")
    
  
    noise = np.random.normal(0, 1, size=n)
    w_noise = 0.1
    
    y0 = f_y00 + beta * f_s
    
 
    y1 = f_y00 + alpha * ites + beta * f_s

    Y_true = np.array([y0, y1])


    y_obs = np.where(treatments > 0, y1 + w_noise * noise, y0 + w_noise * noise) # 为观测结果添加噪声
    
    print("Simulation finished.")
    return {'outcomes': y_obs, 'Y_true': Y_true}
if __name__ == '__main__':
    
    HyperCasual_DATA_DIR = "./"
    OUTPUT_FILE = "gdsc_causal_data.mat"
    K_NEIGHBORS = 11 
    SIM_TYPE = 'linear' 
    ALPHA = 1.0 
    BETA = 1.0  
    print("Loading real features from HyperCasual project...")
    try:
        exprs_df = pd.read_csv(HyperCasual_DATA_DIR + "gene_feature.csv", index_col=0, header=0)
        features_np = np.array(exprs_df, dtype=np.float32)
        cell_lines = exprs_df.index.tolist()
        num_cells = len(cell_lines)
        print(f"Loaded {num_cells} cell lines with {features_np.shape[1]} features.")
    except FileNotFoundError:
        print(f"Error: gene_feature.csv not found in '{HyperCasual_DATA_DIR}'.")
        print("Please place the required HyperCasual data files in the correct directory.")
        exit()

    features_torch = torch.from_numpy(features_np)

    print(f"Building hypergraph based on cell line similarity (k={K_NEIGHBORS})...")
    cell_sim = calculate_gene_exponent_similarity(x=features_torch, mu=3)
    
  
    topk_indices = k_near_graph(cell_sim, k=K_NEIGHBORS)

    edge_idx_node = []
    edge_idx_edge = []
    current_edge_id = 0
    for i in range(num_cells):
     
        hyperedge_nodes = topk_indices[i].tolist()
        if i not in hyperedge_nodes: 
             hyperedge_nodes[0] = i 
        
        edge_idx_node.extend(hyperedge_nodes)
        edge_idx_edge.extend([current_edge_id] * K_NEIGHBORS)
        current_edge_id += 1

    hyperedge_index = np.array([edge_idx_node, edge_idx_edge])
    print(f"Hypergraph constructed with {current_edge_id} hyperedges.")

 
    print("Simulating treatment assignments T...")

    treatments = (np.random.rand(num_cells) > 0.5).astype(int)
    print(f"Generated {np.sum(treatments)} treated units and {num_cells - np.sum(treatments)} control units.")


    simulation_results = simulate_outcome(
        features=features_np,
        hyperedge_index=hyperedge_index,
        treatments=treatments,
        sim_type=SIM_TYPE,
        alpha=ALPHA,
        beta=BETA
    )

   
    final_data = {
        'features': features_np,                   
        'treatments': treatments,                 
        'outcomes': simulation_results['outcomes'], 
        'Y_true': simulation_results['Y_true'],   
        'hyperedge_index': hyperedge_index,       
        'parameter': {
            'sim_type': SIM_TYPE, 
            'alpha': ALPHA, 
            'beta': BETA
        }
    }
    
    print(f"Saving final dataset to '{OUTPUT_FILE}'...")
    sio.savemat(OUTPUT_FILE, final_data)
    print("Done!")