# HCIDRP: A Multi-Task Framework Based on Hypergraph and Causal Inference for Cancer Drug Response Prediction

## 2. Requirements

This project is developed in Python 3.8+ and relies on several core libraries. We recommend creating a dedicated virtual environment using `conda` or `virtualenv`.

To install all necessary dependencies, run:
```bash
pip install torch numpy pandas scikit-learn scipy matplotlib seaborn
```

## 3. Data Preparation Workflow

Before running any experiments, the semi-synthetic causal datasets must be generated.

### Step 1: Set Up Raw Data

Please ensure that your raw data files obtained the following directory structure:

```
HCIDRP/
├── GDSC/
│   └── Data/
│       ├── gene_feature.csv  (or gene_feature.tar)
│       ├── drug_feature.csv
│       └── cell_drug_binary.csv
└── CCLE/
    └── Data/
        ├── gene_feature.csv  (or gene_feature.tar)
        ├── drug_feature.csv
        └── cell_drug_binary.csv
```

### Step 2: Uncompress Feature Files (Important!)

The gene expression data may be provided as a compressed archive. You must uncompress it before proceeding.

Navigate to the respective data directories and uncompress the `gene_feature.tar` file. This will extract the required `gene_feature.csv`.

```bash
# Example for GDSC
cd GDSC/Data/
tar -xvf gene_feature.tar
cd ../../

# Example for CCLE
cd CCLE/Data/
tar -xvf gene_feature.tar
cd ../../
```

### Step 3: Generate Semi-Synthetic Causal Datasets

We provide two scripts to process the raw features from GDSC and CCLE and generate the `.mat` files required for our causal analysis. Please run them from your project's root directory.

**1. Generate Causal Dataset for GDSC:**
```bash
# Assuming your scripts are in the GDSC/ directory
python GDSC/generate_bipartite_causal_data.py
```
This will create `gdsc_bipartite_causal_data.mat` in your root directory.

**2. Generate Causal Dataset for CCLE:**
```bash
# Assuming your scripts are in the GDSC/ directory
python GDSC/generate_bipartite_causal_data_ccle.py
```
This will create `ccle_bipartite_causal_data.mat` in your root directory.

## 4. Guide to Running Experiments

All experiments are executed via the `main_causal.py` script, controlled by command-line arguments.

**Note**: All commands below run on the **GDSC** dataset by default. To run any command on the **CCLE** dataset, simply append the flag: `--data_path ccle_bipartite_causal_data.mat`.

### 4.1 Ablation Studies

These experiments validate the contribution of each core model component.

```bash
# Run the Full Model
python main_causal.py --ablation_type full

# Run the Base Model
python main_causal.py --ablation_type noboth

# Run the model without the Interference module
python main_causal.py --ablation_type nointerference

# Run the model without the Balancing Loss
python main_causal.py --ablation_type nobalance

# Run the model without the causal framework 
python main_causal.py --ablation_type nocausal

# Run the model without the bipartite structure 
python main_causal.py --ablation_type nobipartite

# Run the model with only linear prediction heads
python main_causal.py --ablation_type linear
```

### 4.2 Sensitivity Analysis

#### Hyperparameter Sensitivity
```bash
# Test different Learning Rates
python main_causal.py --lr 1e-3

# Test different Hidden Dimensions
python main_causal.py --h_dim 256

# Test different Number of Layers
python main_causal.py --num_layers 4
```

#### Data Quality Impact
```bash
# Test with 20% feature noise
python main_causal.py --noise_level 0.2

# Test with 30% feature missingness
python main_causal.py --missing_rate 0.3
```

#### Sample Size Impact
```bash
# Use only 40% of the training data
python main_causal.py --sample_ratio 0.4
```

### 4.3 Cold-Start Experiments

These test the model's generalization capability on unseen drugs and cell lines.

```bash
# New Drug Prediction
python main_causal.py --setting new_drug

# New Cell Line Prediction
python main_causal.py --setting new_cell
```

### 4.4 Biological Case Study

This multi-step workflow validates the model's predictions against known EGFR biology.

**Step 1: Prepare Case Study Data**
1.  Download somatic mutation (`OmicsSomaticMutations.csv`) and cell line metadata (`Model.csv`) from the DepMap portal.
2.  Run `dataprocesscase.py` to get a list of EGFR-mutated cell lines.
3.  Run `prepare_case_study_data.py` to generate the final list of LUAD cell lines with their mutation status (`case_study_cell_lines.csv`).

**Step 2: Find Drug ID**
1.  Download the drug information list from the GDSC website.
2.  Run `find_drug_id.py` to get the internal ID for your target drug.
    ```bash
    python find_drug_id.py --name Gefitinib
    ```

**Step 3: Run Final Analysis**
Use the drug ID from the previous step to run the case study analysis.
```bash
# Replace 123632 with the actual ID you found
python run_case_study.py --drug_id 123632
