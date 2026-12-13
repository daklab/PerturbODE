import torch
import numpy as np
import anndata as ad
import scanpy as sc
import pandas as pd
import random
import os
import os
import logging
import json
from scipy.sparse import issparse
from constants import *


if use_cuda == True:
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = "expandable_segments:True"

def set_all_seeds(seed):
  random.seed(seed)
  os.environ['PYTHONHASHSEED'] = str(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed(seed)
  torch.backends.cudnn.deterministic = True
  print("All Seeds Set Successfully.")

def read_data(file_path):
    TF_Atlas = ad.read_h5ad(file_path, backed='r')
    TF_Atlas = TF_Atlas.to_memory()
    return TF_Atlas




def load_tf_atlas(file_path, N_genes = 500, trajectory_inference = False , heldout_TF = ['HOXD12'], boot = False, generalizability = False, percentage_interv = 1):
    GRN8_genes = ['CDX1', 'CDX2','HOXD11' ,'CDX4', 'HOXB7', 'HOXC9', 'HOXC10' ,'HOXD9' , 'HOXA10', 'HOXC11', 'HOXC12' , 'HOXD12', 'HOXC13'] 
    GRN4_genes = ['GRHL1', 'GRHL3', 'TFAP2C', 'TEAD1', 'TEAD2', 'TEAD3', 'TEAD4']
    GRN5_genes = ['FLI1','JUNB', 'JUN', 'JUND', 'ETV2']
    GRN_evaluated = GRN4_genes + GRN5_genes + GRN8_genes

    #marker genes in the Anterior Posterior Axis
    Anterior_Posterior_genes = ['SHH','HOXD4', 'HOXD12', 'HOXD10', 'HOXD3', 'HOXD8', 'HOXD11', 'HOXD13', 'HOXD9', 'HOXD1','BMP2', 'TBX2', 'TBX3', 'SALL1', 'SALL2', 'SALL3', 'SALL4','OTX2']
    Endothelial_genes = ['PECAM1', 'CDH5', 'VWF', 'KDR', 'FLT1', 'TEK', 'CLDN5']
    Trophoblasts_genes = ['KRT7', 'HLA-G', 'TFAP2C', 'GATA3', 'MMP2', 'CSH1']

    marker_genes = list(set(Anterior_Posterior_genes+Endothelial_genes+Trophoblasts_genes))

    
    TF_Atlas = read_data(file_path)
    
    sc.pp.log1p(TF_Atlas)

    matching_strings_mCherry = [tf_string for tf_string in TF_Atlas.obs['TF'] if 'mCherry' == tf_string.split('-')[-1]]
    df_mCherry = pd.DataFrame({'TF': matching_strings_mCherry})
    adata_objects_mCherry = ad.AnnData(obs=df_mCherry)

    initial_dist = TF_Atlas[TF_Atlas.obs['TF'].isin(adata_objects_mCherry.obs['TF'])]

    
    tf_list = list(TF_Atlas.obs['Group'].unique())
    tf_list.remove('mCherry')


    #TFs_cell_types = list(set(marker_genes+GRN_evaluated))
    #TFs_for_highly_variable_genes = list(set(TFs_cell_types) & set(tf_list))

    if boot or generalizability: 
        tf_list = GRN_evaluated
    else:
        #truncate TF_list for ablation studies 
        new_size = int(len(tf_list) * percentage_interv)
        tf_list = random.sample(tf_list, new_size)
        TFs_for_highly_variable_genes = tf_list


    #genes to be enforced into the expression vector 
    enforced_expression_space_genes = list(set(tf_list + marker_genes + GRN_evaluated))


    tf_list_train_validation = [tf for tf in tf_list if tf not in heldout_TF]
    GRN_train = [tf for tf in GRN_evaluated if tf not in heldout_TF]
    if trajectory_inference:
        GRN_test = heldout_TF
    else:
        GRN_test = []


    logging.info("GRN Analysis. GRN genes valuated: ")
    for tf in GRN_evaluated:
        logging.info(tf)


    dfs = {}
    adata_objects = {}

    for tf in tf_list:
        matching_strings = [tf_string for tf_string in TF_Atlas.obs['TF'] if tf == tf_string.split('-')[-1]]
        df = pd.DataFrame({'TF': matching_strings})
        dfs[tf] = df
        adata_objects[tf] = ad.AnnData(obs=df)

    #Setting up a dictionary with the filtered data
    filtered_data_dict = {}

    for tf in tf_list:
        filtered_data_dict[tf] = TF_Atlas[TF_Atlas.obs['TF'].isin(adata_objects[tf].obs['TF'])]

    if boot or generalizability:
        top_genes_final = list(set(enforced_expression_space_genes))
        top_genes_updated = pd.Index(top_genes_final)

        logging.info("There are %.2f genes selected for evaluation." %
                    (len(top_genes_updated)))

    else: 
        #Find the N number of most variable genes with all_filtered_data_log
        #deepcopy(all_filtered_data) to avoid overallocation of memory (rather than deepcopying TF_ATLAS)
        all_filtered_data_log = ad.concat([filtered_data_dict[tf] for tf in tf_list], axis=0)

        all_filtered_data_highly_variable = ad.concat([filtered_data_dict[tf] for tf in TFs_for_highly_variable_genes], axis=0)

        
        sc.pp.highly_variable_genes(all_filtered_data_highly_variable, flavor='seurat', n_top_genes=N_genes)


        top_genes = all_filtered_data_log.var_names[all_filtered_data_highly_variable.var['highly_variable']]

        top_genes_list = list(top_genes)

        top_genes_list.extend(enforced_expression_space_genes)


        #make the list unique
        top_genes_final = list(set(top_genes_list))
        top_genes_updated = pd.Index(top_genes_final)

        logging.info("There are %.2f genes selected for evaluation." %
                    (len(top_genes_updated)))


    #Get a list of TFs with more than 100 cells. These TFs are validation TFs 
    tf_val = []
    for tf in filtered_data_dict:
        if len(filtered_data_dict[tf]) >= 100:
            tf_val.append(tf)


    valid_genes = [gene for gene in top_genes_updated if gene in TF_Atlas.var_names]
    TF_Atlas_filtered = TF_Atlas[:, valid_genes]
    TF_Atlas_filtered.write("/gpfs/commons/home/zlin/knowles_lab/zlin/PerturbODE_final/src/data/tf_atlas/tf_atlas_hvg_filter.h5ad")


    
    #The list TFs that are all zeroes after scaling down to N most variable genes
    all_zeroes_tf = []

    filtered_data_dict_valid_genes = {}

    for tf in filtered_data_dict:
        adata = filtered_data_dict[tf]

        valid_genes = [gene for gene in top_genes_updated if gene in adata.var_names]

        #Scale down the cells to N most variable genes
        adata_filtered = adata[:, valid_genes]

        #Make sure it is not a cluster of zeroes        
        all_same = np.all(adata_filtered.X == 0)
        if all_same == True:
            all_zeroes_tf.append(tf)
            continue

        filtered_data_dict_valid_genes[tf] = adata_filtered

    initial_dist = initial_dist[:, valid_genes]
    valid_genes_index_dict = {gene: index for index, gene in enumerate(valid_genes)}


    train_dict = {}
    test_dict = {}
    validation_dict = {}


    #Set up training and validation for revolver training 
    tf_val = list(set(tf_val) - set(all_zeroes_tf))

    
    for tf, adata in filtered_data_dict_valid_genes.items():
        if tf in tf_list_train_validation:
            if tf in tf_val: #For TFs that have more than 100 cells and not GRN genes
                indices = np.random.permutation(adata.shape[0])
                
                train_end = int(0.8 * adata.shape[0])  # Now using 80% of the data for training
                
                train_indices = indices[:train_end]
                validation_indices = indices[train_end:]  # The remaining 20% for validation
                
                train_dict[tf] = adata[train_indices].copy()
                validation_dict[tf] = adata[validation_indices].copy()
            else: 
                train_dict[tf] = adata.copy()
        if tf in GRN_test:
            test_dict[tf] = adata.copy()

    return initial_dist, train_dict, test_dict, validation_dict, valid_genes_index_dict, GRN_train, GRN_test
        
  

def load_data_stable(file_path, interv_file, heldout_interv = []):
    adata = read_data(file_path)

    adata.X = adata.X.toarray() if issparse(adata.X) else adata.X

    train_dict = {}
    validation_dict = {}
    test_dict = {}

    with open(interv_file, 'r') as json_file:
        over_expression_dict = json.load(json_file)

    for type in over_expression_dict:

        if type in heldout_interv:
            adata_filtered = adata[adata.obs['Group'] == type, :]

            #Make sure it is not a cluster of zeroes        
            all_same = np.all(adata_filtered.X == adata_filtered.X[0])
            if all_same == True:
                logging.info('Warning: test data under condition- ' +  str(type) + '- is empty.')
                continue

            test_dict[type] = adata_filtered.copy()

        else:
            adata_filtered = adata[adata.obs['Group'] == type, :]

            #Make sure it is not a cluster of zeroes        
            all_same = np.all(adata_filtered.X == adata_filtered.X[0])
            if all_same == True:
                continue

            indices = np.random.permutation(adata_filtered.shape[0])         
            train_end = int(0.8 * adata_filtered.shape[0])  # Now using 90% of the data for training
            
            train_indices = indices[:train_end]
            validation_indices = indices[train_end:]  # The remaining 10% for validation
            
            train_dict[type] = adata_filtered[train_indices].copy()
            validation_dict[type] = adata_filtered[validation_indices].copy()


        initial_dist = adata[adata.obs['Group'] == 'control', :]


    
    return initial_dist, validation_dict, train_dict, test_dict, adata, over_expression_dict




def load_data_brownian(train_dict, mean, std_dev):
    diffussion_TF_Ann_dict = {}
    for tf in train_dict:

        if issparse(train_dict[tf].X):
            train_dict[tf].X = train_dict[tf].X.toarray()

        diffussion_TF_X = np.zeros_like(train_dict[tf].X)

        for i in range(len(train_dict[tf].X)):  
            
            cell = train_dict[tf].X[i]
            delta_W = np.random.normal(mean, std_dev, cell.shape)
            cell_jump = cell + delta_W
            diffussion_TF_X[i] = cell_jump

        diffussion_TF_Ann = ad.AnnData(X=diffussion_TF_X, obs=train_dict[tf].obs)
        diffussion_TF_Ann.var = train_dict[tf].var
        diffussion_TF_Ann.obs['Group'] = pd.Categorical([str(tf) + " Diffused"]*len(diffussion_TF_Ann.obs)) 
        diffussion_TF_Ann_dict[tf] = diffussion_TF_Ann

    all_data = ad.concat([diffussion_TF_Ann_dict[tf] for tf in  diffussion_TF_Ann_dict], axis=0)

    return diffussion_TF_Ann_dict, all_data
