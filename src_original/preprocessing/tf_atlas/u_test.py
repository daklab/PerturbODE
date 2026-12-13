import torchdiffeq
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

import numpy as np

import timeit
import ot

import scanpy as sc
import scipy
from scipy.stats import mannwhitneyu


import anndata as ad
import scanpy as sc
import matplotlib.pyplot as plt
import pandas as pd
import json
import psutil
import os

import logging 

if __name__ == '__main__':  
    TF_Atlas = ad.read_h5ad('/gpfs/commons/home/zlin/knowles_lab/zlin/PerturbODE/data/datasets/GSE217460_210322_TFAtlas_differentiated_raw.h5ad', backed='r')
    TF_Atlas = TF_Atlas.to_memory()
    tf_names = TF_Atlas.obs['TF'].apply(lambda x: x.split('-')[1]).unique().tolist()


    logging.basicConfig(filename='U_test_differentiated.log',
    encoding='utf-8',
    level=logging.INFO,
    format='%(message)s')
     
    dfs = {}
    adata_objects = {}


    for tf in tf_names:
        matching_strings = [tf_string for tf_string in TF_Atlas.obs['TF'] if tf in tf_string]
        df = pd.DataFrame({'TF': matching_strings})
        dfs[tf] = df
        adata_objects[tf] = ad.AnnData(obs=df)

    filtered_data_dict = {}

    for tf in tf_names:
        filtered_data_dict[tf] = TF_Atlas[TF_Atlas.obs['TF'].isin(adata_objects[tf].obs['TF'])]

    p_val_dic = {}
    U1_dic = {}

    p_val_lst = []

    #random_row_indices_1 = np.random.choice(filtered_data_dict['mCherry'].X.shape[0], size=500, replace=False)
    #mCherry_sample = filtered_data_dict['mCherry'][random_row_indices_1,:]
    mCherry_sample = filtered_data_dict['mCherry']

    sc.pp.normalize_per_cell(mCherry_sample, counts_per_cell_after=1e4)

    counter = 0

    Sample20_counter = 0
    UMI_counter = 0

    logging.info("There are in total " + str(len(tf_names)) + " TFs.")

    for tf in tf_names:  
        if tf == 'mCherry':
            continue

        if tf == 'T':
            continue
        
        logging.info("TF being processed is " + tf)
        sc.pp.normalize_per_cell(filtered_data_dict[tf], counts_per_cell_after=1e4)


        gene_index_lst = np.where(filtered_data_dict[tf].var_names == tf)
        if len(gene_index_lst[0]) == 0: 
            continue
        gene_index = gene_index_lst[0][0]

        print(tf)


        U1, p = mannwhitneyu(filtered_data_dict[tf].X[:,gene_index], mCherry_sample.X[:,gene_index], method="auto")
        p_val_dic[tf] = p
        U1_dic[tf] = U1
        p_val_lst.append(p)


        logging.info( tf + ": test done. p-value: " + str(p) + ", U-value: " + str(U1) + " .")

        process = psutil.Process(os.getpid())
        memory_usage_in_gb = process.memory_info().rss / 1024 ** 3  
        logging.info(f'Memory Usage: {memory_usage_in_gb:.3f} GB')
        
    logging.info("There are in total " + str(Sample20_counter) + " TFs filtered for having less than 20 samples.")
    logging.info("There are in total " + str(UMI_counter) + " TFs filtered for having less than 16000 UMI counts.")



    plt.figure(figsize=(10, 6))
    bins = np.linspace(0, 1, 21)  

    plt.hist(p_val_lst, bins=bins, color='blue', edgecolor='black')
    plt.xticks(bins)

    plt.title('Histogram of U-test p-value (Differentiated)')
    plt.xlabel('p-value')
    plt.ylabel('Frequency')

    plt.savefig('utest_p_value_histogram_differentiated.png', dpi=300, bbox_inches='tight')



    with open('p_val_utest_differentiated.json', 'w') as json_file:
        json.dump(p_val_dic, json_file, indent=4)

    with open('U1_utest_differentiated.json', 'w') as json_file:
        json.dump(U1_dic, json_file, indent=4)


