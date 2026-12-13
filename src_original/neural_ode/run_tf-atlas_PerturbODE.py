import torch
import numpy as np
import scanpy as sc
import json
import argparse
from utils import load_tf_atlas
from utils import set_all_seeds
from utils import load_data_brownian
import sys 
import resource
import timeit
import time 

from train import train
import anndata as ad


from PerturbODE_test import test

from models.ode_nn import ODE_nonlinear_sigmoid
from models.ode_nn import ODE_nonlinear_sigmoid_scale
from models.ode_nn import ODE_nonlinear_sigmoid_scale_variable_perturb


import logging
from datetime import datetime
import os
from constants import *

device = torch.device('cuda' if use_cuda else 'cpu')
dtype = torch.FloatTensor if not use_cuda else torch.cuda.FloatTensor
dtypeint = torch.LongTensor if not use_cuda else torch.cuda.LongTensor

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def parse_args():
    parser = argparse.ArgumentParser(description="Select Seed.")
    parser.add_argument('--seed', type=int, required=True, help="Select Seed.")
    parser.add_argument('--latent_dim', type=int,default = 200, help="Select Latent Dimensions.")
    parser.add_argument('--percentage_interv', type=float,default = 1, help="Select Percentage of Interventions to be Included. (0-1)")
    parser.add_argument('--sparsity_coefficient', type=float,default = 0.001, help="L1 Penalty Coefficient")
    parser.add_argument('--train_mode', type=str, required=True, help="Select Train Mode.")
    parser.add_argument('--intervention', type=str, required=True, help="Select Intervention Type.")
    parser.add_argument('--ode_version', type=str, default = 'nonlinear_sigmoid_scale', required=True, help="Select ODE Version.")
    parser.add_argument('--loss', type=str, required=False, default = 'Wasserstein', help="Select loss.")
    parser.add_argument('--t_flow', type=int, default=1, help="Select t_flow for Diffusion Training.")
    parser.add_argument('--reg', type=str, help="Select Regulatization: L1 or none.")
    parser.add_argument('--numerical_method', type=str, default='dopri5', help="Select numerical method (dopri5, euler, rk4 and so on).")
    parser.add_argument('--wasserstein_penalty', type=float, default= 0.05, help="Select the penalty scaler in solving the Wasserstein distance.")
    parser.add_argument('--learn_rate', type=float, default= 0.001, help="Select the learn rate.")
    parser.add_argument('--perfect_intervention', type=str2bool, required=True, help="Perfect Intervention (True/False).")
    parser.add_argument('--var_perturb', type=str2bool, required=True, help="Variable Perturbation (True/False).")
    parser.add_argument('--trajectory_inference', type=str2bool, required=True, help="Trajectory Inference (True/False).")
    return parser.parse_args()


def main(new_folder_path, current_time, trajectory_inference, data_file, heldout_TF, 
         top_genes = 1500,max_epoch = 200, patience = 10, train_mode = 'diffusion', max_time = 16 , t_span = 50 , t_flow = 1, latent_dim = 200, std = 0.3
         ,ode_version = 'nonlinear_sigmoid_scale', L1 = False, perfect_interv = False, var_perturb = True, percentage_interv = 1, sparsity_coefficient = 0.001, numerical_method = 'dopri5', wasserstein_penalty = 0.05, learn_rate = 0.001, loss = 'Wasserstein'):
    
    args = parse_args()
    
    seed_num = args.seed

    set_all_seeds(seed_num)


    initial_dist, train_dict, test_dict, validation_dict, valid_genes_index_dict, GRN_train, GRN_test = load_tf_atlas(
        data_file, N_genes = top_genes, trajectory_inference = trajectory_inference , heldout_TF = heldout_TF, percentage_interv = percentage_interv
        )

    all_data = ad.concat([train_dict[tf] for tf in train_dict], axis = 0)
    all_data = ad.concat([all_data, initial_dist], axis = 0)

    if trajectory_inference:
        logging.info("Trajectory Inference. Held-out TF: " + str(GRN_test) + ".")
    else:
        logging.info("GRN Inference. No Held-out TF.")

    std = 0.3
    mean = 0 

    logging.info("----------------------------------------------------")
    logging.info("Diffusion parameters: ")

    logging.info("std: " + str(std) + '.')
    logging.info("t_flow: " + str(t_flow) + '.')

    logging.info("----------------------------------------------------")

    if train_mode == 'diffusion' or train_mode == 'diffusion_pc':
        brownian_dict, _ = load_data_brownian(train_dict,mean, std)
    elif train_mode == 'shooting_method':
        brownian_dict = {}

    #make a json dictionary for the gene index
    index_json_path = os.path.join(new_folder_path, 'gene_index.json')
    with open(index_json_path, 'w') as f:
        json.dump(valid_genes_index_dict, f, indent=4)

    
    
    if ode_version == 'nonlinear_sigmoid':
        ode_func_train_W2 = ODE_nonlinear_sigmoid(initial_dist.shape[1],latent_dim= latent_dim).to(device).type(dtype)
    elif ode_version == 'nonlinear_sigmoid_scale' and var_perturb == False:
        ode_func_train_W2 = ODE_nonlinear_sigmoid_scale(initial_dist.shape[1],latent_dim= latent_dim).to(device).type(dtype)
    elif ode_version == 'nonlinear_sigmoid_scale' and var_perturb == True:
        ode_func_train_W2 = ODE_nonlinear_sigmoid_scale_variable_perturb(initial_dist.shape[1],latent_dim= latent_dim).to(device).type(dtype)
    else:
        raise ValueError(f"ODE version not implemented.")


    optimizer = torch.optim.Adam(ode_func_train_W2.parameters(), amsgrad=True, lr=learn_rate)

    start_time_total = timeit.default_timer()
    train(new_folder_path, initial_dist, train_dict, brownian_dict, validation_dict, ode_func_train_W2, optimizer,t_span = t_span ,max_epoch = max_epoch,patience = patience, t_flow = t_flow, train_mode = train_mode, max_time = max_time, L1 = L1, perfect_interv = perfect_interv, sparsity_coefficient = sparsity_coefficient, all_data = all_data, numerical_method = numerical_method, wasserstein_penalty = wasserstein_penalty, loss = loss)
    elapsed_total = float(timeit.default_timer() - start_time_total)

    model_save_path = os.path.join(new_folder_path, current_time + '.pth')

    torch.save(ode_func_train_W2, model_save_path)

    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_memory = torch.cuda.max_memory_allocated() / (1024**3)  # in GB
    else:
        usage_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_memory = usage_kb / (1024 ** 3) if sys.platform == 'darwin' else usage_kb / (1024**2)  # in GB or MB

    runtime_mem_dict = {'runtime': elapsed_total, 'peak memory': peak_memory}

    loss_dict, top_train_tf_lst, GRN_TF_test, all_data_test_10, all_data_train_10, corr_dict = test(test_dict, train_dict, initial_dist, ode_func_train_W2, t_span=t_span)
    
    
    with open( new_folder_path + '/runtime_memory.json', 'w') as json_file:
        json.dump(runtime_mem_dict, json_file, indent=4)

    with open( new_folder_path + '/corr_result.json', 'w') as json_file:
        json.dump(corr_dict, json_file, indent=4)

    sc.pp.pca(all_data_test_10)
    sc.pp.neighbors(all_data_test_10)
    sc.tl.umap(all_data_test_10)

    sc.pp.pca(all_data_train_10)
    sc.pp.neighbors(all_data_train_10)
    sc.tl.umap(all_data_train_10)

    for tf in GRN_TF_test:
        
        #umap for groundtruth and prediction on 10 test TFs with the most cells
        groups_test = ['mCherry', tf, tf + " Prediction"]

        palette = ['orange', 'lightcoral', 'lightskyblue']  # Your defined palette here
        # Ensure the palette matches the categories in 'Group'
        all_data_test_10.uns['Group_colors'] = palette

        umap_name_test = '(revolver)' + current_time + tf + '_umap_test.png' 
        pca_name_test = '(revolver)' + current_time + tf +'_pca_test.png' 

        title_umap_test = "Test: UMAP Prediction v.s. Ground Truth- " + tf + " (W2 loss: " + str(loss_dict[tf]) + ")"
        title_pca_test = "Test: PCA Prediction v.s. Ground Truth- " + tf + " (W2 loss: " + str(loss_dict[tf]) + ")"
        sc.pl.umap(all_data_test_10, na_in_legend = False, groups = groups_test, color='Group', title= title_umap_test , use_raw=False, save=umap_name_test, size = 10)
        sc.pl.pca(all_data_test_10, na_in_legend = False, groups = groups_test, color='Group', title= title_pca_test , use_raw=False, save=pca_name_test, size = 10)

    
    
    groups_train = ['mCherry']
    for tf in top_train_tf_lst:
        groups_train.append(tf)
        groups_train.append(tf + " Prediction")


    title_umap_train = "Train: UMAP Prediction v.s. Ground Truth"
    title_pca_train = "Train: PCA Prediction v.s. Ground Truth"

    pca_name_train = current_time + '_pca_train.png' 
    umap_name_train = current_time + '_umap_train.png' 

    sc.pl.umap(all_data_train_10, na_in_legend = False, groups = groups_train, color='Group', title= title_umap_train , use_raw=False, save=umap_name_train,  size = 10)
    sc.pl.pca(all_data_train_10, na_in_legend = False, groups = groups_train, color='Group', title= title_pca_train , use_raw=False, save=pca_name_train,  size = 10)


if __name__ == '__main__':  

    base_dir = '/gpfs/commons/home/zlin/knowles_lab/zlin/PerturbODE_final/src/neural_ode'

    log_dir_name = 'models_and_logs'

    log_dir_path = os.path.join(base_dir, log_dir_name)

    while True:
        current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        new_folder_path = os.path.join(log_dir_path, current_time)

        try:
            os.makedirs(new_folder_path, exist_ok=False)
            break  # success → exit loop
        except FileExistsError:
            time.sleep(1)  # wait a bit and re-measure time

    

    log_file_path = os.path.join(new_folder_path, current_time + '.log')

    logging.basicConfig(filename=log_file_path,
                        encoding='utf-8',
                        level=logging.INFO,
                        format='%(message)s')
    logging.info(current_time)


    args = parse_args()
    
    seed_num = args.seed
    train_mode = args.train_mode
    intervention = args.intervention
    ode_version = args.ode_version
    perfect_interv = args.perfect_intervention
    latent_dim = args.latent_dim
    t_flow = args.t_flow
    reg = args.reg
    var_perturb = args.var_perturb
    trajectory_inference = args.trajectory_inference
    percentage_interv = args.percentage_interv
    sparsity_coefficient = args.sparsity_coefficient
    numerical_method = args.numerical_method
    wasserstein_penalty = args.wasserstein_penalty
    learn_rate = args.learn_rate
    loss = args.loss

    if reg == 'L1':    
        L1 = True
    elif reg == 'none':
        L1 = False
    else: 
        raise ValueError(f"Regularization type '{reg}' is not implemented. Choose 'L1' or 'none'.")

        
    logging.info('Regularization: ' + reg)
    logging.info('Learn rate: ' + str(learn_rate))
    logging.info('Intervention: ' + intervention)
    logging.info('ODE Version: ' + ode_version)
    logging.info('Train Mode: ' + train_mode)
    logging.info('Loss: ' + loss)
    logging.info('Perefect Intervention: ' + str(perfect_interv) )
    logging.info('Variable Perturbation: ' + str(var_perturb))
    logging.info('Percentage of Interventions Included: ' + str(percentage_interv))
    logging.info('L1 Penalty Coefficient: ' + str(sparsity_coefficient)) 
    logging.info('Numerical Method: ' + str(numerical_method)) 
    logging.info("Seed: " + str(seed_num))
    #NUMERICAL METHODS:
    #dopri5, euler, rk4
    logging.info('Wasserstein penalty (blur): ' + str(wasserstein_penalty))



    data_file = '/gpfs/commons/home/zlin/knowles_lab/zlin/PerturbODE_final/src/data/tf_atlas/tf_atlas_processed.h5ad'

    top_genes = 500

    t_span = 50
    patience = 10
    max_epoch = 150
    max_time = 24
    enforce_marker_genes = True

    
    
    logging.info("Marker genes enforced.")

    heldout_TF = ["ID1", "SETDB1", "ASCL1", "TEAD1", "IRF3", "MSX2", "KCNIP4", "ZNF69", "ZBTB37", "POU2AF1"]
    

    logging.info("Latent dimensions: " + str(latent_dim) + ".")
    logging.info("t flow: " + str(t_flow) + ".")
    logging.info('Max epoch: ' + str(max_epoch))
    

    main(new_folder_path, current_time, trajectory_inference, data_file, heldout_TF = heldout_TF, top_genes = top_genes
         ,max_epoch = max_epoch, patience = patience, train_mode = train_mode, max_time = max_time , t_span = t_span, latent_dim = latent_dim, ode_version = ode_version, L1 = L1, perfect_interv = perfect_interv, t_flow = t_flow, var_perturb = var_perturb, percentage_interv = percentage_interv, sparsity_coefficient = sparsity_coefficient, numerical_method = numerical_method, wasserstein_penalty = wasserstein_penalty, learn_rate = learn_rate, loss = loss
         )
