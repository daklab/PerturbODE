import torchdiffeq
import torch
import anndata as ad
import pandas as pd
import numpy as np
from geomloss import SamplesLoss
import logging
import os
import copy
import psutil

# Same definitions as src_original/neural_ode/constants.py (no constants module in this directory).
use_cuda = torch.cuda.is_available()
device = torch.device('cuda' if use_cuda else 'cpu')
dtype = torch.FloatTensor if not use_cuda else torch.cuda.FloatTensor
import random

if use_cuda == True:
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = "expandable_segments:True"


def print_memory_usage(device_id=0):
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(device_id).total_memory
        allocated_memory = torch.cuda.memory_allocated(device_id)
        cached_memory = torch.cuda.memory_reserved(device_id)
        logging.info(f"Total GPU Memory: {total_memory / (1024**3):.2f} GB")
        logging.info(f"Allocated Memory: {allocated_memory / (1024**3):.2f} GB")
        logging.info(f"Cached Memory: {cached_memory / (1024**3):.2f} GB")
    else:
        memory = psutil.virtual_memory()
        logging.info(f"Total memory: {memory.total / (1024**3):.2f} GB")
        logging.info(f"Available memory: {memory.available / (1024**3):.2f} GB")
        logging.info(f"Used memory: {memory.used / (1024**3):.2f} GB")
        logging.info(f"Memory usage: {memory.percent}%")


def test(test_dict, train_dict, initial_dist, ode_func_train_W2, t_span=50):

    GRN_TF_test = test_dict.keys()

    t = torch.linspace(0., 25., t_span).to(device).type(dtype)

    sampled_initial_dist_test = initial_dist.X
    sampled_initial_dist_test_Ann = initial_dist

    sampled_initial_dist_test_tensor = torch.tensor(sampled_initial_dist_test).to(device).type(dtype)

    #Get the top 10 Train TFs with the most cells/samples
    num_cells_dict = {}
    for tf in train_dict:
        num_cells_dict[tf] = len(train_dict[tf])

    sorted_items_val = sorted(num_cells_dict.items(), key=lambda x: x[1], reverse=True)
    top_keys_val = [item[0] for item in sorted_items_val[:10]]
    train_graph_dict = {}
    for tf in top_keys_val:
        train_graph_dict[tf] = []

    #A dictionary for the train and test TFs LOSS
    loss_dict = {}

    #Dictionary for the model's prediction with keys being the top TFs 
    test_pred = {}
    train_pred = {}
    

    ode_func_train_W2.eval()

    zero_tensor = torch.zeros(initial_dist.shape[1], device=device)

    #Getting test predictions put the predictions into a dictionary as np array
    loss_fct = SamplesLoss(loss="sinkhorn", p=2, blur=.05)

    torch.cuda.empty_cache()
    print_memory_usage()
    corr_dict = {}

    for tf in test_dict:
        
        gene_index = np.where(test_dict[tf].var_names == tf)[0][0]

        
        ode_func_train_W2.f[:] = zero_tensor
        ode_func_train_W2.f[gene_index] = 1

        output_test_neural_ode = torchdiffeq.odeint(ode_func_train_W2, sampled_initial_dist_test_tensor, t, method='dopri5')


        target_tensor = torch.tensor(test_dict[tf].X).to(device).type(dtype)

        output_np = output_test_neural_ode[-1].detach().cpu().numpy()

        test_pred[tf] = output_np

        loss_test = loss_fct(output_test_neural_ode[-1],target_tensor)
            
        loss_dict[tf] = loss_test.item()

        corr = pearson_corr(output_test_neural_ode[-1], target_tensor).item()
        corr_dict[tf] = corr

        
        logging.info(tf + ": Test error: %.4f." %
                (loss_test))
        logging.info("----------------------------------------------------------------------")

    torch.cuda.empty_cache()
    print_memory_usage()
    
    #Getting predictions on 5 train TFs put the predictions into a dictionary as np array
    #Prediction integrated from test mCherry sample
    for tf in train_graph_dict:
        
        gene_index = np.where(train_dict[tf].var_names == tf)[0][0]

        
        ode_func_train_W2.f[:] = zero_tensor
        ode_func_train_W2.f[gene_index] = 1

        output_train_neural_ode = torchdiffeq.odeint(ode_func_train_W2, sampled_initial_dist_test_tensor, t, method='dopri5')


        target_tensor = torch.tensor(train_dict[tf].X).to(device).type(dtype)
        
        
        output_np = output_train_neural_ode[-1].detach().cpu().numpy()

        train_pred[tf] = output_np
   
        loss_train = loss_fct(output_train_neural_ode[-1],target_tensor)
        
        loss_dict[tf] = loss_train.item()
        
        logging.info(tf + ": Prediction on Train TF error: %.4f." %
                (loss_train))
        logging.info("----------------------------------------------------------------------")

    
    torch.cuda.empty_cache()
    print_memory_usage()

    
    #Ad object of test mCherry v.s. 5 test TFs
    sampled_initial_dist_test_Ann.obs['Group'] = pd.Categorical(['mCherry']*len(sampled_initial_dist_test_Ann.obs))

    all_data_test_10 = copy.deepcopy(sampled_initial_dist_test_Ann)

    for tf in GRN_TF_test: 
        test_dict[tf].obs['Group'] = pd.Categorical([tf]*len(test_dict[tf].obs)) 

        all_data_test_10 = ad.concat([all_data_test_10,test_dict[tf]], axis=0)

        new_obs = pd.DataFrame(index=range(test_pred[tf].shape[0]), columns=test_dict[tf].obs.columns)

        new_anndata = ad.AnnData(X=test_pred[tf], obs=new_obs)

        #new_anndata is the prediction 
        new_anndata.var = test_dict[tf].var
        new_anndata.obs['Group'] = pd.Categorical([tf + " Prediction"]*len(new_anndata.obs)) 

        all_data_test_10 = ad.concat([all_data_test_10,new_anndata], axis=0)

        
 

    #Ad object of test mCherry v.s. 5 train TFs
    all_data_train_10 = sampled_initial_dist_test_Ann
    for index, tf in enumerate(train_graph_dict): 
        train_dict[tf].obs['Group'] = pd.Categorical([tf]*len(train_dict[tf].obs)) 

        all_data_train_10 = ad.concat([all_data_train_10,train_dict[tf]], axis=0)

        new_obs = pd.DataFrame(index=range(train_pred[tf].shape[0]), columns=train_dict[tf].obs.columns)
        
        #new_anndata is the prediction 
        new_anndata = ad.AnnData(X=train_pred[tf], obs=new_obs)


        new_anndata.var = train_dict[tf].var
        new_anndata.obs['Group'] = pd.Categorical([tf + " Prediction"]*len(new_anndata.obs)) 

        all_data_train_10 = ad.concat([all_data_train_10,new_anndata], axis=0)

        if index < 5:
            all_data_test_10 = ad.concat([all_data_test_10,train_dict[tf]], axis=0)



    top_train_tf_lst = list(train_graph_dict.keys())

    return loss_dict, top_train_tf_lst, GRN_TF_test, all_data_test_10, all_data_train_10, corr_dict



def pearson_corr(x_matrix, y_matrix):
        
    # Calculate the mean across cells (rows) for each gene (column)
    x_mean_vector = torch.mean(x_matrix, dim=0)  # Mean vector for x_matrix (mean of each gene)
    y_mean_vector = torch.mean(y_matrix, dim=0)  # Mean vector for y_matrix (mean of each gene)
    
    # Mean subtraction
    x_mean = torch.mean(x_mean_vector)
    y_mean = torch.mean(y_mean_vector)
    
    # Calculate the covariance between x_mean_vector and y_mean_vector
    cov_xy = torch.sum((x_mean_vector - x_mean) * (y_mean_vector - y_mean))
    
    # Calculate the standard deviations of x_mean_vector and y_mean_vector
    std_x = torch.sqrt(torch.sum((x_mean_vector - x_mean)**2))
    std_y = torch.sqrt(torch.sum((y_mean_vector - y_mean)**2))
    
    # Compute the Pearson correlation coefficient
    correlation = cov_xy / (std_x * std_y)
    
    return correlation



def test_GRN_eval(test_dict, train_dict, test_sample, ode_func_train_W2, gene_index_dict, GRN_TF_test, GRN_TF_train, t_span=50, transform ='log_star'):
    t = torch.linspace(0., 25., t_span).to(device).type(dtype)

    sampled_initial_dist_test = test_sample.X
    sampled_initial_dist_test_Ann = test_sample

    sampled_initial_dist_test_tensor = torch.tensor(sampled_initial_dist_test).to(device).type(dtype)

    #Get the top 10 Train TFs with the most cells/samples
    num_cells_dict = {}
    for tf in train_dict:
        num_cells_dict[tf] = len(train_dict[tf])

    sorted_items_val = sorted(num_cells_dict.items(), key=lambda x: x[1], reverse=True)
    top_keys_val = [item[0] for item in sorted_items_val[:10]]
    train_graph_dict = {}
    for tf in top_keys_val:
        train_graph_dict[tf] = []

    #A dictionary for the train and test TFs LOSS
    loss_dict = {}

    #Dictionary for the model's prediction with keys being the top TFs 
    test_pred = {}
    train_pred = {}
    

    ode_func_train_W2.eval()

    zero_tensor = torch.zeros(test_sample.shape[1], device=device)

    #Getting test predictions put the predictions into a dictionary as np array
    loss_fct = SamplesLoss(loss="sinkhorn", p=2, blur=.05)

    torch.cuda.empty_cache()
    print_memory_usage()

    for tf in test_dict:
        
        gene_index = gene_index_dict[tf]

        ode_func_train_W2.f[:] = zero_tensor
        ode_func_train_W2.f[gene_index] = 1

        output_test_neural_ode = torchdiffeq.odeint(ode_func_train_W2, sampled_initial_dist_test_tensor, t, method='dopri5')


        target_tensor = torch.tensor(test_dict[tf].X).to(device).type(dtype)

        if transform == 'none':
            output_np = torch.relu(output_test_neural_ode[-1]).detach().cpu().numpy()
        else:
            output_np = output_test_neural_ode[-1].detach().cpu().numpy()

        test_pred[tf] = output_np 

        if transform == 'none':
            loss_test = loss_fct(torch.relu(output_test_neural_ode[-1]),target_tensor)
        else:
            loss_test = loss_fct(output_test_neural_ode[-1],target_tensor)
            
        loss_dict[tf] = loss_test.detach().cpu().numpy()
        
        logging.info(tf + ": Test error: %.4f." %
                (loss_test))
        logging.info("----------------------------------------------------------------------")

    torch.cuda.empty_cache()
    print_memory_usage()
    
    #Getting predictions on 5 train TFs put the predictions into a dictionary as np array
    #Prediction integrated from test mCherry sample
    for tf in train_graph_dict:
        
        gene_index = gene_index_dict[tf]

        ode_func_train_W2.f[:] = zero_tensor
        ode_func_train_W2.f[gene_index] = 1

        output_train_neural_ode = torchdiffeq.odeint(ode_func_train_W2, sampled_initial_dist_test_tensor, t, method='dopri5')


        target_tensor = torch.tensor(train_dict[tf].X).to(device).type(dtype)
        
        if transform == 'none':
            output_np = torch.relu(output_train_neural_ode[-1]).detach().cpu().numpy()
        else: 
            output_np = output_train_neural_ode[-1].detach().cpu().numpy()

        train_pred[tf] = output_np

        if transform == 'none':
            loss_train = loss_fct(torch.relu(output_train_neural_ode[-1]),target_tensor)
        else:
            loss_train = loss_fct(output_train_neural_ode[-1],target_tensor)
        
        loss_dict[tf] = loss_train.detach().cpu().numpy()
        
        logging.info(tf + ": Prediction on Train TF error: %.4f." %
                (loss_train))
        logging.info("----------------------------------------------------------------------")

    
    torch.cuda.empty_cache()
    print_memory_usage()

    
    #Ad object of test mCherry v.s. 5 test TFs
    sampled_initial_dist_test_Ann.obs['Group'] = pd.Categorical(['mCherry']*len(sampled_initial_dist_test_Ann.obs))

    all_data_test_10 = copy.deepcopy(sampled_initial_dist_test_Ann)

    mean_exp = {}

    for tf in GRN_TF_test: 
        test_dict[tf].obs['Group'] = pd.Categorical([tf]*len(test_dict[tf].obs)) 

        all_data_test_10 = ad.concat([all_data_test_10,test_dict[tf]], axis=0)

        new_obs = pd.DataFrame(index=range(test_pred[tf].shape[0]), columns=test_dict[tf].obs.columns)

        new_anndata = ad.AnnData(X=test_pred[tf], obs=new_obs)

        #new_anndata is the prediction 
        new_anndata.var = test_dict[tf].var
        new_anndata.obs['Group'] = pd.Categorical([tf + " Prediction PerturbODE"]*len(new_anndata.obs)) 

        all_data_test_10 = ad.concat([all_data_test_10,new_anndata], axis=0)

        mean_exp[tf] = np.mean(test_dict[tf].X.flatten())
        mean_exp[tf + " Prediction PerturbODE"] = np.mean(new_anndata.X.flatten())

    """""
    #Ad object of test mCherry v.s. 5 train TFs
    all_data_train_10 = sampled_initial_dist_test_Ann
    for index, tf in enumerate(train_graph_dict): 
        train_dict[tf].obs['Group'] = pd.Categorical([tf]*len(train_dict[tf].obs)) 

        all_data_train_10 = ad.concat([all_data_train_10,train_dict[tf]], axis=0)

        new_obs = pd.DataFrame(index=range(train_pred[tf].shape[0]), columns=train_dict[tf].obs.columns)
        
        #new_anndata is the prediction 
        new_anndata = ad.AnnData(X=train_pred[tf], obs=new_obs)


        new_anndata.var = train_dict[tf].var
        new_anndata.obs['Group'] = pd.Categorical([tf + " Prediction"]*len(new_anndata.obs)) 

        all_data_train_10 = ad.concat([all_data_train_10,new_anndata], axis=0)
    """""
    PerturbODE_train_dict = {}


    for tf in train_graph_dict:
        pred_ad = ad.AnnData(X=train_pred[tf])

        count_lst = list(range(1, np.shape(pred_ad.X)[0]+ 1)) 
        obs_names_new = [tf + '_' + str(count) for count in count_lst]
        pred_ad.obs_names = obs_names_new

        pred_ad.var_names = train_dict[tf].var_names
        pred_ad.obs['Group'] = pd.Categorical([tf + " Prediction PerturbODE"]*len(pred_ad.obs)) 
        PerturbODE_train_dict[tf] = pred_ad
    
    all_data_train_10 = ad.concat([PerturbODE_train_dict[tf] for tf in PerturbODE_train_dict], axis = 0)

    ad_path_train = '/gpfs/commons/home/zlin/knowles_lab/zlin/PerturbODE/PerturbODE_pred_train.h5ad'

    all_data_train_10.write(ad_path_train)
    


    top_train_tf_lst = list(train_graph_dict.keys())

    PerturbODE_pred_dict = {}

    for tf in test_pred:
        pred_ad = ad.AnnData(X=test_pred[tf])

        count_lst = list(range(1, np.shape(pred_ad.X)[0]+ 1)) 
        obs_names_new = [tf + '_' + str(count) for count in count_lst]
        pred_ad.obs_names = obs_names_new

        pred_ad.var_names = test_dict[tf].var_names
        pred_ad.obs['Group'] = pd.Categorical([tf + " Prediction PerturbODE"]*len(pred_ad.obs)) 
        PerturbODE_pred_dict[tf] = pred_ad
    
    PerturbODE_pred = ad.concat([PerturbODE_pred_dict[tf] for tf in PerturbODE_pred_dict], axis = 0)

    ad_path = '/gpfs/commons/home/zlin/knowles_lab/zlin/PerturbODE/PerturbODE_pred.h5ad'

    PerturbODE_pred.write(ad_path)

    return loss_dict, top_train_tf_lst, GRN_TF_test, all_data_test_10, all_data_train_10, mean_exp



def test_multiple_interv(initial_dist, test_dict, interv_dict, ode_func_train_W2, knock_out = False, perfect_interv = True, t_span=50):
    t = torch.linspace(0., 25., t_span).to(device).type(dtype)

    loss_fct = SamplesLoss(loss="sinkhorn", p=2, blur=.05) 

    #Get the top 20 Train and Validation TFs with the most cells/samples
    #This is for loss plot only

    test_pred = {}   
    loss_dict = {}

    random_key = random.choice(list(test_dict.keys()))
    zero_tensor = torch.zeros(test_dict[random_key].shape[1]).to(device).type(dtype)
    one_tensor = torch.ones(test_dict[random_key].shape[1]).to(device).type(dtype)

    for tf in test_dict:

        for gene in interv_dict[tf]:
            gene_index = np.where(test_dict[tf].var_names == str(gene))[0][0]

            if knock_out:
                ode_func_train_W2.f[:] = zero_tensor
                ode_func_train_W2.f[gene_index] = -1
            else:
                ode_func_train_W2.f[:] = zero_tensor
                ode_func_train_W2.f[gene_index] = 1

            ode_func_train_W2.intervention[:] = one_tensor
            if perfect_interv:
                ode_func_train_W2.intervention[gene_index] = 0

        initial_dist_tensor = torch.tensor(initial_dist.X).to(device).type(dtype)

        output_test_neural_ode = torchdiffeq.odeint(ode_func_train_W2, initial_dist_tensor , t, method='dopri5')


        target_tensor = torch.tensor(test_dict[tf].X).to(device).type(dtype)

        output_np = torch.relu(output_test_neural_ode[-1]).detach().cpu().numpy()
        
        test_pred[tf] = output_np

        loss_test = loss_fct(torch.relu(output_test_neural_ode[-1]),target_tensor)
        
        loss_dict[tf] = float(loss_test.detach().cpu().numpy())
        
        print(tf + ": Test error: %.4f." %
                (loss_test))
        print("----------------------------------------------------------------------")

    return loss_dict, test_pred